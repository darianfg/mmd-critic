"""Tests for ``mmd_critic.cli``.

The end-to-end test runs the CLI **in-process** with a monkey-patched
``CLIPEmbedder`` so it doesn't need the (~600MB) CLIP weights downloaded.
The error-path test uses a real subprocess because it doesn't need CLIP and
we want to verify the actual exit code / stderr behavior.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmd_critic import cli


# ------------------------------------------------------- shared fixtures


def _build_imagefolder(root: Path, classes: dict[str, int]) -> None:
    """Create a tiny ImageFolder with ``{class_name: n_images}``."""
    rng = np.random.default_rng(0)
    for cls, n in classes.items():
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n):
            arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"img_{i:02d}.png")


class _FakeCLIPEmbedder:
    """Drop-in replacement for ``CLIPEmbedder`` that returns deterministic embeddings.

    Each image's embedding is a random vector seeded by its path so cache
    behavior is reproducible. We *don't* try to make embeddings semantically
    meaningful — the CLI test only cares about plumbing, not cluster quality.
    """

    EMBED_DIM = 16

    def __init__(self, model_name="ViT-B-32", pretrained="openai",
                 device=None, batch_size=None):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or "cpu"
        self.batch_size = batch_size or 8
        self.embed_dim = self.EMBED_DIM

    def encode_images(self, paths, show_progress=True):
        out = np.empty((len(paths), self.embed_dim), dtype=np.float32)
        for i, p in enumerate(paths):
            seed = abs(hash(p)) % (2**32)
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.embed_dim).astype(np.float32)
            out[i] = vec / max(np.linalg.norm(vec), 1e-12)
        return out


@pytest.fixture
def fake_clip(monkeypatch):
    """Replace CLIPEmbedder so the CLI doesn't need real weights."""
    monkeypatch.setattr(
        "mmd_critic.embeddings.CLIPEmbedder", _FakeCLIPEmbedder, raising=True,
    )


# ----------------------------------------------------------- end-to-end


def test_cli_end_to_end(tmp_path, fake_clip, capsys):
    dataset = tmp_path / "data"
    output = tmp_path / "results"
    cache = tmp_path / "cache"
    _build_imagefolder(dataset, {"red": 6, "blue": 5, "café au lait": 4})

    rc = cli.main([
        "--dataset", str(dataset),
        "--output-dir", str(output),
        "--cache-dir", str(cache),
        "--n-prototypes", "2",
        "--n-criticisms", "1",
    ])
    assert rc == 0, f"CLI exited with {rc}; stderr:\n{capsys.readouterr().err}"

    # ---- results.json ----
    results = json.loads((output / "results.json").read_text())
    assert results["schema_version"] == "1.0"
    assert results["n_classes"] == 3
    assert results["n_images_used"] == 15
    assert set(results["classes"].keys()) == {"red", "blue", "café au lait"}
    for cls_name, cls in results["classes"].items():
        assert cls["n_prototypes_requested"] == 2
        assert cls["n_prototypes_selected"] == 2
        assert cls["n_criticisms_requested"] == 1
        # green/forest has 4 images, 2 protos + 1 crit fits.
        assert cls["n_criticisms_selected"] == 1
        # All proto/crit entries have rank, original_path, global_index.
        for entry in cls["prototypes"] + cls["criticisms"]:
            assert set(entry.keys()) == {"rank", "original_path", "global_index"}
            assert Path(entry["original_path"]).exists()
        # Ranks start at 1 and are consecutive.
        ranks = [e["rank"] for e in cls["prototypes"]]
        assert ranks == list(range(1, len(ranks) + 1))

    # ---- run_metadata.json ----
    meta = json.loads((output / "run_metadata.json").read_text())
    assert meta["schema_version"] == "1.0"
    assert meta["package_version"]
    assert meta["wall_time_seconds"] >= 0
    assert meta["config"]["n_prototypes"] == 2
    assert meta["config"]["seed"] == 42
    assert meta["cache"]["embeddings_cache_hit"] is False
    assert meta["cache"]["embed_dim"] == _FakeCLIPEmbedder.EMBED_DIM
    assert "python" in meta["environment"]
    assert "numpy" in meta["environment"]

    # ---- visualizations ----
    assert (output / "summary.png").exists()
    # Each class gets a class_<sanitized>.png. "café au lait" -> "caf_au_lait".
    expected_grids = {"class_red.png", "class_blue.png", "class_caf_au_lait.png"}
    found_grids = {p.name for p in output.glob("class_*.png")}
    assert found_grids == expected_grids

    # ---- selected_images/ ----
    sel = output / "selected_images"
    assert sel.is_dir()
    for cls in ("red", "blue", "caf_au_lait"):
        protos = sorted((sel / cls / "prototypes").iterdir())
        crits = sorted((sel / cls / "criticisms").iterdir())
        assert len(protos) == 2, f"protos for {cls}"
        assert len(crits) == 1, f"crits for {cls}"
        # Rank prefix: 01_, 02_, ...
        assert protos[0].name.startswith("01_")
        assert protos[1].name.startswith("02_")
        assert crits[0].name.startswith("01_")

    # ---- human summary on stdout ----
    captured = capsys.readouterr()
    assert "MMD-critic completed" in captured.out
    assert "Selected:" in captured.out


def test_cli_cache_hit_on_second_run(tmp_path, fake_clip):
    """Second run with the same dataset must hit the cache."""
    dataset = tmp_path / "data"
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    cache = tmp_path / "cache"
    _build_imagefolder(dataset, {"a": 4, "b": 4})

    common = [
        "--dataset", str(dataset),
        "--cache-dir", str(cache),
        "--n-prototypes", "2",
        "--n-criticisms", "1",
        "--no-copy-images",
        "--no-visualize",
        "--quiet",
    ]
    assert cli.main(common + ["--output-dir", str(out1)]) == 0
    assert cli.main(common + ["--output-dir", str(out2)]) == 0

    meta1 = json.loads((out1 / "run_metadata.json").read_text())
    meta2 = json.loads((out2 / "run_metadata.json").read_text())
    assert meta1["cache"]["embeddings_cache_hit"] is False
    assert meta2["cache"]["embeddings_cache_hit"] is True


def test_cli_no_copy_images_skips_directory(tmp_path, fake_clip):
    dataset = tmp_path / "data"
    output = tmp_path / "results"
    cache = tmp_path / "cache"
    _build_imagefolder(dataset, {"a": 4})

    rc = cli.main([
        "--dataset", str(dataset),
        "--output-dir", str(output),
        "--cache-dir", str(cache),
        "--n-prototypes", "2",
        "--n-criticisms", "1",
        "--no-copy-images",
        "--no-visualize",
    ])
    assert rc == 0
    assert not (output / "selected_images").exists()
    assert not (output / "summary.png").exists()


# ----------------------------------------------------- error / exit-code paths


def test_cli_missing_dataset_exits_cleanly(tmp_path, capsys):
    missing = tmp_path / "does_not_exist"
    rc = cli.main([
        "--dataset", str(missing),
        "--output-dir", str(tmp_path / "out"),
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Error" in err
    assert "does not exist" in err
    assert "Traceback" not in err  # the friendly path; no Python traceback


def test_cli_missing_dataset_subprocess(tmp_path):
    """Real subprocess invocation: confirms exit code propagates to the shell."""
    missing = tmp_path / "nope"
    result = subprocess.run(
        [
            sys.executable, "-m", "mmd_critic",
            "--dataset", str(missing),
            "--output-dir", str(tmp_path / "out"),
        ],
        capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 2
    assert "Error" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_conflicting_gamma_args_rejected(tmp_path):
    """--gamma and --per-class-gamma are mutually exclusive at argparse level."""
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args([
            "--dataset", str(tmp_path),
            "--output-dir", str(tmp_path / "out"),
            "--gamma", "0.5",
            "--per-class-gamma",
        ])
    assert exc.value.code == 2  # argparse uses 2 for usage errors


def test_cli_invalid_n_prototypes(tmp_path, fake_clip, capsys):
    dataset = tmp_path / "data"
    _build_imagefolder(dataset, {"a": 4})
    rc = cli.main([
        "--dataset", str(dataset),
        "--output-dir", str(tmp_path / "out"),
        "--n-prototypes", "0",
    ])
    assert rc == 2
    assert "n-prototypes" in capsys.readouterr().err
