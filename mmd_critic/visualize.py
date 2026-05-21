"""PNG grid rendering for selected prototypes and criticisms.

Two entry points:

* :func:`create_class_grid` renders one PNG per class: a title row, then a
  "Prototypes" row and a "Criticisms" row.
* :func:`create_summary_grid` renders a multi-class overview PNG with one
  horizontal strip per class. Splits into multiple files when there are too
  many classes to fit on a single readable image.

Design choices worth knowing about:

* **Aspect ratio**: thumbnails are fit into a ``thumb_size × thumb_size`` box
  using ``ImageOps.contain`` + ``ImageOps.pad`` against a neutral background.
  This is what the original MMD-critic paper uses (Fig. 2) and avoids
  distorting non-square images (dermatology, satellite, etc.).
* **Fonts**: we try DejaVu / Arial / Helvetica before falling back to PIL's
  bitmap default, so titles render at a sensible weight on Linux, Windows and
  macOS without bundling our own TTF.
* **Broken images**: replaced inline with a gray "broken" placeholder so a
  single decode failure can't kill the whole grid.
* **Filenames**: :func:`sanitize_filename` strips characters that misbehave in
  paths (spaces, slashes, quotes) so class names like ``"scrub / forest"``
  still produce openable PNGs. The CLI is responsible for persisting the
  original-to-sanitized mapping into ``results.json``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

logger = logging.getLogger(__name__)

# Visual palette.
_BG = (255, 255, 255)
_THUMB_PAD = (245, 245, 245)
_TEXT_COLOR = (40, 40, 40)
_HEADER_COLOR = (10, 10, 10)
_MUTED_COLOR = (110, 110, 110)
_SEP_COLOR = (200, 200, 200)
_BROKEN_BG = (235, 220, 220)
_BROKEN_FG = (170, 30, 30)

# Default max number of classes per summary page before we paginate.
_DEFAULT_MAX_CLASSES_PER_PAGE = 24

# Fonts to try, in priority order. First hit wins.
_FONT_CANDIDATES_BOLD = (
    "DejaVuSans-Bold.ttf",
    "Arial Bold.ttf",
    "arialbd.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)
_FONT_CANDIDATES_REGULAR = (
    "DejaVuSans.ttf",
    "Arial.ttf",
    "arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def sanitize_filename(name: str) -> str:
    """Make ``name`` safe for use in a file name.

    Keeps ASCII letters, digits, underscore and hyphen; replaces everything
    else with underscore. Collapses runs of underscores and trims them at the
    ends. Falls back to ``'unnamed'`` if the result would be empty.
    """
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", name)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    return cleaned or "unnamed"


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _text_size(font: ImageFont.ImageFont, text: str) -> tuple[int, int]:
    """Return (width, height) for ``text`` rendered with ``font``."""
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _broken_placeholder(thumb_size: int, reason: str = "broken") -> Image.Image:
    img = Image.new("RGB", (thumb_size, thumb_size), _BROKEN_BG)
    draw = ImageDraw.Draw(img)
    font = _get_font(max(thumb_size // 12, 10))
    tw, th = _text_size(font, reason)
    draw.text(
        ((thumb_size - tw) // 2, (thumb_size - th) // 2),
        reason,
        fill=_BROKEN_FG,
        font=font,
    )
    return img


def _load_thumb(path: str, thumb_size: int) -> Image.Image:
    """Open ``path`` and fit it into a square thumb, preserving aspect ratio."""
    try:
        img = Image.open(path).convert("RGB")
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning("Failed to load image %s for grid: %s", path, exc)
        return _broken_placeholder(thumb_size)
    img = ImageOps.contain(img, (thumb_size, thumb_size), method=Image.Resampling.LANCZOS)
    return ImageOps.pad(
        img,
        (thumb_size, thumb_size),
        method=Image.Resampling.LANCZOS,
        color=_THUMB_PAD,
    )


def _paste_row(
    canvas: Image.Image,
    thumbs: list[Image.Image],
    x0: int,
    y: int,
    thumb_size: int,
    gap: int,
) -> int:
    """Paste a row of thumbs left-to-right starting at (x0, y). Returns next x."""
    x = x0
    for thumb in thumbs:
        canvas.paste(thumb, (x, y))
        x += thumb_size + gap
    return x


def create_class_grid(
    class_name: str,
    prototype_paths: list[str],
    criticism_paths: list[str],
    output_path: str | Path,
    thumb_size: int = 200,
) -> str:
    """Render and save a single-class PNG (title + Prototypes row + Criticisms row).

    Args:
        class_name: Title shown at the top.
        prototype_paths: Image paths to render in the "Prototypes" row.
        criticism_paths: Image paths to render in the "Criticisms" row.
        output_path: Where to write the PNG.
        thumb_size: Side length of each thumbnail in pixels.

    Returns:
        The output path as a string.
    """
    gap = max(thumb_size // 14, 4)
    title_font = _get_font(max(thumb_size // 8, 18), bold=True)
    label_font = _get_font(max(thumb_size // 11, 14), bold=True)
    sub_font = _get_font(max(thumb_size // 14, 11))

    # Row label column: wide enough for "Criticisms" + counts at this font size.
    label_text_w, _ = _text_size(label_font, "Criticisms")
    label_col_w = label_text_w + 2 * gap

    n_p = len(prototype_paths)
    n_c = len(criticism_paths)
    n_cols = max(n_p, n_c, 1)

    title_h = title_font.size + 2 * gap
    row_h = thumb_size + gap
    rows_used = (1 if n_p else 0) + (1 if n_c else 0)
    if rows_used == 0:
        rows_used = 1  # avoid 0-height canvas

    canvas_w = gap + label_col_w + n_cols * (thumb_size + gap) + gap
    canvas_h = title_h + rows_used * row_h + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), _BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((gap, gap), class_name, fill=_HEADER_COLOR, font=title_font)

    y = title_h
    if n_p:
        _draw_row_label(
            draw, "Prototypes", n_p, label_font, sub_font, gap, y, thumb_size
        )
        thumbs = [_load_thumb(p, thumb_size) for p in prototype_paths]
        _paste_row(canvas, thumbs, gap + label_col_w, y, thumb_size, gap)
        y += row_h
    if n_c:
        _draw_row_label(
            draw, "Criticisms", n_c, label_font, sub_font, gap, y, thumb_size
        )
        thumbs = [_load_thumb(p, thumb_size) for p in criticism_paths]
        _paste_row(canvas, thumbs, gap + label_col_w, y, thumb_size, gap)

    out = str(output_path)
    canvas.save(out)
    logger.info("Wrote class grid for %r to %s", class_name, out)
    return out


def _draw_row_label(
    draw: ImageDraw.ImageDraw,
    title: str,
    count: int,
    title_font: ImageFont.ImageFont,
    sub_font: ImageFont.ImageFont,
    x: int,
    y: int,
    thumb_size: int,
) -> None:
    _, title_h = _text_size(title_font, title)
    _, sub_h = _text_size(sub_font, "n=99")
    block_h = title_h + 2 + sub_h
    center_y = y + (thumb_size - block_h) // 2
    draw.text((x, center_y), title, fill=_HEADER_COLOR, font=title_font)
    draw.text(
        (x, center_y + title_h + 2),
        f"n={count}",
        fill=_MUTED_COLOR,
        font=sub_font,
    )


def create_summary_grid(
    results: dict,
    output_path: str | Path,
    thumb_size: int = 150,
    max_per_row: int = 8,
    max_classes_per_page: int = _DEFAULT_MAX_CLASSES_PER_PAGE,
) -> list[str]:
    """Render the multi-class overview PNG(s).

    Each class becomes one horizontal strip: ``[class name + stats] | [protos]
    | sep | [criticisms]``. If there are more than ``max_classes_per_page``
    classes, the output is paginated into ``output_path`` with a
    ``_NNN`` suffix per page (e.g. ``summary_001.png``, ``summary_002.png``).

    Args:
        results: The dict returned by :meth:`MMDCriticPipeline.select`.
        output_path: Base path for the summary PNG.
        thumb_size: Side length of each thumbnail in pixels.
        max_per_row: Maximum prototypes / criticisms to render per class
            (truncates if a class has more).
        max_classes_per_page: Maximum classes per page before pagination.

    Returns:
        List of all PNG paths written (length 1 if no pagination was needed).
    """
    classes = list(results.keys())
    if not classes:
        logger.warning("create_summary_grid: results is empty; nothing to render.")
        return []
    output_path = Path(output_path)

    pages = [
        classes[i : i + max_classes_per_page]
        for i in range(0, len(classes), max_classes_per_page)
    ]
    written: list[str] = []
    for page_idx, page_classes in enumerate(pages):
        if len(pages) == 1:
            page_path = output_path
        else:
            page_path = output_path.with_name(
                f"{output_path.stem}_{page_idx + 1:03d}{output_path.suffix}"
            )
        img = _render_summary_page(
            page_classes, results, thumb_size, max_per_row
        )
        img.save(str(page_path))
        written.append(str(page_path))

    if len(pages) > 1:
        logger.info(
            "Summary paginated: %d classes split across %d files.",
            len(classes),
            len(pages),
        )
    else:
        logger.info("Wrote summary to %s", written[0])
    return written


def _render_summary_page(
    page_classes: list[str],
    results: dict,
    thumb_size: int,
    max_per_row: int,
) -> Image.Image:
    gap = max(thumb_size // 14, 4)
    name_font = _get_font(max(thumb_size // 10, 14), bold=True)
    stats_font = _get_font(max(thumb_size // 14, 11))

    # Reserve label column wide enough for the widest class name (or 2 * thumb).
    label_w = max(
        _text_size(name_font, name)[0]
        for name in page_classes + ["Prototypes"]
    )
    label_col_w = max(label_w + 2 * gap, thumb_size * 2)

    max_p = min(
        max(len(results[c]["prototypes"]) for c in page_classes), max_per_row
    )
    max_c = min(
        max(len(results[c]["criticisms"]) for c in page_classes), max_per_row
    )
    sep_w = thumb_size // 2 + gap

    row_h = thumb_size + gap
    canvas_w = (
        gap
        + label_col_w
        + max_p * (thumb_size + gap)
        + sep_w
        + max_c * (thumb_size + gap)
        + gap
    )
    canvas_h = gap + len(page_classes) * row_h + gap

    canvas = Image.new("RGB", (canvas_w, canvas_h), _BG)
    draw = ImageDraw.Draw(canvas)

    for row_idx, cls in enumerate(page_classes):
        r = results[cls]
        y = gap + row_idx * row_h
        # Class label + stats
        name_w, name_h = _text_size(name_font, cls)
        _, stats_h = _text_size(stats_font, "Mg")
        block_h = name_h + 4 + stats_h
        text_y = y + (thumb_size - block_h) // 2
        draw.text((gap, text_y), cls, fill=_HEADER_COLOR, font=name_font)
        stats = (
            f"n={r.get('n_class_images', '?')}  "
            f"mmd²={r.get('mmd_squared', 0.0):.4g}"
        )
        draw.text(
            (gap, text_y + name_h + 4),
            stats,
            fill=_MUTED_COLOR,
            font=stats_font,
        )

        x_protos = gap + label_col_w
        proto_thumbs = [
            _load_thumb(p, thumb_size) for p in r["prototypes"][:max_per_row]
        ]
        _paste_row(canvas, proto_thumbs, x_protos, y, thumb_size, gap)

        # Always start crit column at the same x so columns align across rows
        # even when individual classes have fewer protos than max_p.
        x_sep = x_protos + max_p * (thumb_size + gap) + sep_w // 2
        draw.line(
            [(x_sep, y), (x_sep, y + thumb_size)],
            fill=_SEP_COLOR,
            width=2,
        )
        x_crits = x_protos + max_p * (thumb_size + gap) + sep_w
        crit_thumbs = [
            _load_thumb(p, thumb_size) for p in r["criticisms"][:max_per_row]
        ]
        _paste_row(canvas, crit_thumbs, x_crits, y, thumb_size, gap)

    return canvas
