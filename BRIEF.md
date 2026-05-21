# BRIEF para Claude Code: `mmd-critic-modern`

> **Instrucciones para Claude Code:** Este documento describe un proyecto Python a construir desde cero. Léelo entero antes de empezar. Sigue el orden de las fases. No avances a la siguiente fase sin que la actual esté verificada. Pregúntame si algo es ambiguo, pero la mayoría de decisiones ya están tomadas.

---

## 1. Qué hay que construir

Una librería + CLI Python llamada `mmd-critic-modern` que implementa el algoritmo MMD-critic (Kim, Khanna, Koyejo, NIPS 2016) **de forma genérica para cualquier dataset de imágenes en formato `ImageFolder`** (carpetas = clases, imágenes dentro de cada carpeta).

**Caso de uso principal:** el usuario tiene una carpeta tipo:
```
mi_dataset/
├── clase_a/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── clase_b/
│   ├── img001.jpg
│   └── ...
└── clase_c/
    └── ...
```

Y ejecuta desde terminal:
```bash
mmd-critic --dataset ./mi_dataset --n-prototypes 5 --n-criticisms 3 --output ./resultados
```

Y obtiene en `./resultados/` las imágenes seleccionadas como prototipos y críticas para cada clase, más visualizaciones y metadatos.

---

## 2. Decisiones de diseño tomadas (NO discutir)

1. **Backbone único de entrada: CLIP** (vía `open_clip_torch`). Por defecto `ViT-B-32` con pesos `openai`. Diseñado para que sea fácil cambiar el modelo desde CLI (`--model`).

2. **Selección por clase, no global.** Para cada clase se construye su propia matriz K (n_clase × n_clase) y se aplican MMD-critic. Esto evita el problema de O(n²) en RAM con datasets grandes.

3. **Interfaz primaria: CLI** con `argparse`. La librería es importable como módulo Python pero el caso de uso principal es desde terminal.

4. **Algoritmo en NumPy puro.** PyTorch solo para extraer embeddings con CLIP. La selección greedy es NumPy.

5. **Cacheo obligatorio de embeddings.** Recomputar embeddings de miles de imágenes es lento; se cachean en disco con hash del dataset.

6. **Kernel por defecto: RBF.** Con auto-gamma por heurístico de mediana de distancias.

7. **Regularizador para criticisms: logdet.** Es lo recomendado por el paper.

---

## 3. Estructura del proyecto

```
mmd-critic-modern/
├── README.md
├── pyproject.toml
├── .gitignore
├── mmd_critic/
│   ├── __init__.py
│   ├── core.py              # Algoritmo MMD-critic (NumPy)
│   ├── kernels.py           # RBF + auto-gamma
│   ├── embeddings.py        # Extractor CLIP (open_clip)
│   ├── data.py              # Loader ImageFolder
│   ├── pipeline.py          # Pipeline per-class
│   ├── visualize.py         # Grids de imágenes
│   ├── cache.py             # Cacheo en disco
│   └── cli.py               # CLI
├── tests/
│   ├── __init__.py
│   ├── test_core.py
│   ├── test_kernels.py
│   └── test_pipeline.py
└── examples/
    └── README.md
```

---

## 4. Especificación de cada módulo

### 4.1 `core.py` — Algoritmo MMD-critic

Dos funciones puras que operan sobre matrices NumPy:

```python
def select_prototypes(
    K: np.ndarray,
    num_prototypes: int,
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy submodular para maximizar J_b(S) (ec. 6 del paper).
    Retorna índices en el sistema de coordenadas original de K."""

def select_criticisms(
    K: np.ndarray,
    prototype_indices: np.ndarray,
    num_criticisms: int,
    regularizer: str = 'logdet',
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy sobre witness function regularizada (ec. 10 del paper).
    regularizer: 'logdet' (recomendado) o 'none'."""

def mmd_squared(K: np.ndarray, S: np.ndarray) -> float:
    """MMD²(X, X_S). Para evaluación/diagnóstico."""

def witness_function(K: np.ndarray, prototype_indices: np.ndarray) -> np.ndarray:
    """Witness function evaluada en cada punto. Para diagnóstico."""
```

**Implementación de `select_prototypes`:**

Sigue el algoritmo greedy de Algoritmo 1 del paper:

1. Inicializar `selected = []`.
2. Precalcular `colsum = (2/n) * sum_j K[:, j]`.
3. Para cada paso de selección:
   - Para cada candidato `c` no seleccionado: calcular el incremento de J_b al añadirlo.
   - Incremento = `colsum[c] - (2*sum_{i in S} K[i,c] + K[c,c]) / (|S|+1)`.
   - En el primer paso (|S|=0): incremento = `colsum[c] - |K[c,c]|`.
   - Añadir el candidato con mayor incremento.

**Implementación de `select_criticisms`:**

Sigue ec. 9 y 10 del paper:

1. Witness function en cada candidato: `f(c) = (1/n) sum K[c,:] - (1/m) sum K[c, protos]`.
2. Score = `|f(c)| + regularizer_term(c)`.
3. Regularizador logdet: para añadir el candidato `c` con `S` ya seleccionados, el incremento del log-det es `log(K[c,c] - K[c,S] @ inv(K[S,S]) @ K[S,c])` (complemento de Schur).
4. Actualizar `inv(K[S,S])` incrementalmente entre iteraciones.

**Importante: fusionar lo mejor de los dos repos fuente.**
- `BeenKim/MMD-critic`: lógica matemática verificada del paper.
- `maxidl/MMD-critic`: estructura de código limpia y manejo del regularizador.

NO usar PyTorch en este módulo. Solo NumPy.

### 4.2 `kernels.py` — Kernels

```python
def rbf_kernel(X: np.ndarray, gamma: float | None = None) -> np.ndarray:
    """k(x_i, x_j) = exp(-gamma * ||x_i - x_j||²).
    Si gamma=None, usa heurístico de mediana (median heuristic)."""

def auto_gamma(X: np.ndarray, n_samples: int = 1000) -> float:
    """Heurístico de mediana: gamma = 1 / (2 * mediana(d²))
    sobre una submuestra para eficiencia."""
```

Usar `sklearn.metrics.pairwise_distances` para distancias.

### 4.3 `embeddings.py` — Extractor CLIP

```python
class CLIPEmbedder:
    def __init__(
        self,
        model_name: str = 'ViT-B-32',
        pretrained: str = 'openai',
        device: str | None = None,  # auto-detect cuda/mps/cpu
        batch_size: int = 64,
    ):
        """Carga el modelo CLIP vía open_clip."""

    def encode_images(self, image_paths: list[str]) -> np.ndarray:
        """Extrae embeddings (n, d). L2-normalizados."""
```

Dependencias: `open_clip_torch`, `torch`, `PIL`.

Usar `open_clip.create_model_and_transforms()` para cargar modelo y preprocesado.

Device auto: `cuda` si disponible, sino `mps` (Mac), sino `cpu`.

Mostrar barra de progreso con `tqdm`.

### 4.4 `data.py` — Loader ImageFolder

```python
def load_imagefolder(root: str) -> tuple[list[str], np.ndarray, list[str]]:
    """
    Carga un dataset en formato ImageFolder.

    Args:
        root: ruta a la carpeta raíz que contiene subcarpetas (una por clase).

    Returns:
        image_paths: lista de paths absolutos a las imágenes.
        labels: array de int (n,) con el índice de clase de cada imagen.
        class_names: lista con los nombres de las clases (ordenadas).
    """
```

Aceptar extensiones: `.jpg, .jpeg, .png, .bmp, .webp` (case-insensitive).
Ignorar archivos ocultos (`.DS_Store`, etc).
Si una carpeta está vacía, omitirla con un warning.

### 4.5 `cache.py` — Cacheo

```python
def get_cache_path(
    cache_dir: str,
    dataset_root: str,
    model_name: str,
    pretrained: str,
) -> str:
    """Devuelve el path al fichero .npz de caché para esta combinación."""

def save_embeddings(
    cache_path: str,
    embeddings: np.ndarray,
    image_paths: list[str],
    labels: np.ndarray,
    class_names: list[str],
    metadata: dict,
) -> None:
    """Guarda embeddings y metadatos en .npz."""

def load_embeddings(cache_path: str) -> dict | None:
    """Carga embeddings cacheados. Devuelve None si no existen
    o si el dataset ha cambiado (verificación por hash de paths)."""
```

Hash basado en: lista ordenada de paths relativos + nombres de clases.

### 4.6 `pipeline.py` — Pipeline per-class

```python
class MMDCriticPipeline:
    def __init__(
        self,
        model_name: str = 'ViT-B-32',
        pretrained: str = 'openai',
        gamma: float | None = None,  # None = auto
        regularizer: str = 'logdet',
        cache_dir: str = '.mmd_cache',
        device: str | None = None,
        batch_size: int = 64,
    ):
        ...

    def fit(self, dataset_root: str) -> None:
        """Extrae embeddings de todas las clases (con caché)."""

    def select(
        self,
        n_prototypes: int,
        n_criticisms: int,
    ) -> dict:
        """
        Para cada clase, selecciona n_prototypes y n_criticisms.

        Returns:
            dict con estructura:
            {
                'class_name_1': {
                    'prototypes': [path1, path2, ...],
                    'criticisms': [path1, path2, ...],
                    'prototype_indices_global': [...],  # índices en el dataset completo
                    'criticism_indices_global': [...],
                    'mmd_squared': float,  # MMD² residual para esta clase
                },
                ...
            }
        """
```

### 4.7 `visualize.py` — Visualización

```python
def create_class_grid(
    class_name: str,
    prototype_paths: list[str],
    criticism_paths: list[str],
    output_path: str,
    thumb_size: int = 200,
) -> None:
    """
    Crea una imagen PNG con:
    - Título: nombre de la clase
    - Fila 1: prototipos (con etiqueta "Prototypes")
    - Fila 2: críticas (con etiqueta "Criticisms")
    """

def create_summary_grid(
    results: dict,
    output_path: str,
    thumb_size: int = 150,
    max_per_row: int = 8,
) -> None:
    """
    Crea una imagen PNG con vista resumen de todas las clases.
    Una fila por clase: nombre | prototipos | criticisms.
    """
```

Usar `PIL` (Pillow). Texto con la fuente por defecto del sistema (PIL `ImageDraw.text`). Si hay muchas clases, dividir en múltiples PNGs.

### 4.8 `cli.py` — Línea de comandos

Punto de entrada `mmd-critic` con `argparse`. Argumentos:

```
--dataset PATH            (required) Ruta al ImageFolder.
--output PATH             (default: ./mmd_results) Carpeta de salida.
--n-prototypes INT        (default: 5) Prototipos por clase.
--n-criticisms INT        (default: 3) Críticas por clase.
--model STR               (default: ViT-B-32) Modelo CLIP de open_clip.
--pretrained STR          (default: openai) Pesos pre-entrenados.
--gamma FLOAT             (default: None=auto) Gamma del kernel RBF.
--regularizer STR         (default: logdet) Regularizador: 'logdet' o 'none'.
--cache-dir PATH          (default: .mmd_cache) Caché de embeddings.
--batch-size INT          (default: 64)
--device STR              (default: None=auto) 'cuda', 'mps', 'cpu', None.
--no-visualize            (flag) No generar PNGs.
--verbose                 (flag) Logs detallados.
```

**Estructura de la carpeta de salida:**

```
mmd_results/
├── run_metadata.json           # Configuración, tiempo, versiones, etc.
├── results.json                # Resultados estructurados (paths seleccionados)
├── summary.png                 # Vista resumen
├── class_clase_a.png           # Visualización por clase
├── class_clase_b.png
├── ...
└── selected_images/
    ├── clase_a/
    │   ├── prototypes/
    │   │   ├── 01_img047.jpg   # Copia de la imagen original
    │   │   └── ...
    │   └── criticisms/
    │       └── ...
    └── clase_b/
        └── ...
```

---

## 5. Tests obligatorios

### 5.1 `tests/test_core.py`

**Test crítico**: verificar que las funciones devuelven los mismos resultados que las del paper original cuando se aplican al mismo input.

Como no podemos descargar USPS aquí, usar tests sintéticos:

1. **Test de submodularidad**: para una matriz K aleatoria 50×50 PSD, verificar que `J_b(S ∪ {x}) - J_b(S)` decrece con |S| para el mismo x.

2. **Test de propiedad básica**: `select_prototypes(K, 1)` debe devolver el índice con mayor `colsum[i] - K[i,i]`.

3. **Test de coherencia con MMD²**: si seleccionamos m prototipos con `select_prototypes`, `mmd_squared(K, S)` debe ser menor que para una selección aleatoria de m índices (con probabilidad >95% sobre 100 repeticiones).

4. **Test de witness function**: la suma de la witness function sobre todos los puntos debe ser cero (propiedad teórica si los prototipos son una submuestra del dataset).

5. **Test de criticisms únicos**: las críticas no deben repetirse ni solaparse con los prototipos.

6. **Test de regularizador logdet**: las críticas con logdet deben ser más "diversas" (mayor distancia media entre ellas) que con `regularizer='none'`.

### 5.2 `tests/test_kernels.py`

1. RBF kernel: matriz simétrica, diagonal = 1, valores en (0, 1].
2. RBF kernel: para X idéntico, K = matriz de unos.
3. `auto_gamma` retorna un float positivo.

### 5.3 `tests/test_pipeline.py`

Test de integración con un dataset sintético:

1. Crear carpeta temporal con 3 clases, 10 imágenes RGB aleatorias 64×64 cada una.
2. Ejecutar pipeline completo con `n_prototypes=2, n_criticisms=1`.
3. Verificar: estructura de salida correcta, número de imágenes seleccionadas, paths existen, JSON tiene los campos esperados.

---

## 6. Fases de implementación

**No avances a la siguiente fase sin que los tests de la actual pasen.**

### Fase 1: Núcleo (`core.py` + `kernels.py` + `tests/test_core.py` + `tests/test_kernels.py`)
- Implementar `core.py` y `kernels.py`.
- Implementar los 6 tests de `test_core.py` y los 3 de `test_kernels.py`.
- Ejecutar `pytest tests/test_core.py tests/test_kernels.py -v` y verificar que todos pasan.
- **No avanzar si fallan.**

### Fase 2: Datos y embeddings (`data.py` + `embeddings.py` + `cache.py`)
- Implementar los tres módulos.
- Hacer test manual con un dataset mini sintético: crear 3 carpetas con 5 imágenes RGB aleatorias 64x64 cada una, ejecutar `load_imagefolder` + `CLIPEmbedder.encode_images` y verificar que devuelve embeddings con shape esperado.
- Verificar que el caché funciona: segunda ejecución debe ser instantánea.

### Fase 3: Pipeline (`pipeline.py` + `tests/test_pipeline.py`)
- Implementar `pipeline.py` integrando los módulos anteriores.
- Implementar y ejecutar `test_pipeline.py`.

### Fase 4: Visualización (`visualize.py`)
- Implementar grids con PIL.
- Test manual: con el dataset sintético de fase 3, generar las visualizaciones y abrirlas para verificar visualmente.

### Fase 5: CLI (`cli.py`)
- Implementar el CLI completo.
- Test manual: ejecutar desde terminal con el dataset sintético.
- Verificar estructura de la carpeta de salida.

### Fase 6: Empaquetado y documentación
- Crear `pyproject.toml` con dependencias y entry point para `mmd-critic`.
- Crear `requirements.txt` (mismo contenido en formato simple).
- Crear `.gitignore` (incluir `.mmd_cache/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `mmd_results/`).
- Crear `README.md` con: descripción, instalación, ejemplo de uso CLI, ejemplo de uso como librería, referencias al paper.
- Crear `examples/README.md` con ejemplos detallados.

---

## 7. Dependencias

`pyproject.toml`:

```toml
[project]
name = "mmd-critic-modern"
version = "0.1.0"
description = "MMD-critic modernizado con CLIP, aplicable a cualquier ImageFolder."
requires-python = ">=3.10"
dependencies = [
    "numpy>=1.24",
    "scikit-learn>=1.3",
    "open_clip_torch>=2.20",
    "torch>=2.0",
    "Pillow>=10.0",
    "tqdm>=4.65",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
]

[project.scripts]
mmd-critic = "mmd_critic.cli:main"

[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"
```

---

## 8. Criterios de éxito

El proyecto está terminado cuando:

1. Todos los tests pasan (`pytest tests/ -v`).
2. Ejecutar desde terminal funciona:
   ```bash
   pip install -e .
   mmd-critic --dataset /ruta/a/imagefolder --n-prototypes 5 --n-criticisms 3 --output ./out
   ```
3. Se generan los PNGs de visualización y los JSON correctos.
4. La segunda ejecución sobre el mismo dataset usa el caché y es rápida (<5 segundos para la extracción).
5. El README explica claramente cómo usarlo.

---

## 9. Referencias

- **Paper original:** Kim, B., Khanna, R., Koyejo, O. (2016). *Examples are not Enough, Learn to Criticize! Criticism for Interpretability.* NeurIPS 2016.
- **Repo oficial (Python 2):** https://github.com/BeenKim/MMD-critic
- **Versión PyTorch (referencia limpia):** https://github.com/maxidl/MMD-critic
- **OpenCLIP:** https://github.com/mlfoundations/open_clip

---

## 10. Notas finales

- Código en inglés (nombres de variables, comentarios, docstrings).
- Docstrings estilo Google.
- Type hints en todas las funciones públicas.
- No usar `print` para logs; usar el módulo `logging` con nivel configurable desde el CLI con `--verbose`.
- Manejo de errores explícito (no `except: pass`).
- El código debe correr en CPU si no hay GPU disponible.
- Comentarios donde el algoritmo lo justifique (especialmente en `core.py`, citar la ecuación correspondiente del paper).

---

**Empieza por la Fase 1. Cuando los tests de la Fase 1 pasen, dime que has terminado esa fase antes de avanzar a la Fase 2.**
