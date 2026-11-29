# RAM Graph Energy — reproducción de resultados

Código, configuraciones y métricas agregadas para reproducir **las figuras y las tablas
del artículo** *Graph Energy Bounds and Global Nuclear-Norm Budgets in Fully Connected
Neural Networks* (protocolo `RAM-2026-10-13-v1`).

Este repositorio **no incluye el manuscrito**: no hay archivos LaTeX del artículo, ni su
PDF, ni la carpeta `manuscript/`. Solo contiene el código, los datos agregados y los
scripts que generan las figuras y tablas.

---

## Contenido reproducible

| Resultado del artículo | Script | Salida |
|---|---|---|
| Tabla 1 — arquitecturas y parámetros | `scripts/tabla_arquitecturas.py` | `results/tables/tab_arquitecturas.tex` · `.csv` |
| Tabla 3 — precisión de validación (E2) | `scripts/resultados_articulo.py` | `results/tables/tab_e2_accuracy.tex` |
| Tabla 4 — energía y factibilidad (E2) | `scripts/resultados_articulo.py` | `results/tables/tab_e2_energy.tex` |
| Tabla 5 — asignación por capas (E4) | `scripts/resultados_articulo.py` | `results/tables/tab_e4.tex` |
| Figura 1 — calibración WD/NUC | `scripts/resultados_articulo.py` | `results/figures/fig_calibration.pdf` · `.png` |
| Figura 2 — precisión frente a energía | `scripts/resultados_articulo.py` | `results/figures/fig_tradeoff.pdf` · `.png` |
| Figura 3 — comparación a energía emparejada | `scripts/resultados_articulo.py` | `results/figures/fig_matched.pdf` · `.png` |
| Cifras citadas en el texto (297 macros) | `scripts/resultados_articulo.py` | `results/numbers/results_numbers.tex` · `.json` |
| Datos detrás de cada tabla | `scripts/resultados_articulo.py` | `results/csv/E2_*.csv`, `E4_*.csv` |

La Tabla 2 del artículo (disposición de la evidencia histórica) es cualitativa: resume la
auditoría del código previo, no se calcula a partir de los runs y por eso no se regenera
aquí.

---

## Instalación

Requisitos:

- [Git](https://git-scm.com/)
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (gestiona Python 3.11 y
  todas las dependencias)
- GPU NVIDIA **opcional**: solo hace falta para reentrenar. Las figuras y tablas se
  reproducen en CPU en segundos.

```bash
git clone <URL-DEL-REPOSITORIO> Repo_git
cd Repo_git
uv sync --locked
```

`uv sync` instala NumPy, SciPy, Matplotlib, PyTorch, torchvision, CVXPY y las herramientas
de desarrollo. El entorno queda fijado por `uv.lock`.

---

## Reproducir las figuras y tablas

```bash
make reproduce
```

o, sin `make` (Windows o cualquier shell):

```bash
uv run python scripts/reproduce.py
```

La ejecución tarda unos segundos y escribe todo en `results/`:

```text
results/
├── figures/   fig_calibration.{pdf,png} · fig_tradeoff.{pdf,png} · fig_matched.{pdf,png}
├── tables/    tab_arquitecturas.tex · tab_e2_accuracy.tex · tab_e2_energy.tex · tab_e4.tex
├── csv/       E2_calibration.csv · E2_paired_differences.csv · E4_paired_differences.csv
└── numbers/   results_numbers.tex · results_numbers.json
```

Las tablas `.tex` son fragmentos `booktabs` listos para `\input`; los `.csv` y el `.json`
permiten verificar los mismos números sin LaTeX. Los archivos de `results/` versionados en
el repositorio son la referencia esperada: la suite de pruebas comprueba que una
regeneración produce exactamente las mismas tablas y los mismos CSV.

### De dónde salen los datos

`analysis/runs.csv` es la tabla congelada de métricas finales de los **610 runs** del
artículo: 540 de E2 y 70 de E4, sobre 5 semillas, 2 datasets, 3 arquitecturas y los seis
métodos del protocolo. Es el artefacto que consume el script de figuras y tablas.

Los directorios crudos de cada run (checkpoints, historiales, ~9.8 GB) no se incluyen. Se
regeneran entrenando; `analysis/runs.csv` se reconstruye con:

```bash
uv run python -m ram_experiments.cli analyze \
  --manifest configs/main_manifest.jsonl --run-root runs --out analysis
```

---

## Verificación

```bash
make check       # Ruff (lint + formato) + pytest completo (~12 min)
make verify-227  # 227 comprobaciones matemáticas CPU/float64 (semilla 20261013)
make e0          # E0 + E1 + regresiones de auditoría (~4 min, requiere CVXPY)
```

`make verify-227` ejecuta `mathematical_checks/verify_mathematics.py` en un directorio
temporal para no sobrescribir la salida histórica versionada. Debe reportar
`"passed": 227`.

`make e0` ejecuta la suite E0/E1 del paquete (proyección conjunta, oráculo CVXPY,
gradiente NUC, normalización espectral, manejo de fallos y reanudación) y escribe
`E0/E0_E1_report.json`.

Las pruebas de `tests/test_reproducibility.py` comprueban, entre otras cosas, que:

- las cuatro tablas y los tres CSV regenerados son idénticos a los versionados;
- las tres figuras se escriben en PDF y PNG;
- las cifras clave del artículo coinciden (`610` runs, `540` en E2, `70` en E4,
  `180` runs restringidos y `17/36` celdas de calibración con energía similar).

---

## Estructura del repositorio

```text
Repo_git/
├── src/ram_experiments/       # paquete: energía, proyección, métodos, datos, runner, CLI
├── tests/                     # suite pytest (incluye la prueba de reproducibilidad)
├── scripts/
│   ├── reproduce.py           # orquestador de figuras + tablas
│   ├── resultados_articulo.py # figuras, tablas y cifras de E2/E4
│   ├── tabla_arquitecturas.py # Tabla 1
│   ├── run_parallel.py        # ejecución paralela de manifiestos en GPU
│   └── worker_shim.py         # fijado de hilos por worker
├── analysis/                  # runs.csv congelado + calibración + CSV de resultados
├── configs/                   # protocolo y manifiestos de 610 runs (procedencia)
├── mathematical_checks/       # script original de las 227 comprobaciones + salidas
├── kaggle/                    # notebooks de ejecución en Kaggle (procedencia)
├── docs/                      # implementación, enmiendas y guías de ejecución
├── results/                   # figuras, tablas, cifras y CSV generados
├── Makefile
├── pyproject.toml
└── uv.lock
```

---

## Reentrenar desde cero (opcional)

Requiere GPU NVIDIA y unos 9.8 GB de disco para los runs. Los datasets se descargan con
`torchvision` y las particiones son deterministas.

```bash
make prepare-data
uv run python -m ram_experiments.cli manifest --stage main --out configs/main_manifest.jsonl
uv run python scripts/run_parallel.py \
  --manifest configs/main_manifest.jsonl --stage main --workers 4 --gpus 0
uv run python -m ram_experiments.cli analyze \
  --manifest configs/main_manifest.jsonl --run-root runs --out analysis
make reproduce
```

Los manifiestos versionados conservan la huella de código (`code_fingerprint`) con la que
se ejecutó el artículo; al regenerarlos se actualiza esa huella. El runner verifica la
coincidencia y se detiene si los fuentes cambiaron, salvo `--skip-fingerprint-check`.

Entorno de referencia del artículo:

| Componente | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (8 GB, `sm_120`) |
| Python | 3.11.18 |
| PyTorch | 2.15.0+cu132 |
| CUDA | 13.2 |
| Datos | MNIST y Fashion-MNIST (solo validación; test reservado) |

---

## Protocolo y límites

- Presupuesto global: `C_τ = {W : 2 Σ_l ‖W_l‖_* ≤ τ}` con `τ = α Ω(W_STD)` y
  `α ∈ {0.6, 0.8, 1.0}`.
- Semillas: `42, 123, 456, 789, 1024`.
- Arquitecturas: `3L`, `6L`, `9L` (235 146 / 248 682 / 266 618 parámetros).
- Métodos: STD, WD, NUC, SN, ADMM y PSGD-M.
- Todas las cifras son de **validación**; el conjunto de test no se evaluó.
- Las diferencias se emparejan por semilla; la banda práctica de ±0.5 pp es descriptiva,
  no una prueba de equivalencia.
- En ADMM el modelo primario es `W`; `Z` y `Π_{C_τ}(W)` se reportan como secundarios.
- La reproducibilidad de las figuras y tablas no depende de LaTeX ni de GPU.

---

## Procedencia

- Repositorio de origen del artículo: <https://github.com/abelalv/energia-2>
- Protocolo: `RAM-2026-10-13-v1`
- Configuración congelada: `configs/ram_v1.json`
- Manifiesto: `configs/main_manifest.jsonl` (610 runs)
- Métricas: `analysis/runs.csv`
- Comprobaciones matemáticas: `mathematical_checks/`

Las decisiones metodológicas y las enmiendas (proyección en `float32`, reanudación en
CUDA) están documentadas en `docs/`.

---

## Licencia

Distribuido bajo la [Licencia MIT](LICENSE).

## Citación

```bibtex
@article{ramirezovalle2026graph,
  title   = {Graph Energy Bounds and Global Nuclear-Norm Budgets in Fully Connected Neural Networks},
  author  = {Ram{\'i}rez Ovalle, Carlos and Alvarez, Abel and Castrill{\'o}n V{\'a}squez, Andr{\'e}s J.},
  journal = {Results in Applied Mathematics},
  year    = {2026},
  note    = {Working revision, 13 October 2026}
}
```
