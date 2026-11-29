# analysis/

Métricas agregadas de los 610 runs del artículo (540 de E2 y 70 de E4).

| Archivo | Origen |
|---|---|
| `runs.csv` | Salida de `ram-experiments analyze` sobre los directorios de run. Una fila por run con `W`, `Z` y `Π_{C_τ}(W)` (columnas `w_*`, `z_*`, `pw_*`). |
| `calibration_selection.json` | Coeficiente WD/NUC seleccionado por la regla preregistrada para cada dataset, arquitectura y `α`. |
| `E2_calibration.csv` | Distancia `|Ω/τ − 1|` y coeficiente elegido por celda (Tabla 4 del artículo). |
| `E2_paired_differences.csv` | Diferencias emparejadas por semilla para E2 (Tabla 3). |
| `E4_paired_differences.csv` | Diferencias emparejadas por semilla para E4 (Tabla 5). |
| `budget.json` | Presupuesto de cómputo medido a partir del piloto. |
| `analyze.log` | Registro de la ejecución de `analyze` que produjo `runs.csv`. |

`runs.csv` es el artefacto de entrada de `scripts/resultados_articulo.py`. Los directorios
crudos de cada run (checkpoints e historiales, ~9.8 GB) no se versionan; se regeneran
entrenando y `ram-experiments analyze` vuelve a escribir este CSV.

Columnas principales de `runs.csv`:

- `run_id`, `stage` (`E2`/`E4`), `dataset`, `architecture`, `seed`, `method`, `alpha`,
  `reg_lambda`, `allocation`, `epochs`;
- `w_*`: modelo primario (ADMM) o único;
- `z_*` y `pw_*`: iterado `Z` y proyección `Π_{C_τ}(W)` en ADMM;
- `*_val_loss`, `*_val_accuracy`, `*_omega`, `*_violation`, `*_feasible`.

Todas las métricas son de **validación**; el test oficial no se evaluó.
