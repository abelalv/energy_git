# results/

Salidas generadas por `make reproduce` (o `uv run python scripts/reproduce.py`) a partir
de `analysis/runs.csv`. No se editan a mano.

| Ruta | Contenido |
|---|---|
| `figures/fig_calibration.{pdf,png}` | Figura 1: calibración de WD y NUC a lo largo de la rejilla de coeficientes. |
| `figures/fig_tradeoff.{pdf,png}` | Figura 2: diferencia de precisión frente a energía relativa. |
| `figures/fig_matched.{pdf,png}` | Figura 3: comparación a energía emparejada en `α = 0.8`. |
| `tables/tab_arquitecturas.{tex,csv}` | Tabla 1: anchuras y número de parámetros. |
| `tables/tab_e2_accuracy.tex` | Tabla 3: precisión de validación y diferencias emparejadas. |
| `tables/tab_e2_energy.tex` | Tabla 4: energía y factibilidad por método y presupuesto. |
| `tables/tab_e4.tex` | Tabla 5: asignación por capas frente a ADMM conjunto. |
| `csv/*.csv` | Datos detrás de las tablas (calibración y diferencias emparejadas). |
| `numbers/results_numbers.{tex,json}` | 297 cifras citadas en el texto, como macros y como JSON. |

Las tablas `.tex` son fragmentos `booktabs` (no el manuscrito del artículo): contienen
solo el cuerpo de cada tabla y están pensadas para `\input` o para inspección. Los CSV y
el JSON permiten verificar los mismos números sin LaTeX.

La suite `tests/test_reproducibility.py` regenera todo en un directorio temporal y exige
igualdad byte a byte con las tablas y los CSV versionados aquí.
