# Kaggle (GPU T4 x2, float32) — guía paso a paso

Protocolo `RAM-2026-10-13-v1`, perfil `float32-train_float32-cpu-projection`.

```text
 Tu PC                                Kaggle
 ─────                                ──────
 upload-code ──► dataset privado energia-2-code (el código + manifiestos congelados)
 push e0     ──► 01 E0/E1 (CPU, no gasta cuota GPU)           ─► download e0
 push pilot  ──► 02 piloto, T4 x2 (36 runs, ~30–60 min)        ─► download pilot  (horas y sesiones)
 push main   ──► 03 sesión s01, T4 x2 (hasta ~8 h)             ─┐
 push main   ──► 03 sesión s02 (adjunta la salida de s01)      ─┤ … hasta "BENCHMARK TERMINADO"
 push main   ──► 03 sesión s03 (adjunta la salida de s02)      ─┘
 download main ◄─ resultados de la última sesión (verificados con SHA-256)
```

## Cómo usa las dos GPUs

Cada sesión lanza **4 workers independientes, 2 por GPU** (`scripts/run_parallel.py`),
que toman runs de una **cola compartida** con reservas atómicas: ningún run se entrena
dos veces y los workers rápidos siguen tomando trabajo. Primero van las 30 referencias
STD y después el resto, del más largo al más corto. E2 y E4 van en la misma cola; las
dependencias (STD de cada τ, padre ADMM de cada continuación 25→100) se resuelven solas.

No es `DataParallel` ni DDP: cada run conserva batch 64, su semilla, el orden de
minibatches y el perfil float32. Por eso el resultado de un run no depende de la GPU,
del worker ni de en qué sesión se cortó (probado: runs cortados y reanudados dan
`final.pt` idénticos bit a bit a una corrida sin cortes).

## Cuánto tarda

Estimación antes del piloto, con 4 workers en T4 x2: **9–23 h de cómputo (12–30 h con
el margen del protocolo, +20 % y +10 %), es decir 2–4 sesiones de ~8 h.** El cuello de
botella no son las GPUs sino la CPU (≈ 4 vCPU): las 1.55 millones de proyecciones de
PSGD-M se hacen en CPU. La cuota gratuita de GPU es de unas 30 h por semana: si el
piloto da más, el benchmark se reparte en dos semanas. **El piloto calcula el número
real** (`download pilot` imprime horas y sesiones).

## 1. Una sola vez: preparar tu PC y tu cuenta

1. **Cuenta de Kaggle verificada por teléfono** (Settings → Phone verification). Sin eso
   no hay GPU ni internet en los notebooks.
2. **CLI de Kaggle** (en WSL/Ubuntu o en Windows, con Python 3.11 o más):
   ```bash
   pip install -U kaggle
   ```
3. **Token de API**: kaggle.com → tu foto → **Settings** → **API** → **Generate New Token**.
   Guarda el valor en el archivo `~/.kaggle/access_token` (en Windows,
   `C:\Users\<tu-usuario>\.kaggle\access_token`) o en la variable `KAGGLE_API_TOKEN`.
   El `kaggle.json` antiguo (`~/.kaggle/kaggle.json`) también funciona.
4. **El código**: descomprime el zip (o aplica el parche en tu clon) y entra a la carpeta:
   ```bash
   cd energia-2
   python scripts/kaggle_ops.py check --user TU_USUARIO
   ```
   Debe decir "credenciales OK" y que ambos manifiestos **coinciden** con el código.
   No hace falta tener PyTorch instalado en tu PC para operar Kaggle.

## 2. Subir el código (dataset privado)

```bash
python scripts/kaggle_ops.py upload-code
```

Crea el dataset privado `TU_USUARIO/energia-2-code` con `energia-2-code.zip` (código y
manifiestos congelados, sin datos ni resultados). Kaggle tarda 1–3 minutos en procesarlo.

> **No cambies el código durante el benchmark.** Si cambias `src/`, `pyproject.toml` o
> `uv.lock`, cambia la huella de código: las sesiones siguientes se niegan a restaurar
> el estado (los `run_id` ya no coincidirían). `upload-code` te lo impide si ya
> lanzaste sesiones (`--force` solo para empezar de cero).

## 3. E0/E1 (puerta obligatoria, CPU)

```bash
python scripts/kaggle_ops.py push e0
python scripts/kaggle_ops.py status e0 --wait     # consulta cada 10 min
python scripts/kaggle_ops.py download e0          # debe imprimir "E0/E1: passed"
```

Si no dice `passed`, **no sigas**: el notebook también falla a propósito.

## 4. Piloto (T4 x2)

```bash
python scripts/kaggle_ops.py push pilot
python scripts/kaggle_ops.py status pilot --wait
python scripts/kaggle_ops.py download pilot
```

`download pilot` imprime la tabla del presupuesto (horas por método, rango mínimo–máximo,
con margen) y **cuántas sesiones** necesita el benchmark. Según el protocolo, ese
presupuesto se acuerda con los coautores antes de lanzar el benchmark. Los datos (MNIST
y Fashion-MNIST) se descargan dentro del notebook con internet activado; sus hashes
quedan en `summary/*_manifest.json`.

## 5. Benchmark: una sesión tras otra

```bash
python scripts/kaggle_ops.py push main            # sesión 1
python scripts/kaggle_ops.py status main --wait   # espera a que termine (~8–9 h)
python scripts/kaggle_ops.py push main            # sesión 2: adjunta la salida de la 1
python scripts/kaggle_ops.py status main --wait
# … repite hasta que el notebook diga "BENCHMARK TERMINADO"
```

Qué hace cada sesión:

1. Copia el código del dataset y comprueba la huella contra el manifiesto.
2. Comprueba que hay GPU (si no, se detiene antes de gastar cuota).
3. Busca la salida de la sesión anterior, **verifica su SHA-256** y restaura todos los
   runs; los completos se reutilizan y los cortados se reanudan desde su checkpoint.
4. Entrena hasta `límite − 45 min` (límite por defecto: 9 h).
5. **Siempre** empaqueta el estado acumulado (`ram_state.tar`, ~7–8 GB al final), un
   archivo ligero sin checkpoints (`results_light.tar`) y un resumen (`summary/`).

Opciones útiles:

- Si tu cuenta permite sesiones de 12 h: `push main --session-hours 12`.
- `push main` se niega si la sesión anterior no terminó (`--force` para saltarlo).
- No lances dos sesiones `main` a la vez: cada una necesita la salida de la anterior.
- Un run con `numerical_failure` no se repite automáticamente (protocolo); queda en el
  informe de fallos.

Seguimiento: `status main`, o en la web el notebook `energia-2-main-sNN` → **Logs**. Al
terminar, `summary/progress.json` dice cuántos runs faltan.

## 6. Descargar los resultados

```bash
python scripts/kaggle_ops.py download main --light   # sin checkpoints (~100–300 MB)
python scripts/kaggle_ops.py download main           # todo, con checkpoints (~7–8 GB)
```

Descarga la salida de la **última** sesión (contiene todo lo acumulado), verifica el
SHA-256, extrae los runs en `results/energia-2-main-sNN/runs` e imprime el progreso.
Con `--light` tienes todas las métricas, espectros, certificados y evaluaciones finales;
los `.pt` (pesos y checkpoints) solo hacen falta para E5/E6 y para evaluar el test.

Análisis en tu PC:

```bash
uv run python -m ram_experiments.cli analyze --manifest configs/main_manifest.jsonl \
  --run-root results/energia-2-main-sNN/runs --out analysis/main
```

El test se evalúa **una sola vez**, después de congelar la selección por validación
(`evaluate-test --confirm-frozen`, necesita la descarga completa y los datos en local:
`prepare-data`).

## 7. Sin CLI: todo desde la web

1. **Código**: `python scripts/kaggle_ops.py build-code` crea
   `dist/kaggle/code-dataset/energia-2-code.zip`. En kaggle.com → **Datasets** → **New
   Dataset** → sube ese zip, título `energia-2-code`, privado.
2. **Cada notebook**: **Create** → **New Notebook** → **File** → **Import Notebook** →
   elige `kaggle/01_e0_e1/01_e0_e1.ipynb` (o `02_pilot`, `03_main_session`).
3. Panel derecho → **Settings**: **Accelerator = GPU T4 x2** (E0: None) e
   **Internet = On**.
4. **Add Input** → **Datasets** → **Your Datasets** → `energia-2-code`.
5. Solo sesiones 2, 3…: **Add Input** → **Notebooks** → **Your Work** → la sesión
   anterior. Cada sesión es un notebook nuevo (copia el anterior con **Copy & Edit**,
   quita la entrada vieja y añade la salida de la sesión que acaba de terminar).
6. **Save Version** → **Save & Run All (Commit)**. Puedes cerrar el navegador.
7. Descarga: abre el notebook → pestaña **Output** → descarga `results_light.tar` (o
   `ram_state.tar`) y `ram_state_meta.json`.

## 8. Problemas frecuentes

| Síntoma | Causa | Qué hacer |
|---|---|---|
| "No hay GPU" al empezar | Acelerador sin elegir o cuota agotada | Settings → GPU T4 x2; revisa la cuota en tu perfil. |
| "solo 1 GPU visible" | Te asignaron P100 | Funciona igual pero más lento; para T4 x2 usa `machine_shape`/`--accelerator` (ya lo hace `push`). |
| "El manifiesto no corresponde a este código" | Cambiaste código sin regenerar manifiestos | Regenera (`manifest --stage pilot/main`), `upload-code`. |
| "the previous session ran different code" | Subiste otra versión del código a mitad del benchmark | Vuelve a la versión anterior del dataset o empieza de cero. |
| `SHA-256 mismatch` | Descarga o salida corrupta | Repite `download`; si persiste, la sesión siguiente no restaurará. |
| La CLI rechaza `--accelerator` | CLI antigua | `pip install -U kaggle` (el script ya reintenta sin ese flag). |
| Falla `prepare-data` | Servidores de MNIST caídos | Reintenta la sesión, o sube `data/processed` como dataset. |
| La sesión se cortó sin salida | Se excedió el límite real | Baja `--session-hours` (p. ej. 8.5) y relanza: se pierde solo esa sesión. |

## 9. Reglas que no cambian

- E0/E1 antes de entrenar; test bloqueado hasta congelar la selección.
- Semillas 42, 123, 456, 789, 1024; no se descartan semillas ni fallos.
- Todo el benchmark en una sola plataforma (no mezcles runs de Kaggle y del Legion: E6
  compara costos en la misma máquina).
- `environment.json`/`config.json` de cada run registran GPU, CPU, versiones y
  `concurrent_workers`; los tiempos con 4 workers no son tiempos aislados.

> Estos notebooks se probaron en una simulación local de Kaggle (misma estructura de
> `/kaggle/input` y `/kaggle/working`, en CPU): E0, piloto y dos sesiones encadenadas
> con corte a mitad de un run. Aún no se han ejecutado en Kaggle; la primera ejecución
> registra el hardware real en `summary/hardware.json`.
