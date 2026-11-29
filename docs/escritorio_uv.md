# Correr el benchmark en tu escritorio con `uv` (sin Docker)

Para una máquina propia con GPU NVIDIA, por ejemplo el Legion 5 (RTX 5060) en su Ubuntu
26.04 o en WSL2. El entorno sale **exactamente** de `uv.lock`: mismas versiones en todas
las máquinas y la misma huella de código que los manifiestos.

## Qué instala

| Paquete | Versión fijada | Nota |
|---|---|---|
| Python | 3.11 (`.python-version`) | uv lo descarga si no lo tienes |
| torch / torchvision | 2.15.0 / 0.29.2 desde PyPI | En Linux x86-64 la rueda trae **CUDA 13.2** con kernels `sm_75 … sm_120` (T4 y RTX 50xx). En Windows/macOS es solo CPU. |
| numpy / scipy | según `uv.lock` | |
| cvxpy (grupo `dev`) | 1.9.3 con CLARABEL | oráculo de E0 |
| nvidia-physicsnemo (extra opcional) | 2.2.2 | observador de épocas y exportación `.mdlus` |

El `.venv` ocupa unos 6 GB (las librerías CUDA vienen como paquetes de PyPI). No hace
falta instalar el CUDA Toolkit: solo el **driver** NVIDIA.

## 1. Requisitos (una vez)

```bash
# Driver NVIDIA: debe mostrar la RTX y "CUDA Version: 13.x" (driver 580 o más reciente)
nvidia-smi

# uv (si no lo tienes) y actualizado
curl -LsSf https://astral.sh/uv/install.sh | sh
uv self update
```

En WSL2 el driver es el de **Windows** (no instales un driver dentro de WSL); `nvidia-smi`
dentro de WSL debe funcionar igual.

## 2. Crear el entorno

```bash
cd energia-2
make install                 # = uv sync --locked
# o, con el observador/exportación de PhysicsNeMo:
make install-physicsnemo     # = uv sync --locked --extra physicsnemo
```

`--locked` obliga a usar `uv.lock` tal cual. Si uv dice que el lock está desactualizado,
**no** lo regeneres a la ligera: cambiaría la huella de código y los manifiestos dejarían
de coincidir (ver §6).

## 3. Comprobar la GPU y la puerta E0

```bash
make local-check     # falla si torch no ve CUDA; comprueba sm_120, TF32 y determinismo
make e0              # E0/E1 + regresiones (CPU, ~3 min); debe terminar en "passed"
```

`make local-check` escribe `E6/hardware.json` (GPU, VRAM, driver, CPU, versiones), que es
el inventario que pide E6.

## 4. Datos, piloto, presupuesto y benchmark

```bash
make local-data                    # MNIST + Fashion-MNIST, splits deterministas
make local-pilot WORKERS=4         # 36 runs de 5 épocas en la GPU 0
make local-budget                  # horas estimadas por celda, con margen 20 % + 10 %
make bench-nuc WORKERS=4           # ¿dónde conviene la SVD de NUC? (~3–5 min)
# si bench-nuc recomienda otro backend (p. ej. cpu):
make manifests NUC_SVD=cpu && make local-pilot WORKERS=4 && make local-budget
# tras acordar el presupuesto con los coautores:
make local-run WORKERS=4           # E2 + E4 en una sola cola (STAGE=main), de un tirón
make local-session HOURS=4         # o por sesiones de 4 h con registro térmico (§5)
make local-progress                # cuántos runs faltan
```

- **Interrupciones**: si se corta (apagón, suspensión, Ctrl+C), vuelve a lanzar el mismo
  `make local-run`. Los runs completos se reutilizan y los cortados se reanudan desde su
  último checkpoint; el resultado es idéntico bit a bit.
- **Por SSH**: lánzalo dentro de `tmux` para que siga si se cae la conexión. Deja el
  equipo enchufado y sin suspensión.
- **Workers**: 4 es un buen comienzo (cada run es pequeño y la proyección de PSGD-M usa
  CPU). Prueba 4 contra 6 en el piloto y quédate con el que dé menos horas en
  `local-budget`; usa el **mismo** número en el benchmark.
- **Observador**: `make local-run LOCAL_OBSERVER=physicsnemo` (requiere
  `make install-physicsnemo`) escribe una línea por época en el log.
- **Varias GPUs**: `GPUS=0,1 WORKERS=4`.
- **NUC domina el costo** (SVD de la penalización en cada minibatch). `make bench-nuc`
  mide la misma penalización con la SVD en la GPU (`train`, `cuda-gesvd`,
  `cuda-gesvdj`) o en la CPU (`cpu`, con `.to("cpu")`, que conserva autograd). Todas dan
  el mismo valor y gradiente; elige la más rápida **antes** de lanzar y declárala con
  `make manifests NUC_SVD=...` (queda en el hash y en `numerical_profile`).
- **Orden de la cola**: por defecto `mixed`, que alterna PSGD-M (carga la CPU) con NUC
  (carga la GPU) para usar ambos a la vez. El orden no cambia los resultados.

Estimación sin piloto para el Legion (float32, 4 workers): 4–10 h de cómputo, 6–13 h con
el margen del protocolo. `make local-budget` da el número medido.

## 5. Por sesiones, sin calentar el equipo

El benchmark completo (E2 + E4) se puede partir en sesiones de unas horas. Cada sesión
para sola al llegar a `HOURS` (los workers terminan la época en curso, guardan checkpoint y
salen) y la siguiente reanuda donde quedó. El resultado es idéntico bit a bit al de una
corrida sin cortes; se comprobó cortando por tiempo, con Ctrl+C y con la parada térmica.

### 5.1 Elegir un perfil fresco (antes del piloto)

| Ajuste | Cómo | Efecto |
|---|---|---|
| Perfil equilibrado | `powerprofilesctl set balanced`, o Fn+Q (en el Legion el botón de encendido suele quedar blanco = equilibrado, azul = silencioso) | baja el límite de potencia de la CPU |
| Sin turbo (opcional, el que más enfría) | `echo 1 \| sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo` (0 lo revierte; se pierde al reiniciar) | la CPU no sube a sus frecuencias máximas |
| Menos hilos | `THREADS=3` con `WORKERS=4`: 12 de los 24 núcleos ocupados | menos núcleos calientes a la vez |
| Ventilación | superficie dura o base refrigerante, rejillas traseras libres, tapa abierta, cargador conectado | |
| Conservación de batería (opcional) | `echo 1 \| sudo tee /sys/bus/platform/drivers/ideapad_acpi/VPC2004:*/conservation_mode`, si existe | carga solo hasta ~80 %: menos calor y desgaste con horas enchufado |

Estos ajustes cambian el **tiempo**, no los resultados. Aun así, usa los **mismos** en el
piloto y en todas las sesiones: el presupuesto se mide con ellos y E6 compara costos (cada
sesión guarda el perfil activo en `E6/sessions/<fecha>/estado_inicio.txt`). Lo que sí
cambia los resultados es `THREADS` (el redondeo de la SVD en CPU depende del número de
hilos); por eso la primera sesión lo fija y las demás lo exigen igual.

### 5.2 Medir con ese perfil y decidir `HOURS`

```bash
make local-session STAGE=pilot MANIFEST=configs/pilot_manifest.jsonl HOURS=3 THREADS=3
make local-budget SESSION_HOURS=4    # imprime cuántas sesiones de 4 h hacen falta
```

El piloto por sesión es el mismo `make local-pilot` con registro de temperaturas, así ves
cuánto se calienta el equipo con ese perfil antes de comprometerte. Para 4–5 sesiones,
`HOURS` ≈ horas con margen ÷ 5. Si el piloto sale caliente (CPU sostenida por encima de
~90 °C), apaga el turbo o baja `THREADS` y **repite el piloto**. `THREADS` no forma
parte del identificador de los runs: si ya corriste el piloto con otro valor, apártalo
antes (`mv runs/pilot runs/pilot_threads6`); si no, se reutilizaría y el presupuesto
saldría con los tiempos viejos.

### 5.3 Cada sesión

```bash
make local-session HOURS=4 THREADS=3
```

- La primera sesión fija `WORKERS`, `THREADS` y `GPUS` en `E6/sessions/config_lock.json`;
  si una sesión posterior usa otros, se niega a arrancar.
- Al final imprime el progreso antes/después, la temperatura media y máxima, y la orden
  exacta de la siguiente sesión.
- **Ctrl+C** es seguro en cualquier momento: se pierde como mucho la época en curso.
- **Parada térmica**: si la CPU llega a `TEMP_STOP` (95 °C) o la GPU a `GPU_TEMP_STOP`
  (87 °C) en 3 lecturas seguidas (~1 min), la sesión se detiene y deja
  `PARADA_TERMICA.txt`. Son límites prudentes: la CPU tolera más y se protege sola, pero
  la idea es no sostener ese calor durante horas. `TEMP_STOP=` (vacío) desactiva el límite.
- Mientras corre, impide la suspensión por inactividad (`systemd-inhibit`). No cierres la
  tapa. Por SSH, lánzala dentro de `tmux`.
- Entre sesiones deja enfriar el equipo (20–30 min basta, o hasta el día siguiente):
  nada se pierde.
- En `E6/sessions/<fecha>/` quedan `termico.csv` (CPU °C, GPU °C/W/MHz/% y carga cada
  30 s), el estado de energía al inicio y al final, el progreso y los logs de los workers.

Cuando `make local-progress` dice `TODO TERMINADO`, el benchmark está completo.

## 6. Reglas que conviene no romper

- **No mezcles plataformas**: si corres el benchmark aquí, no completes runs en Kaggle (ni
  al revés). E6 compara costos en una sola máquina.
- **El lock es parte de la identidad**: la huella de código incluye `pyproject.toml`,
  `uv.lock` y `src/`. Si cambias cualquiera, ejecuta `make manifests` **antes** de lanzar
  y nunca a mitad del benchmark (el runner se niega a ejecutar un manifiesto desfasado).
- **Finales de línea**: `.gitattributes` fija LF para que un checkout en Windows no
  cambie la huella.

## 7. Otras máquinas

- **ThinkPad sin GPU (Linux)**: `make install` funciona igual (descarga también las
  librerías CUDA, ~3 GB, que no se usan). Sirve para `make check`, `make e0` y analizar
  resultados; `make local-check` fallará a propósito porque no hay GPU.
- **Windows nativo**: la rueda de PyPI es solo CPU, así que la GPU no se usaría. Usa WSL2
  o el Ubuntu del arranque dual. Si de verdad necesitas Windows nativo con GPU, hay que
  añadir el índice CUDA de PyTorch para `sys_platform == 'win32'` y regenerar `uv.lock`
  en esa máquina (eso cambia la huella: `make manifests`).
- **Contenedor de PhysicsNeMo** (`docs/legion.md`) y **Kaggle** (`kaggle/README.md`) no
  usan `uv`: usan el PyTorch de su imagen y el código desde `src/`.

## 8. Problemas frecuentes

| Síntoma | Causa | Qué hacer |
|---|---|---|
| `make local-check`: "sin CUDA" | driver ausente/antiguo o entorno sin la rueda CUDA | `nvidia-smi`; actualiza el driver (CUDA 13.x); `make install` en Linux |
| `no kernel image is available` | torch sin `sm_120` | usa el entorno del lock (torch 2.15 cu132), no otro Python del sistema |
| `uv sync --locked` dice que el lock no coincide | editaste `pyproject.toml` | deshaz el cambio, o `uv lock` + `make manifests` antes de lanzar nada |
| uv no entiende el lock | uv muy antiguo | `uv self update` |
| `manifest code fingerprint does not match` | código o lock distinto al de los manifiestos | `make manifests` (antes de empezar) |
| Muy lento con muchos workers | CPU saturada por las proyecciones | baja `WORKERS` o `THREADS` (antes del piloto, no a mitad del benchmark) |
| `local-session`: "el benchmark empezó con …" | `WORKERS`/`THREADS`/`GPUS` distintos a los de la primera sesión | repite los mismos valores (la orden exacta sale al final de cada sesión) |
| `local-session`: "ya hay procesos del benchmark corriendo" | otra sesión sigue abierta (otra terminal o `tmux`) | espera a que termine o detenla con Ctrl+C |
| La sesión para por temperatura | perfil de rendimiento, turbo o ventilación pobre | §5.1; los runs reanudan sin pérdida |
