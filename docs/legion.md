# Ejecución en el Legion 5 con PhysicsNeMo

Guía para correr el protocolo `RAM-2026-10-13-v1` en el Lenovo Legion 5 16IAX10
(Core Ultra 9 275HX, 24 núcleos, 32 GB, RTX 5060 Laptop 8 GB, arquitectura Blackwell
`sm_120`) usando el contenedor de **NVIDIA PhysicsNeMo** como entorno de ejecución.

> El algoritmo no cambia. Mismo batch 64, mismas semillas, float32 sin AMP ni TF32,
> proyección en CPU (float32 por la enmienda del 2026-10-30, con auditoría float64). Lo que
> cambia es dónde y cómo se lanza.

## 1. Qué hace PhysicsNeMo aquí (y qué no)

| Usamos | Para qué |
|---|---|
| Contenedor `nvcr.io/nvidia/physicsnemo/physicsnemo:26.08` | PyTorch + CUDA fijados y compatibles con Blackwell (base: PyTorch NGC 26.07, CUDA 13.3, Python 3.12). Evita pelear con ruedas de PyTorch para `sm_120`. |
| `physicsnemo.utils.logging.PythonLogger` | Observador opcional: una línea por época y run (`--observer physicsnemo`), para seguir los workers por SSH. |
| `physicsnemo.core.Module` (`.mdlus`) | Exportar los modelos finales W/Z/P(W) para reutilizarlos en otras herramientas de PhysicsNeMo (`make legion-export`). Se verifica ida y vuelta bit a bit. |

| No usamos | Por qué |
|---|---|
| `StaticCaptureTraining`, AMP, CUDA graphs | El protocolo prohíbe AMP/TF32; las capturas además chocan con la proyección CPU por minibatch. |
| `physicsnemo.models.mlp.FullyConnected` | Cambia inicialización y arquitectura; rompería el emparejamiento de inicializaciones entre métodos. |
| `DistributedManager`, DDP | Cambian el batch efectivo (64). Paralelizamos con **procesos independientes**, uno por run. |

## 2. Preparar el host (una vez)

Recomendado: el **Ubuntu 26.04 nativo** del segundo disco. WSL2 funciona, pero añade una
capa y por defecto limita la RAM visible; para los tiempos de E6 conviene el nativo.

```bash
# 1) Driver NVIDIA (módulos abiertos; Blackwell los requiere)
sudo ubuntu-drivers list            # elige la rama más reciente "-open"
sudo ubuntu-drivers install         # o: sudo apt install nvidia-driver-<rama>-open
sudo reboot
nvidia-smi                          # debe listar la RTX 5060 y "CUDA Version" >= 13.x

# 2) Docker Engine (repositorio oficial de Docker) y tu usuario en el grupo docker
sudo usermod -aG docker "$USER" && newgrp docker

# 3) NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi    # prueba
```

Guía oficial (versiones fijadas y otras distribuciones):
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>.

**Driver y CUDA 13.3.** El contenedor 26.08 trae CUDA 13.3. En GPUs GeForce no hay
compatibilidad hacia adelante: si el contenedor avisa que el driver es insuficiente,
actualiza el driver o usa una etiqueta anterior cuya CUDA corresponda a tu driver
(`RAM_IMAGE=nvcr.io/nvidia/physicsnemo/physicsnemo:<tag> make legion-up`). `make
legion-check` lo detecta.

**Energía y sesiones largas.** Deja el Legion enchufado, en modo rendimiento y sin
suspensión durante los runs. Lanza los comandos dentro de `tmux` cuando entres por SSH:
si se corta la conexión, los workers siguen.

## 3. Flujo de trabajo

```bash
git clone git@github.com:abelalv/energia-2.git && cd energia-2
git checkout feat/legion-physicsnemo        # mientras no esté fusionada

make legion-up        # descarga la imagen, crea el contenedor "ram-legion" y prepara el paquete
make legion-check     # GPU, sm_120, TF32, cuBLAS, determinismo bit a bit -> E6/hardware.json
make legion-e0        # puerta E0/E1 + regresiones de auditoría; si falla, no sigas
make legion-data      # descarga MNIST y Fashion-MNIST y crea los splits deterministas

make legion-pilot WORKERS=4                 # 36 runs de 5 épocas
make legion-budget                          # horas estimadas por celda, con margen -> analysis/budget.json

# Tras acordar el presupuesto con los autores:
make legion-run STAGE=E2 WORKERS=4
make legion-run STAGE=E4 WORKERS=4          # necesita E2 completo (STD y ADMM 9L padre)
make legion-export                          # opcional: .mdlus de PhysicsNeMo
make legion-down                            # no borra runs/, data/ ni logs/
```

Seguimiento por SSH: `tail -f logs/E2-w0-observer.log`, `make legion-status` (uso de GPU),
`ls runs/.claims` (runs en curso).

### Cuánto tarda

Estimación antes del piloto (perfil float32, 4 workers): **4–10 h de reloj, 6–13 h con
el margen del protocolo** (20 % operativo + 10 % de reserva). Con float64 serían 6–13 h
(8–17 h con margen). PSGD-M (≈1.55 millones de proyecciones) y NUC (≈2.9 millones de
pasos con SVD) son casi todo el costo; el resto suma 2–5 horas-worker. El número real lo
da `make legion-budget` con los tiempos del piloto. Detalle en
[`ENMIENDA_2026-10-30_proyeccion_float32.md`](./ENMIENDA_2026-10-30_proyeccion_float32.md).

### Cuántos workers

Cada run es pequeño: con batch 64 la GPU queda casi ociosa y la proyección de
PSGD-M y ADMM corre en CPU. Por eso conviene **varios procesos sobre la misma GPU**
(`scripts/run_parallel.py`), cada uno con su run completo, en una cola compartida con
reservas atómicas (`runs/.claims/`):

- Empieza con `WORKERS=4` en el piloto y mira `make legion-status`. Estimación, no
  medida: ~0.6–0.8 GB de VRAM por worker (contexto CUDA + datos residentes), así que la
  memoria de la GPU no es el límite; lo es la CPU.
- Los hilos BLAS se reparten solos: 24 núcleos / `WORKERS`.
- La concurrencia no cambia los resultados de cada run (kernels deterministas, ver
  `make legion-check`), pero **sí los tiempos**. Para los costos de E6 mide un piloto
  perfilado aparte con `WORKERS=1`. Cada run guarda `concurrent_workers` en su entorno.

## 4. Reglas que no cambian

- **Una sola plataforma para todo el benchmark.** No mezcles runs del Legion y de Kaggle
  en E2–E4: E6 exige la misma máquina y el perfil numérico debe ser uno solo.
- **Manifiesto congelado.** El runner compara la huella de código del manifiesto con las
  fuentes y se niega a ejecutar si no coinciden. Si cambias `src/`, `pyproject.toml` o
  `uv.lock`, regenera con `make legion-manifests` (antes de lanzar, nunca a mitad).
- **Test bloqueado.** No uses `--allow-test`; el test se evalúa una vez con
  `evaluate-test --confirm-frozen` tras congelar la selección.
- **Disco.** Cada run guarda snapshots en las épocas 0, 3, 8, 15 y 25. Estimación para la
  suite completa: 10–15 GB.

## 5. Dentro del contenedor

`legion/container.sh up` crea un contenedor persistente (`sleep infinity`) que:

- monta el repositorio en `/workspace/energia-2` y corre con tu UID/GID (los archivos
  quedan a tu nombre en el host);
- importa el paquete desde `src/` con `PYTHONPATH`, sin instalar nada encima del torch de
  la imagen; solo añade CVXPY al sitio de usuario (`.container-home/`, ignorado por Git)
  para el oráculo de E0. Es la misma excepción a `uv` que Kaggle/Colab
  (`CONSTITUTION.md` §3);
- fija `CUBLAS_WORKSPACE_CONFIG=:4096:8` antes de iniciar CUDA y registra
  `RAM_CONTAINER_IMAGE` y `RAM_EXECUTION_HOST` en el `environment` de cada run.

Comandos sueltos: `legion/container.sh exec <cmd>`, `legion/container.sh shell`.

## 6. Problemas frecuentes

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| `no kernel image is available for execution on the device` | PyTorch sin kernels `sm_120` | Usa el contenedor (no un torch antiguo del sistema); `make legion-check` lo marca como `fail`. |
| `CUDA driver version is insufficient` | Driver más viejo que la CUDA de la imagen | Actualiza el driver o fija una etiqueta anterior con `RAM_IMAGE`. |
| `could not select device driver "" with capabilities: [[gpu]]` | Falta el Container Toolkit o no se reinició Docker | Repite el paso 3 de §2. |
| `permission denied ... docker.sock` | Usuario fuera del grupo `docker` | `sudo usermod -aG docker $USER` y vuelve a entrar. |
| `manifest code fingerprint does not match` | Cambiaste código después de generar el manifiesto | `make legion-manifests` (y documenta el cambio). |
| `determinismo: fail` en `legion-check` | Kernels no deterministas o variable de cuBLAS ausente | No lances el benchmark; revisa el entorno antes. |

## 7. Alternativa sin Docker: `uv` nativo (aplicada)

Desde el 2026-10-30 `uv.lock` instala torch 2.15 desde PyPI, cuya rueda para Linux trae
CUDA 13.2 con kernels `sm_120`. En el Ubuntu del Legion (o en WSL2) basta con
`make install` y los objetivos `make local-*`. Guía completa:
[`escritorio_uv.md`](./escritorio_uv.md).
