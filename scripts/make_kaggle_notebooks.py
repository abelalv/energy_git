"""Genera los tres notebooks de Kaggle (T4 x2) desde una sola fuente.

Uso: ``python scripts/make_kaggle_notebooks.py``. Los notebooks son orquestadores finos:
copian el código del dataset privado ``<usuario>/energia-2-code`` (o clonan GitHub),
preparan los datos y llaman a ``ram_experiments``. La lógica científica vive en
``src/ram_experiments``.

* ``01_e0_e1``: CPU. Puerta E0/E1 + regresiones de auditoría + 227 checks.
* ``02_pilot``: GPU T4 x2. Piloto de 36 runs y presupuesto medido (horas y sesiones).
* ``03_main_session``: GPU T4 x2. Una sesión del benchmark (E2 + E4). Restaura el
  estado de la sesión anterior (adjunta como entrada), entrena hasta poco antes del
  límite de Kaggle y empaqueta el estado acumulado para la sesión siguiente.

Todas las rutas se pueden sobrescribir con variables de entorno (``RAM_WORKING``,
``RAM_INPUT``, ``RAM_TMP``...) para simular Kaggle en local.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"

CONFIG_MARKER = "RAM_CONFIG = {"

CONFIG = r"""# Configuración de la sesión. kaggle_ops.py puede reescribir estos valores al subir.
import os

RAM_CONFIG = {
    "RAM_SESSION_LIMIT_HOURS": "9",   # límite por sesión de Kaggle (súbelo si tu cuenta permite 12)
    "RAM_RESERVE_MINUTES": "45",      # margen final para empaquetar y guardar la salida
    "RAM_WORKERS": "",                # vacío = 2 workers por GPU (4 en T4 x2)
    "RAM_MAX_TRAIN_SECONDS": "",      # tope opcional del entrenamiento en esta sesión
}
for key, value in RAM_CONFIG.items():
    if value != "":
        os.environ.setdefault(key, value)
print({key: os.environ.get(key) for key in RAM_CONFIG})
"""

SETUP = r'''import json, pathlib, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = pathlib.Path(os.environ.get("RAM_WORKING", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("RAM_INPUT", "/kaggle/input"))
TMP = pathlib.Path(os.environ.get("RAM_TMP", "/tmp/ram"))
CODE = TMP / "energia-2"
SUMMARY = WORK / "summary"
for folder in (WORK, TMP, SUMMARY):
    folder.mkdir(parents=True, exist_ok=True)


def sh(args, check=True):
    """Ejecuta un comando mostrando su salida en el log del notebook."""
    args = [str(item) for item in args]
    print("$", " ".join(args), flush=True)
    return subprocess.run(args, check=check)


def cli_json(*args):
    """Llama a la CLI y devuelve su salida JSON (muestra stderr si falla)."""
    completed = subprocess.run(
        [sys.executable, "-m", "ram_experiments.cli", *map(str, args)],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        print(completed.stdout[-4000:])
        print(completed.stderr[-4000:])
        raise RuntimeError(f"ram_experiments.cli {args[0]} falló")
    return json.loads(completed.stdout)


def find_code():
    """Dataset privado con energia-2-code.zip (o ya descomprimido)."""
    for archive in sorted(INPUT.rglob("energia-2-code*.zip")):
        target = TMP / "code-unzip"
        shutil.rmtree(target, ignore_errors=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(target)
        for path in sorted(target.rglob("pyproject.toml")):
            if (path.parent / "src" / "ram_experiments").is_dir():
                return path.parent
    for path in sorted(INPUT.rglob("pyproject.toml")):
        if (path.parent / "src" / "ram_experiments").is_dir():
            return path.parent
    return None


source = find_code()
shutil.rmtree(CODE, ignore_errors=True)
if source is not None:
    shutil.copytree(source, CODE, symlinks=True)
    sh(["chmod", "-R", "u+w", CODE])
    print("código desde el dataset:", source)
else:
    url = os.environ.get("RAM_REPO_URL", "https://github.com/abelalv/energia-2.git")
    ref = os.environ.get("RAM_REPO_REF", "")
    sh(["git", "clone", "--depth", "1", *(["--branch", ref] if ref else []), url, CODE])
    print("AVISO: código clonado de GitHub; para el benchmark usa el dataset energia-2-code")

os.chdir(CODE)
sys.path.insert(0, str(CODE / "src"))
os.environ["PYTHONPATH"] = os.pathsep.join([str(CODE / "src"), os.environ.get("PYTHONPATH", "")])
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("RAM_EXECUTION_HOST", "kaggle")
print("cwd:", pathlib.Path.cwd())
'''

FINGERPRINT = r"""MANIFEST = pathlib.Path(os.environ.get("RAM_MANIFEST", "configs/{manifest}.jsonl")).resolve()
check = cli_json("run", "--manifest", MANIFEST, "--dry-run")
fingerprint = check["fingerprint_check"]
print("runs en el manifiesto:", check["n_planned"])
print("huella del código:", fingerprint["current"][:16], "| coincide:", fingerprint["matches"])
if not fingerprint["matches"]:
    raise SystemExit(
        "El manifiesto no corresponde a este código. Regenera los manifiestos en tu PC "
        "y vuelve a subir el dataset energia-2-code (kaggle_ops.py upload-code)."
    )
"""

GPU = r"""import torch

N_GPUS = torch.cuda.device_count()
for index in range(N_GPUS):
    properties = torch.cuda.get_device_properties(index)
    print(f"GPU {index}: {properties.name}, {properties.total_memory / 1024**3:.1f} GiB")
print("CPUs lógicas:", os.cpu_count(), "| torch", torch.__version__, "| CUDA", torch.version.cuda)
if N_GPUS == 0 and os.environ.get("RAM_ALLOW_CPU") != "1":
    raise SystemExit("No hay GPU. En Settings -> Accelerator elige 'GPU T4 x2' y vuelve a correr.")
if N_GPUS == 1:
    print("AVISO: solo 1 GPU visible (¿P100?). Se usará una; el benchmark sigue siendo válido.")
DEVICE = "cuda" if N_GPUS else "cpu"
GPUS = ",".join(str(index) for index in range(max(N_GPUS, 1)))
WORKERS = int(os.environ.get("RAM_WORKERS") or 2 * max(N_GPUS, 1))
print("DEVICE", DEVICE, "| GPUS", GPUS, "| WORKERS", WORKERS)
sh([sys.executable, "-m", "ram_experiments.cli", "env-check", "--device", DEVICE,
    "--out", SUMMARY / "hardware.json"], check=False)
"""

CPU_ENV = r"""sh([sys.executable, "-m", "ram_experiments.cli", "env-check", "--device", "cpu",
    "--out", SUMMARY / "hardware.json"], check=False)
"""

DATA = r"""DATA_DIR = pathlib.Path(os.environ["RAM_DATA_DIR"]) if os.environ.get("RAM_DATA_DIR") else None
if DATA_DIR is None:
    for path in sorted(INPUT.rglob("mnist_{split}.npz")):
        if (path.parent / "fashion_mnist_{split}.npz").exists():
            DATA_DIR = path.parent
            print("datos desde un dataset adjunto:", DATA_DIR)
            break
if DATA_DIR is None:
    DATA_DIR = TMP / "data" / "processed"
    if not (DATA_DIR / "fashion_mnist_{split}.npz").exists():
        sh([sys.executable, "-m", "ram_experiments.cli", "prepare-data",
            "--datasets", "mnist,fashion_mnist",
            "--raw-dir", TMP / "data" / "raw", "--processed-dir", DATA_DIR])
for manifest in DATA_DIR.glob("*_manifest.json"):
    shutil.copy2(manifest, SUMMARY / manifest.name)  # hashes de los splits
print("data dir:", DATA_DIR, sorted(path.name for path in DATA_DIR.glob("*.npz")))
"""

E0 = r"""try:
    import cvxpy
    has_clarabel = "CLARABEL" in cvxpy.installed_solvers()
except ImportError:
    has_clarabel = False
if not has_clarabel:
    sh([sys.executable, "-m", "pip", "install", "-q", "cvxpy>=1.5"])

sh([sys.executable, "-m", "ram_experiments.cli", "verify", "--suite", "E0,E1,AUDIT",
    "--out", WORK / "E0"], check=False)
sh([sys.executable, "mathematical_checks/verify_mathematics.py"], check=False)
report = json.loads((WORK / "E0" / "E0_E1_report.json").read_text())
print(report["stdout"][-3000:])
print("E0/E1:", report["status"])
if report["status"] != "passed":
    raise SystemExit("E0/E1 falló: NO lances el piloto ni el benchmark. Revisa el informe.")
"""

PILOT = r"""LIMIT_H = float(os.environ.get("RAM_SESSION_LIMIT_HOURS", "9"))
RESERVE = float(os.environ.get("RAM_RESERVE_MINUTES", "45")) * 60
RUNS = TMP / "runs"
budget = int(LIMIT_H * 3600 - (time.time() - T0) - RESERVE)
if os.environ.get("RAM_MAX_TRAIN_SECONDS"):
    budget = min(budget, int(os.environ["RAM_MAX_TRAIN_SECONDS"]))
print("presupuesto de entrenamiento (s):", budget)
try:
    sh([sys.executable, "scripts/run_parallel.py", "--manifest", MANIFEST, "--stage", "pilot",
        "--gpus", GPUS, "--workers", WORKERS, "--device", DEVICE, "--run-root", RUNS,
        "--data-dir", DATA_DIR, "--max-seconds", budget, "--log-dir", WORK / "logs" / "pilot",
        "--stagger-seconds", "3"], check=False)
finally:
    # Horas útiles por sesión del benchmark = límite - (preparación + margen) ~ límite - 1 h.
    sh([sys.executable, "-m", "ram_experiments.cli", "budget", "--pilot-manifest", MANIFEST,
        "--manifest", "configs/main_manifest.jsonl", "--run-root", RUNS,
        "--out", SUMMARY / "budget.json", "--session-hours", f"{LIMIT_H - 1.0:.2f}"], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "analyze", "--manifest", MANIFEST,
        "--run-root", RUNS, "--out", SUMMARY / "analysis"], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "pack-state", "--run-root", RUNS,
        "--out", WORK / "pilot_state", "--session", "0", "--manifest", MANIFEST], check=False)
"""

RESTORE = r"""RUNS = TMP / "runs"
restored = cli_json("restore-state", "--search", INPUT, "--run-root", RUNS,
                    "--out", SUMMARY / "restore.json")
SESSION = int(restored["session"]) + 1
print("sesión anterior:", restored["session"], "| esta sesión:", SESSION)
if restored["restored"]:
    print("estado restaurado desde", restored["source"])
else:
    print("no hay estado previo: esta es la primera sesión")
sh([sys.executable, "-m", "ram_experiments.cli", "progress", "--manifest", MANIFEST,
    "--run-root", RUNS], check=False)
"""

MAIN = r"""LIMIT_H = float(os.environ.get("RAM_SESSION_LIMIT_HOURS", "9"))
RESERVE = float(os.environ.get("RAM_RESERVE_MINUTES", "45")) * 60
STAGE = os.environ.get("RAM_STAGE", "main")  # main = E2 + E4 en una sola cola
budget = int(LIMIT_H * 3600 - (time.time() - T0) - RESERVE)
if os.environ.get("RAM_MAX_TRAIN_SECONDS"):
    budget = min(budget, int(os.environ["RAM_MAX_TRAIN_SECONDS"]))
print(f"sesión {SESSION}: presupuesto de entrenamiento {budget} s ({budget / 3600:.2f} h)")
runner_code = None
try:
    if budget > 600 or os.environ.get("RAM_MAX_TRAIN_SECONDS"):
        runner_code = sh([sys.executable, "scripts/run_parallel.py", "--manifest", MANIFEST,
                          "--stage", STAGE, "--gpus", GPUS, "--workers", WORKERS,
                          "--device", DEVICE, "--run-root", RUNS, "--data-dir", DATA_DIR,
                          "--max-seconds", budget, "--log-dir", WORK / "logs" / f"s{SESSION:02d}",
                          "--stagger-seconds", "3"], check=False).returncode
    else:
        print("No queda tiempo para entrenar en esta sesión.")
finally:
    # Siempre se empaqueta, aunque el runner falle: es lo que reanuda la sesión siguiente.
    sh([sys.executable, "-m", "ram_experiments.cli", "pack-state", "--run-root", RUNS,
        "--out", WORK, "--session", SESSION, "--manifest", MANIFEST], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "progress", "--manifest", MANIFEST,
        "--run-root", RUNS, "--out", SUMMARY / "progress.json"], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "analyze", "--manifest", MANIFEST,
        "--run-root", RUNS, "--out", SUMMARY / "analysis"], check=False)
print("código de salida del runner:", runner_code)
"""

NEXT = r"""progress = json.loads((SUMMARY / "progress.json").read_text())
meta = json.loads((WORK / "ram_state_meta.json").read_text())
print(json.dumps(progress["by_status"], indent=2))
print(f"estado empaquetado: {meta['state_bytes'] / 1e9:.2f} GB, sha256 {meta['state_sha256'][:16]}...")
if progress["all_terminal"]:
    print("BENCHMARK TERMINADO. Descarga los resultados: python scripts/kaggle_ops.py download main")
else:
    print(f"Faltan {progress['remaining_epochs']} épocas. Lanza la sesión {SESSION + 1}: "
          "python scripts/kaggle_ops.py push main")
"""


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _notebook(cells: list[dict]) -> dict:
    ordered = [{"id": f"cell-{index:02d}", **cell} for index, cell in enumerate(cells)]
    return {
        "cells": ordered,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebooks() -> dict[str, dict]:
    return {
        "01_e0_e1/01_e0_e1.ipynb": _notebook(
            [
                _markdown(
                    "# RAM Graph Energy — E0/E1 (puerta bloqueante, CPU)\n\n"
                    "No entrena. Comprueba fórmulas, proyección (perfil float32), oráculo "
                    "CVXPY y regresiones de la auditoría. **Si falla, no sigas.**"
                ),
                _code(CONFIG),
                _code(SETUP),
                _code(CPU_ENV),
                _code(E0),
            ]
        ),
        "02_pilot/02_pilot.ipynb": _notebook(
            [
                _markdown(
                    "# RAM Graph Energy — piloto (GPU T4 x2)\n\n"
                    "36 runs de 5 épocas (seed 42, ambos datasets, 3 arquitecturas, 6 métodos) "
                    "con 4 workers en 2 GPUs. Mide tiempos y calcula el presupuesto del "
                    "benchmark: horas y número de sesiones. No toca el test."
                ),
                _code(CONFIG),
                _code(SETUP),
                _code(FINGERPRINT.replace("{manifest}", "pilot_manifest")),
                _code(GPU),
                _code(DATA.replace("{split}", "pilot")),
                _code(PILOT),
                _code(
                    "print((SUMMARY / 'budget.json').read_text()[:3000] "
                    "if (SUMMARY / 'budget.json').exists() else 'sin presupuesto')"
                ),
            ]
        ),
        "03_main_session/03_main_session.ipynb": _notebook(
            [
                _markdown(
                    "# RAM Graph Energy — sesión del benchmark (GPU T4 x2)\n\n"
                    "E2 + E4 en una sola cola, 4 workers (2 por GPU), batch 64, perfil "
                    "float32. Restaura la sesión anterior si está adjunta como entrada, "
                    "entrena hasta poco antes del límite de Kaggle y deja en la salida "
                    "`ram_state.tar` (estado completo) y `results_light.tar` (sin checkpoints)."
                ),
                _code(CONFIG),
                _code(SETUP),
                _code(FINGERPRINT.replace("{manifest}", "main_manifest")),
                _code(GPU),
                _code(DATA.replace("{split}", "main")),
                _code(RESTORE),
                _code(MAIN),
                _code(NEXT),
            ]
        ),
    }


def build() -> None:
    for relative, notebook in notebooks().items():
        path = KAGGLE / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print("escrito:", path.relative_to(ROOT))


if __name__ == "__main__":
    build()
