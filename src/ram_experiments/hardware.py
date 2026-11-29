"""Inventario de hardware/entorno y comprobaciones previas (E6, perfil numérico).

``env-check`` escribe el ``hardware.json`` que pide E6 (GPU/VRAM, CPU, RAM, driver,
CUDA, SO, versiones, BLAS, hilos, precisión y determinismo) y una lista de
comprobaciones con estado ``pass``/``warn``/``fail``. No sustituye a E0/E1: solo
confirma que la máquina ejecuta el perfil declarado del protocolo.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ram_experiments.config import PROTOCOL_VERSION, TrainConfig


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _cpu_model() -> str | None:
    for line in _read_text("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _memory_bytes() -> int | None:
    for line in _read_text("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    return None


def _os_release() -> str | None:
    for line in _read_text("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi() -> dict[str, Any] | None:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    query = "name,driver_version,memory.total,power.limit,clocks.max.sm,pstate"
    try:
        completed = subprocess.run(
            [executable, f"--query-gpu={query}", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"error": repr(error)}
    rows = []
    for line in completed.stdout.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        rows.append(dict(zip(query.split(","), values, strict=False)))
    return {"gpus": rows}


def _blas_info() -> dict[str, Any]:
    info: dict[str, Any] = {"torch_mkl": bool(torch.backends.mkl.is_available())}
    try:
        config = np.show_config(mode="dicts")  # NumPy >= 1.25
        build = config.get("Build Dependencies", {}) if isinstance(config, dict) else {}
        info["numpy_blas"] = build.get("blas", {}).get("name")
        info["numpy_lapack"] = build.get("lapack", {}).get("name")
    except (TypeError, AttributeError):
        info["numpy_blas"] = None
    return info


def gpu_inventory() -> list[dict[str, Any]]:
    """Propiedades CUDA de cada GPU visible y si este PyTorch la soporta."""
    if not torch.cuda.is_available():
        return []
    arch_list = torch.cuda.get_arch_list()
    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        major, minor = properties.major, properties.minor
        sm = f"sm_{major}{minor}"
        # Un PTX ``compute_XY`` con XY <= capacidad también puede ejecutarse por JIT.
        ptx_ok = any(
            arch.startswith("compute_") and int(arch.split("_")[1]) <= major * 10 + minor
            for arch in arch_list
            if arch.split("_")[1].isdigit()
        )
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "capability": [major, minor],
                "sm": sm,
                "total_memory_bytes": int(properties.total_memory),
                "multi_processor_count": int(properties.multi_processor_count),
                "native_kernels": sm in arch_list,
                "ptx_jit_possible": ptx_ok,
            }
        )
    return devices


def determinism_smoke(device: torch.device, steps: int = 20) -> dict[str, Any]:
    """Dos entrenamientos cortos idénticos deben dar pesos idénticos bit a bit.

    Usa la arquitectura 3L, batch 64, SGD-M del protocolo y datos sintéticos. Un
    resultado distinto indica kernels no deterministas o un entorno mal fijado.
    """
    from ram_experiments.models import make_model
    from ram_experiments.train import set_determinism

    config = TrainConfig()

    def run_once() -> list[torch.Tensor]:
        set_determinism(42, tf32=False)
        model = make_model("3L", 42).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=config.lr, momentum=config.momentum, nesterov=False
        )
        generator = torch.Generator().manual_seed(7)
        inputs = torch.randn(steps * 64, 784, generator=generator).to(device)
        targets = torch.randint(0, 10, (steps * 64,), generator=generator).to(device)
        for step in range(steps):
            batch = slice(step * 64, (step + 1) * 64)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
        return [parameter.detach().cpu().clone() for parameter in model.parameters()]

    first = run_once()
    second = run_once()
    identical = all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    max_difference = max(float((a - b).abs().max()) for a, b in zip(first, second, strict=True))
    return {
        "device": str(device),
        "steps": steps,
        "bitwise_identical": identical,
        "max_abs_difference": max_difference,
    }


def hardware_report(
    device: str = "auto", run_smoke: bool = True, require_cuda: bool = False
) -> dict[str, Any]:
    """Inventario completo y comprobaciones del perfil numérico declarado."""
    from ram_experiments.train import (
        configure_cuda_determinism_env,
        environment_record,
        resolve_device,
    )

    determinism_env = configure_cuda_determinism_env()
    torch_device = resolve_device(device)
    gpus = gpu_inventory()
    release = platform.release()
    report: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "host": {
            "hostname": platform.node(),
            "execution_host_label": os.environ.get("RAM_EXECUTION_HOST"),
            "os": _os_release(),
            "kernel": release,
            "wsl": "microsoft" in release.lower(),
            "in_container": Path("/.dockerenv").exists(),
            "container_image": os.environ.get("RAM_CONTAINER_IMAGE"),
            "nvidia_pytorch_container": os.environ.get("NVIDIA_PYTORCH_VERSION"),
        },
        "cpu": {
            "model": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "thread_env": {
                key: os.environ.get(key)
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        },
        "memory_bytes": _memory_bytes(),
        "gpus": gpus,
        "nvidia_smi": _nvidia_smi(),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "cuda_arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
            "numpy": np.__version__,
            "torchvision": _package_version("torchvision"),
            "physicsnemo": _package_version("nvidia-physicsnemo"),
            "cvxpy": _package_version("cvxpy"),
            "blas": _blas_info(),
        },
        "determinism_env": determinism_env,
        "environment_record": environment_record(torch_device),
    }

    checks: list[dict[str, str]] = []

    def check(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})

    if torch_device.type == "cuda":
        check("cuda", "pass", f"{len(gpus)} GPU(s) visibles")
        for gpu in gpus:
            if gpu["native_kernels"]:
                check(f"arch {gpu['sm']}", "pass", f"{gpu['name']}: kernels nativos")
            elif gpu["ptx_jit_possible"]:
                check(f"arch {gpu['sm']}", "warn", f"{gpu['name']}: solo PTX/JIT")
            else:
                check(
                    f"arch {gpu['sm']}",
                    "fail",
                    f"{gpu['name']}: este PyTorch no trae kernels para {gpu['sm']}",
                )
    else:
        hint = (
            "torch sin CUDA: comprueba nvidia-smi (driver con CUDA 13.x) y que el entorno use "
            "la rueda CUDA de PyPI (uv sync en Linux)"
        )
        check(
            "cuda",
            "fail" if require_cuda else "warn",
            f"sin CUDA; dispositivo {torch_device}" + (f" ({hint})" if require_cuda else ""),
        )
    tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    check("tf32", "fail" if tf32 else "pass", f"allow_tf32={tf32} (el protocolo exige False)")
    check(
        "cublas_workspace",
        "pass" if determinism_env["set_before_cuda_init"] else "warn",
        f"CUBLAS_WORKSPACE_CONFIG={determinism_env['cublas_workspace_config']}",
    )
    check(
        "physicsnemo",
        "pass" if report["software"]["physicsnemo"] else "warn",
        f"nvidia-physicsnemo={report['software']['physicsnemo']}",
    )
    check(
        "cvxpy (oráculo E0)",
        "pass" if report["software"]["cvxpy"] else "warn",
        "necesario para el oráculo matricial de E0",
    )
    if run_smoke:
        smoke = determinism_smoke(torch_device)
        report["determinism_smoke"] = smoke
        check(
            "determinismo",
            "pass" if smoke["bitwise_identical"] else "fail",
            f"máx. diferencia {smoke['max_abs_difference']:.3e} en {smoke['steps']} pasos",
        )
    report["checks"] = checks
    report["status"] = (
        "fail"
        if any(item["status"] == "fail" for item in checks)
        else "warn"
        if any(item["status"] == "warn" for item in checks)
        else "pass"
    )
    return report
