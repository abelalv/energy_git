"""Ejecuta un manifiesto con N workers independientes en una o varias GPUs.

Pensado para una sola GPU de portátil (Legion 5, RTX 5060 8 GB): un MLP de
~250 mil parámetros con batch 64 deja la GPU casi ociosa, y la proyección float64
de PSGD-M/ADMM corre en CPU. Varios procesos con la misma GPU aprovechan mejor la
máquina sin tocar el algoritmo:

* **No** es ``DataParallel``/DDP: cada run conserva batch 64, semillas, orden de
  minibatches y perfil numérico. Cada worker es un ``ram_experiments.cli run``.
* Los workers comparten una cola con reservas atómicas (``--claim-dir``): ningún
  run se entrena dos veces a la vez y los workers rápidos siguen tomando trabajo.
* Primero se calculan las referencias STD (fase 1), después el resto (fase 2).
* Los hilos BLAS/OpenMP se reparten entre workers (la SVD float64 es multihilo).

Advertencia para E6: con varios workers concurrentes los tiempos por run no son
tiempos aislados. Cada run registra ``RAM_CONCURRENT_WORKERS`` en su
``environment``; para los costos de E6 mide un piloto perfilado con ``--workers 1``.

Ejemplos::

    # Legion (1 GPU), dentro del contenedor de PhysicsNeMo
    python scripts/run_parallel.py --manifest configs/pilot_manifest.jsonl \\
        --stage pilot --workers 4 --gpus 0

    # Kaggle T4 x2: 4 workers, 2 por GPU; E2 y E4 en una sola cola
    python scripts/run_parallel.py --manifest configs/main_manifest.jsonl \\
        --stage main --workers 4 --gpus 0,1 --max-seconds 28800

``--stage main`` equivale a ``E2,E4``: las dependencias (referencias STD, padre ADMM
de las continuaciones 25→100) se resuelven solas, entrenándolas antes o esperando al
worker que las tiene reservadas.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _command(args: argparse.Namespace, *, methods: str | None, max_seconds: float) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "worker_shim.py"),  # enmienda 2026-11-01
        "run",
        "--manifest",
        args.manifest,
        "--stage",
        args.stages,
        "--run-root",
        args.run_root,
        "--data-dir",
        args.data_dir,
        "--device",
        "cpu" if args.device == "cpu" else "cuda:0",
        "--max-seconds",
        str(max_seconds),
        "--claim-dir",
        args.claim_dir or str(Path(args.run_root) / ".claims"),
        "--resume",
        "--order",
        args.order,
    ]
    if args.retry_failed:
        command.append("--retry-failed")
    if methods:
        command.extend(["--methods", methods])
    if args.observer != "none":
        command.extend(["--observer", args.observer])
    return command


def _launch(
    command: list[str],
    *,
    gpu: str,
    threads: int,
    workers: int,
    log_path: Path,
    observer_log: Path | None,
    dry_run: bool,
) -> subprocess.Popen | None:
    if observer_log is not None:
        command = [*command, "--observer-log", str(observer_log)]
    print(f"[gpu {gpu}] {' '.join(command)}")
    print(f"[gpu {gpu}] log: {log_path}")
    if dry_run:
        return None
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = gpu
    environment["PYTHONUNBUFFERED"] = "1"
    environment["RAM_CONCURRENT_WORKERS"] = str(workers)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[key] = str(threads)
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT, text=True
    )
    process._ram_log_handle = handle  # type: ignore[attr-defined]
    return process


def _phase(args: argparse.Namespace, label: str, methods: str | None, max_seconds: float) -> int:
    gpus = [item.strip() for item in args.gpus.split(",") if item.strip()] or ["0"]
    threads = args.threads_per_worker or max(1, (os.cpu_count() or 2) // args.workers)
    processes: list[subprocess.Popen] = []
    logs: list[Path] = []
    for worker in range(args.workers):
        gpu = gpus[worker % len(gpus)]
        log_path = Path(args.log_dir) / f"{label}-w{worker}-gpu{gpu}.log"
        observer_log = (
            Path(args.log_dir) / f"{label}-w{worker}-observer.log"
            if args.observer != "none"
            else None
        )
        process = _launch(
            _command(args, methods=methods, max_seconds=max_seconds),
            gpu=gpu,
            threads=threads,
            workers=args.workers,
            log_path=log_path,
            observer_log=observer_log,
            dry_run=args.dry_run,
        )
        if process is not None:
            processes.append(process)
            logs.append(log_path)
        # Escalonar el arranque reduce choques al reservar el primer run.
        if not args.dry_run:
            time.sleep(args.stagger_seconds)
    if args.dry_run:
        return 0
    codes = []
    for process, log_path in zip(processes, logs, strict=True):
        codes.append(process.wait())
        handle = getattr(process, "_ram_log_handle", None)
        if handle is not None:
            handle.close()
        print(f"\n===== {log_path.name} (código {codes[-1]}) =====")
        tail = deque(log_path.read_text(encoding="utf-8", errors="replace").splitlines(), 15)
        print("\n".join(tail))
    return 0 if all(code == 0 for code in codes) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="configs/main_manifest.jsonl")
    parser.add_argument(
        "--stage", default="E2", help="pilot, E2, E4, main (=E2,E4) o lista separada por comas"
    )
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--workers", type=int, default=None, help="Por defecto 2 por GPU")
    parser.add_argument("--gpus", default="0", help="IDs físicos separados por coma")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads-per-worker", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None, help="Sin límite si se omite")
    parser.add_argument("--claim-dir", default=None)
    parser.add_argument("--observer", choices=("none", "physicsnemo"), default="none")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--stagger-seconds", type=float, default=2.0)
    parser.add_argument("--skip-prepare", action="store_true", help="No precalcular STD")
    parser.add_argument("--order", choices=("mixed", "cost", "manifest"), default="mixed")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gpus = [item.strip() for item in args.gpus.split(",") if item.strip()] or ["0"]
    if args.workers is None:
        args.workers = 2 * len(gpus) if args.device == "cuda" else 2
    if args.workers < 1:
        raise SystemExit("--workers debe ser >= 1")
    stages = (
        ["E2", "E4"]
        if args.stage == "main"
        else [item.strip() for item in args.stage.split(",") if item.strip()]
    )
    unknown = set(stages) - {"pilot", "E2", "E4"}
    if unknown:
        raise SystemExit(f"etapas desconocidas: {sorted(unknown)}")
    args.stages = ",".join(stages)
    label = "main" if args.stage == "main" else "-".join(stages)
    if not Path(args.manifest).exists():
        raise SystemExit(f"manifest no encontrado: {args.manifest}")
    budget = args.max_seconds if args.max_seconds is not None else 10.0 * 365 * 24 * 3600
    started = time.monotonic()

    print(f"workers={args.workers} gpus={','.join(gpus)} etapas={args.stages} orden={args.order}")
    if {"pilot", "E2"} & set(stages) and not args.skip_prepare:
        print("Fase 1/2: referencias STD")
        code = _phase(args, f"{label}-std", "STD", budget)
        if code != 0:
            print("La fase STD terminó con errores; revisa los logs antes de seguir.")
            return code
    if stages == ["E4"] and not (Path(args.run_root) / "E2").exists():
        print("ADVERTENCIA: E4 necesita E2 (STD y ADMM 9L padre).", file=sys.stderr)

    remaining = budget - (time.monotonic() - started)
    if remaining <= 0:
        print("Sin presupuesto de sesión tras las referencias STD.")
        return 1
    print("Fase 2/2: benchmark")
    return _phase(args, label, None, remaining)


if __name__ == "__main__":
    raise SystemExit(main())
