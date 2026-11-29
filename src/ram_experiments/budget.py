"""Presupuesto de cómputo medido a partir del piloto (protocolo, "Work inventory and cost").

El protocolo pide estimar el costo por celda dataset/arquitectura/método con los
tiempos del piloto, sumar épocas restantes por el tiempo medido de una fase comparable,
añadir un margen operativo del 20 % y reservar un 10 % para reintentos, y presentar
un rango con el mínimo y el máximo medidos. Este módulo hace exactamente eso:

* Lee ``epochs.jsonl`` de cada run del piloto y toma la duración de cada época como la
  diferencia de ``elapsed_seconds`` entre épocas consecutivas (la época 1 se descarta
  porque incluye la preparación del run).
* Separa las épocas sin presupuesto (calentamiento, o todas en STD/WD/NUC/SN) de las
  épocas activas (ADMM/PSGD-M con ``tau``), que cuestan distinto.
* Escala por el número de minibatches: ``ceil(50000/64) / ceil(10000/64)``.
* Divide el tiempo serial por la concurrencia con la que se midió el piloto
  (``RAM_CONCURRENT_WORKERS``), porque cada tiempo ya incluye esa contención.

Es una estimación, no una duración garantizada: el piloto no llega a la fase fija
(época 9 en adelante) y se asume que una época activa cuesta lo mismo en transición
que en fase fija.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from ram_experiments.config import MAIN_TRAIN_SIZE, PILOT_TRAIN_SIZE, RunConfig
from ram_experiments.manifest import read_manifest

OPERATIONAL_MARGIN = 0.20
INFRASTRUCTURE_RESERVE = 0.10
STATISTICS = ("min", "mean", "max")


def _reduce(values: list[float], statistic: str) -> float:
    if statistic == "min":
        return min(values)
    if statistic == "max":
        return max(values)
    return mean(values)


def _epoch_durations(run_dir: Path) -> list[tuple[int, bool, float]]:
    """``(época, activa, segundos)`` desde la época 2; vacío si el run no existe."""
    path = run_dir / "epochs.jsonl"
    if not path.exists():
        return []
    records = sorted(
        (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ),
        key=lambda record: int(record["epoch"]),
    )
    durations = []
    for previous, current in itertools.pairwise(records):
        seconds = float(current["elapsed_seconds"]) - float(previous["elapsed_seconds"])
        durations.append((int(current["epoch"]), current.get("tau") is not None, seconds))
    return durations


def _concurrency(run_dir: Path) -> int:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return 1
    environment = json.loads(config_path.read_text(encoding="utf-8")).get("environment", {})
    value = environment.get("concurrent_workers")
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def pilot_cell_costs(pilot_runs: list[RunConfig], run_root: Path) -> dict[tuple, dict]:
    """Duraciones por celda ``(dataset, arquitectura, método)`` medidas en el piloto."""
    cells: dict[tuple, dict] = {}
    for run in pilot_runs:
        run_dir = run_root / run.stage / run.run_id()
        durations = _epoch_durations(run_dir)
        plain = [seconds for _epoch, active, seconds in durations if not active]
        active = [seconds for _epoch, active, seconds in durations if active]
        cells[(run.dataset, run.architecture, run.method)] = {
            "run_id": run.run_id(),
            "plain_epoch_seconds": plain,
            "active_epoch_seconds": active,
            "concurrent_workers": _concurrency(run_dir),
            "batch_size": run.train.batch_size,
            "measured": bool(durations),
        }
    return cells


def _epoch_plan(run: RunConfig) -> tuple[int, int]:
    """Épocas ``(sin presupuesto, activas)`` que el run principal aún debe entrenar."""
    if run.parent_run_id is not None:
        # Continuación 25 -> 100: reutiliza las 25 épocas del padre, todas activas.
        return 0, run.train.epochs - 25
    if run.uses_budget:
        warmup = min(run.train.warmup_epochs, run.train.epochs)
        return warmup, run.train.epochs - warmup
    return run.train.epochs, 0


def estimate_budget(
    pilot_manifest: str | Path,
    main_manifest: str | Path,
    run_root: str | Path = "runs",
    session_hours: float | None = None,
) -> dict[str, Any]:
    """Estimación de horas para el manifiesto principal a partir del piloto."""
    run_root = Path(run_root)
    pilot_runs = read_manifest(pilot_manifest)
    main_runs = read_manifest(main_manifest)
    cells = pilot_cell_costs(pilot_runs, run_root)
    missing = sorted({key for key, cell in cells.items() if not cell["measured"]})
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} pilot cells have no epochs.jsonl under {run_root}/pilot; "
            f"run the pilot first (missing e.g. {missing[0]})"
        )

    batch = pilot_runs[0].train.batch_size
    scale = math.ceil(MAIN_TRAIN_SIZE / batch) / math.ceil(PILOT_TRAIN_SIZE / batch)
    workers = max(cell["concurrent_workers"] for cell in cells.values())

    serial = dict.fromkeys(STATISTICS, 0.0)
    by_method: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(STATISTICS, 0.0))
    by_cell: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(STATISTICS, 0.0))
    unmatched = []
    for run in main_runs:
        cell = cells.get((run.dataset, run.architecture, run.method))
        if cell is None:
            unmatched.append(run.run_id())
            continue
        plain_epochs, active_epochs = _epoch_plan(run)
        plain = cell["plain_epoch_seconds"]
        active = cell["active_epoch_seconds"] or plain
        for statistic in STATISTICS:
            seconds = scale * (
                plain_epochs * _reduce(plain, statistic)
                + active_epochs * _reduce(active, statistic)
            )
            serial[statistic] += seconds
            by_method[run.method][statistic] += seconds
            by_cell[f"{run.dataset}/{run.architecture}/{run.method}"][statistic] += seconds

    def hours(seconds: float) -> float:
        return seconds / 3600.0

    wall = {statistic: hours(serial[statistic]) / workers for statistic in STATISTICS}
    with_margin = {
        statistic: wall[statistic] * (1.0 + OPERATIONAL_MARGIN) * (1.0 + INFRASTRUCTURE_RESERVE)
        for statistic in STATISTICS
    }
    pilot_hours = 0.0
    for run in pilot_runs:
        status_path = run_root / run.stage / run.run_id() / "status.json"
        if status_path.exists():
            pilot_hours += hours(
                float(json.loads(status_path.read_text(encoding="utf-8"))["elapsed_seconds"])
            )
    sessions = None
    if session_hours:
        sessions = {
            statistic: max(1, math.ceil(with_margin[statistic] / session_hours))
            for statistic in STATISTICS
        }
    return {
        "session_hours": session_hours,
        "sessions_needed": sessions,
        "pilot_manifest": str(pilot_manifest),
        "main_manifest": str(main_manifest),
        "n_main_runs": len(main_runs),
        "unmatched_runs": unmatched,
        "minibatch_scale_main_over_pilot": scale,
        "pilot_concurrent_workers": workers,
        "numerical_profiles": sorted({run.numerical_profile for run in main_runs}),
        "serial_worker_hours": {k: hours(v) for k, v in serial.items()},
        "wall_hours": wall,
        "wall_hours_with_margin_and_reserve": with_margin,
        "pilot_hours_spent_serial": pilot_hours,
        "by_method_serial_hours": {
            method: {k: hours(v) for k, v in values.items()}
            for method, values in sorted(by_method.items())
        },
        "by_cell_serial_hours": {
            cell: {k: hours(v) for k, v in values.items()}
            for cell, values in sorted(by_cell.items())
        },
        "assumptions": [
            "epoch 1 of each pilot run is excluded (setup); durations are differences of "
            "elapsed_seconds between consecutive epochs",
            "main epochs scale with the number of minibatches (ceil(50000/64)/ceil(10000/64))",
            "an active epoch costs the same in transition and fixed phases (the pilot stops "
            "at epoch 5)",
            "wall time = serial time / concurrency used during the pilot; run the main "
            "benchmark with the same --workers",
            "margin: +20% operational, then +10% infrastructure reserve (protocol)",
            "WD/NUC grid coefficients share the cost measured at lambda=1e-3",
        ],
    }


def format_budget(report: dict[str, Any]) -> str:
    """Tabla legible del presupuesto."""
    lines = [
        f"Perfil: {', '.join(report['numerical_profiles'])}",
        f"Workers concurrentes en el piloto: {report['pilot_concurrent_workers']}",
        f"Escala de minibatches principal/piloto: {report['minibatch_scale_main_over_pilot']:.3f}",
        "",
        f"{'método':<8} {'mín h':>8} {'media h':>8} {'máx h':>8}   (horas-worker, serial)",
    ]
    for method, values in report["by_method_serial_hours"].items():
        lines.append(f"{method:<8} {values['min']:8.2f} {values['mean']:8.2f} {values['max']:8.2f}")
    serial = report["serial_worker_hours"]
    wall = report["wall_hours"]
    margin = report["wall_hours_with_margin_and_reserve"]
    lines += [
        f"{'total':<8} {serial['min']:8.2f} {serial['mean']:8.2f} {serial['max']:8.2f}",
        "",
        f"Reloj (÷ workers):            {wall['min']:.1f} a {wall['max']:.1f} h "
        f"(media {wall['mean']:.1f} h)",
        f"Con margen 20 % + reserva 10 %: {margin['min']:.1f} a {margin['max']:.1f} h "
        f"(media {margin['mean']:.1f} h)",
        f"Horas ya gastadas en el piloto (serial): {report['pilot_hours_spent_serial']:.2f} h",
    ]
    if report.get("sessions_needed"):
        sessions = report["sessions_needed"]
        lines.append(
            f"Sesiones de {report['session_hours']:.1f} h útiles: "
            f"{sessions['min']} a {sessions['max']} (media {sessions['mean']})"
        )
    return "\n".join(lines)
