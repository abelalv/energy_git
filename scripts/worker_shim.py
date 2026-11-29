"""Arranque de un worker del benchmark con la corrección de reanudación en CUDA.

Enmienda 2026-11-01 (docs/ENMIENDA_2026-11-01_reanudacion_cuda.md). Al reanudar,
``train.py`` carga el checkpoint con ``map_location=<dispositivo>``; en CUDA eso mueve
también los estados RNG guardados (``torch.ByteTensor`` de CPU) a la GPU, y
``torch.set_rng_state`` / ``torch.cuda.set_rng_state_all`` los rechazan con
``TypeError: RNG state must be a torch.ByteTensor``. En CPU no ocurre.

Este arranque copia esos estados a CPU antes de restaurarlos: los bytes son los mismos,
así que no hay efecto numérico. Vive fuera de ``src/`` para no cambiar la huella de
código a mitad del benchmark. Uso (lo hace ``scripts/run_parallel.py``)::

    python scripts/worker_shim.py run --manifest ... (los mismos argumentos de la CLI)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

SHIM_NAME = "rng-state-to-cpu"


def install() -> None:
    """Sustituye las dos funciones de restauración RNG por versiones que pasan por CPU."""
    if getattr(torch.set_rng_state, "_ram_shim", False):
        return
    restore_cpu = torch.set_rng_state
    restore_cuda_all = torch.cuda.set_rng_state_all

    def set_rng_state(new_state: torch.Tensor) -> None:
        restore_cpu(new_state.cpu())

    def set_rng_state_all(new_states: Sequence[torch.Tensor]) -> None:
        restore_cuda_all([state.cpu() for state in new_states])

    set_rng_state._ram_shim = True  # type: ignore[attr-defined]
    set_rng_state_all._ram_shim = True  # type: ignore[attr-defined]
    torch.set_rng_state = set_rng_state
    torch.cuda.set_rng_state_all = set_rng_state_all


def main() -> int:
    install()
    from ram_experiments.cli import main as cli_main

    return int(cli_main())


if __name__ == "__main__":
    raise SystemExit(main())
