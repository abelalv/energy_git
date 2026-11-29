"""Reproduce todas las figuras y tablas del artículo desde ``analysis/runs.csv``.

Es el equivalente portable de ``make reproduce`` (útil en Windows o sin ``make``)::

    uv run python scripts/reproduce.py

Salidas en ``results/``: figuras (PDF + PNG), tablas (TeX + CSV), cifras (TeX + JSON)
y los CSV con los datos de cada tabla.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figures", action="store_true", help="omite las figuras")
    args = parser.parse_args()

    _run("tabla_arquitecturas.py")
    _run("resultados_articulo.py", *(["--no-figures"] if args.no_figures else []))
    print("Reproducción completa: resultados en", ROOT / "results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
