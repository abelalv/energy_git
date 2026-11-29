"""Tabla 1 del artículo: arquitecturas y número de parámetros.

La tabla es estática (no depende de los runs), pero se genera desde
``ram_experiments.config.ARCHITECTURES`` para que las anchuras y los conteos no se
transcriban a mano.

Uso::

    uv run python scripts/tabla_arquitecturas.py
"""

from __future__ import annotations

import argparse
import csv
from itertools import pairwise
from pathlib import Path

from ram_experiments.config import ARCHITECTURES


def parameter_count(widths: tuple[int, ...]) -> int:
    """Parámetros de un MLP ReLU con sesgos entrenables."""
    weights = sum(a * b for a, b in pairwise(widths))
    biases = sum(widths[1:])
    return weights + biases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tex", default="results/tables/tab_arquitecturas.tex")
    parser.add_argument("--csv", default="results/tables/tab_arquitecturas.csv")
    args = parser.parse_args()

    rows = [(name, widths, parameter_count(widths)) for name, widths in ARCHITECTURES.items()]

    lines = [
        "% Generado por scripts/tabla_arquitecturas.py desde "
        "ram_experiments.config.ARCHITECTURES. No editar a mano.",
        "\\begin{tabular}{llr}",
        "\\toprule",
        "Name & Layer widths & Parameters \\\\",
        "\\midrule",
    ]
    for name, widths, params in rows:
        lines.append(f"{name} & {'--'.join(str(w) for w in widths)} & {params:,} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]

    tex_path, csv_path = Path(args.tex), Path(args.csv)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "layer_widths", "parameters"])
        for name, widths, params in rows:
            writer.writerow([name, "--".join(str(w) for w in widths), params])

    print(f"Tabla de arquitecturas escrita en {tex_path} y {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
