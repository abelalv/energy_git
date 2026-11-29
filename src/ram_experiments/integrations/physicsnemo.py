"""Puente opcional con NVIDIA PhysicsNeMo (v2.x, ``pip install nvidia-physicsnemo``).

Qué aporta PhysicsNeMo a este protocolo y qué no
------------------------------------------------
* **Sí**: el contenedor ``nvcr.io/nvidia/physicsnemo/physicsnemo`` como entorno
  CUDA/PyTorch fijado y compatible con Blackwell (RTX 50xx, ``sm_120``); su
  ``PythonLogger`` para seguir los runs por consola/archivo; y el empaquetado de los
  modelos finales como ``physicsnemo.core.Module`` (``.mdlus``) para reutilizarlos en
  otras herramientas de PhysicsNeMo.
* **No**: ``StaticCaptureTraining``/AMP (el protocolo prohíbe AMP y TF32), los
  modelos ``FullyConnected`` (cambian inicialización y arquitectura emparejadas),
  ni ``DistributedManager``/DDP (cambiarían el batch efectivo de 64). El bucle de
  entrenamiento sigue siendo PyTorch puro: la integración nunca toca el algoritmo.

El módulo solo importa PhysicsNeMo al usarse; el resto del paquete no depende de él.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ram_experiments.config import RunConfig

MIN_PHYSICSNEMO = (2, 0)


def physicsnemo_version() -> str | None:
    """Versión instalada de ``nvidia-physicsnemo`` o ``None``."""
    try:
        return importlib.metadata.version("nvidia-physicsnemo")
    except importlib.metadata.PackageNotFoundError:
        return None


def require_physicsnemo() -> str:
    """Comprueba que PhysicsNeMo >= 2.0 está disponible (API ``physicsnemo.core``)."""
    version = physicsnemo_version()
    if version is None:
        raise RuntimeError(
            "PhysicsNeMo no está instalado. Usa el contenedor "
            "nvcr.io/nvidia/physicsnemo/physicsnemo (ver docs/legion.md) o "
            "`pip install nvidia-physicsnemo` en un entorno con su propio torch CUDA."
        )
    parts = tuple(int(piece) for piece in version.split(".")[:2] if piece.isdigit())
    if parts < MIN_PHYSICSNEMO:
        raise RuntimeError(
            f"PhysicsNeMo {version} usa la API anterior a v2.0 (physicsnemo.launch); "
            "se requiere >= 2.0 (physicsnemo.core, physicsnemo.utils.logging)."
        )
    return version


def _module_base() -> tuple[type, type]:
    require_physicsnemo()
    from physicsnemo.core import ModelMetaData, Module

    return Module, ModelMetaData


_RAM_MLP_CLASS: type | None = None


def ram_mlp_class() -> type:
    """Clase ``RamMLP``: misma estructura y claves que :class:`ram_experiments.models.MLP`.

    Se crea al primer uso para no importar PhysicsNeMo (y Warp) al importar el
    paquete. Se publica como atributo del módulo para que
    ``physicsnemo.Module.from_checkpoint`` pueda reimportarla por nombre.
    """
    global _RAM_MLP_CLASS
    if _RAM_MLP_CLASS is not None:
        return _RAM_MLP_CLASS
    module_base, metadata = _module_base()

    class RamMLP(module_base):  # type: ignore[misc, valid-type]
        """MLP ReLU del protocolo empaquetada como ``physicsnemo.core.Module``."""

        def __init__(self, dims: Sequence[int]) -> None:
            super().__init__(meta=metadata())
            self.dims = [int(value) for value in dims]
            self.layers = nn.ModuleList(
                nn.Linear(self.dims[index], self.dims[index + 1])
                for index in range(len(self.dims) - 1)
            )

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            activations = inputs
            for index, layer in enumerate(self.layers):
                activations = layer(activations)
                if index < len(self.layers) - 1:
                    activations = torch.relu(activations)
            return activations

    RamMLP.__module__ = __name__
    RamMLP.__qualname__ = "RamMLP"
    globals()["RamMLP"] = RamMLP
    _RAM_MLP_CLASS = RamMLP
    return RamMLP


def __getattr__(name: str) -> Any:  # PEP 562: resolución perezosa para from_checkpoint
    if name == "RamMLP":
        return ram_mlp_class()
    raise AttributeError(name)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_final_artifact(
    final_pt: str | Path,
    out_dir: str | Path,
    variants: Sequence[str] = ("W", "Z", "PW"),
) -> list[dict[str, Any]]:
    """Convierte las variantes de ``final.pt`` en checkpoints ``.mdlus`` verificados.

    Cada exportación se recarga con ``Module.from_checkpoint`` y se compara bit a bit
    con el estado original; el registro guarda ese resultado y el SHA-256 del archivo.
    No sustituye a ``final.pt`` (que sigue siendo la fuente de verdad del protocolo).
    """
    module_base, _ = _module_base()
    final_pt = Path(final_pt)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(final_pt, map_location="cpu", weights_only=False)
    config = RunConfig.from_dict(payload["config"])
    ram_mlp = ram_mlp_class()
    records = []
    for variant in variants:
        state = payload.get(variant)
        if not isinstance(state, dict):
            continue
        model = ram_mlp(list(config.dims))
        model.load_state_dict(state)
        target = out_dir / f"{config.run_id()}-{variant}.mdlus"
        model.save(str(target))
        reloaded = module_base.from_checkpoint(str(target))
        reloaded_state = reloaded.state_dict()
        identical = set(reloaded_state) == set(state) and all(
            torch.equal(reloaded_state[key].cpu(), state[key].cpu()) for key in state
        )
        records.append(
            {
                "run_id": config.run_id(),
                "variant": variant,
                "path": str(target),
                "sha256": _sha256(target),
                "roundtrip_bitwise_identical": bool(identical),
                "physicsnemo": physicsnemo_version(),
            }
        )
    return records


def export_run_root(
    run_root: str | Path,
    out_dir: str | Path,
    stages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Exporta todos los ``final.pt`` completos bajo ``run_root``."""
    run_root = Path(run_root)
    records: list[dict[str, Any]] = []
    for final_pt in sorted(run_root.glob("*/*/final.pt")):
        stage = final_pt.parent.parent.name
        if stages and stage not in stages:
            continue
        records.extend(export_final_artifact(final_pt, Path(out_dir) / stage))
    manifest = {
        "physicsnemo": physicsnemo_version(),
        "n_exported": len(records),
        "all_roundtrips_identical": all(r["roundtrip_bitwise_identical"] for r in records),
        "records": records,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


class PhysicsNeMoEpochLogger:
    """Observador de épocas con el ``PythonLogger`` de PhysicsNeMo.

    Recibe una copia de cada registro de época (``epoch_callback``) y escribe una
    línea legible por consola y, opcionalmente, en un archivo (útil para seguir los
    workers por SSH con ``tail -f``). No altera artefactos ni métricas.
    """

    FIELDS = (
        ("phase", "{}"),
        ("train_data_loss", "{:.4f}"),
        ("val_loss", "{:.4f}"),
        ("val_accuracy", "{:.4f}"),
        ("omega_W", "{:.4f}"),
        ("tau", "{:.4f}"),
        ("violation_W", "{:.3e}"),
        ("omega_Z", "{:.4f}"),
        ("primal_residual", "{:.3e}"),
        ("rho_next", "{:g}"),
        ("projection_count", "{}"),
        ("elapsed_seconds", "{:.1f}s"),
    )

    def __init__(self, name: str = "ram", log_file: str | Path | None = None) -> None:
        require_physicsnemo()
        from physicsnemo.utils.logging import PythonLogger

        self.logger = PythonLogger(name)
        base = logging.getLogger(name)
        base.setLevel(logging.INFO)
        if not any(isinstance(handler, logging.StreamHandler) for handler in base.handlers):
            stream = logging.StreamHandler()
            stream.setFormatter(logging.Formatter("[%(asctime)s %(name)s] %(message)s", "%H:%M:%S"))
            base.addHandler(stream)
        if log_file is not None:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            self.logger.file_logging(str(log_file))

    def format(self, record: dict[str, Any]) -> str:
        parts = [f"{record.get('run_id', '?')} ep {int(record.get('epoch', 0)):3d}"]
        for key, pattern in self.FIELDS:
            value = record.get(key)
            if value is None:
                continue
            try:
                parts.append(f"{key}={pattern.format(value)}")
            except (TypeError, ValueError):
                parts.append(f"{key}={value}")
        return " ".join(parts)

    def __call__(self, record: dict[str, Any]) -> None:
        self.logger.log(self.format(record))
