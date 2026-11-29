"""Estado entre sesiones (Kaggle u otra plataforma con límite de tiempo por sesión).

Una sesión de Kaggle dura como máximo unas horas y empieza con el disco vacío. Para
encadenar sesiones sin perder trabajo:

1. Al final de cada sesión, :func:`pack_state` empaqueta **todo** el directorio de
   runs (acumulado) en ``ram_state.tar`` y escribe ``ram_state_meta.json`` con el
   número de sesión, el SHA-256 del paquete, la huella del código y el progreso.
   También deja ``results_light.tar`` sin checkpoints (``*.pt``) para descargas
   rápidas.
2. La sesión siguiente adjunta como entrada la salida de la anterior y
   :func:`restore_state` busca el ``ram_state_meta.json`` más reciente, verifica el
   SHA-256, comprueba que el código no cambió y extrae los runs. El runner reanuda los
   runs incompletos desde su último checkpoint y salta los completos.

Los enlaces duros (snapshots por época) se conservan dentro del tar.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ram_experiments.config import code_fingerprint
from ram_experiments.manifest import read_manifest

STATE_TAR = "ram_state.tar"
LIGHT_TAR = "results_light.tar"
META = "ram_state_meta.json"
EXCLUDED_PARTS = {".claims"}


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _included(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return not (set(relative.parts) & EXCLUDED_PARTS) and not path.name.endswith(".tmp")


def _state_files(run_root: Path, *, light: bool) -> list[Path]:
    files = []
    for path in sorted(run_root.rglob("*")):
        if not path.is_file() or not _included(path, run_root):
            continue
        if light and path.suffix == ".pt":
            continue
        files.append(path)
    return files


def _disk_bytes(files: list[Path]) -> int:
    """Bytes en disco contando una sola vez cada inodo (enlaces duros)."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for path in files:
        info = path.stat()
        key = (info.st_dev, info.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += info.st_size
    return total


def _write_tar(run_root: Path, files: list[Path], target: Path) -> None:
    """tar sin compresión con rutas relativas a ``run_root`` (conserva enlaces duros)."""
    temporary = target.with_suffix(target.suffix + ".tmp")
    tar_bin = shutil.which("tar")
    if tar_bin is not None:
        listing = temporary.with_suffix(".list")
        listing.write_text(
            "".join(f"{path.relative_to(run_root).as_posix()}\n" for path in files),
            encoding="utf-8",
        )
        try:
            subprocess.run(
                [tar_bin, "-cf", str(temporary), "-C", str(run_root), "-T", str(listing)],
                check=True,
            )
        finally:
            listing.unlink(missing_ok=True)
    else:  # pragma: no cover - entornos sin GNU tar
        with tarfile.open(temporary, "w") as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(run_root).as_posix())
    os.replace(temporary, target)


def run_status(run_dir: Path) -> str:
    """Estado de un run en disco: completed, incomplete, failure, error o not_started."""
    status_path = run_dir / "status.json"
    status = None
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8")).get("status")
        except (OSError, json.JSONDecodeError):
            status = None
    if status == "completed" and (run_dir / "final.pt").exists():
        return "completed"
    if status in {"numerical_failure", "resource_failure"}:
        return status
    if (run_dir / "checkpoint.pt").exists():
        return "incomplete"
    if (run_dir / "error.txt").exists():
        return "error"
    return "not_started"


def progress_report(manifest: str | Path, run_root: str | Path) -> dict[str, Any]:
    """Conteo de runs por estado, etapa y método, y épocas que faltan."""
    run_root = Path(run_root)
    runs = read_manifest(manifest)
    by_status: Counter[str] = Counter()
    by_method: dict[str, Counter[str]] = {}
    remaining_epochs = 0
    failures = []
    for run in runs:
        run_dir = run_root / run.stage / run.run_id()
        status = run_status(run_dir)
        by_status[status] += 1
        by_method.setdefault(f"{run.stage}/{run.method}", Counter())[status] += 1
        if status in {"numerical_failure", "resource_failure", "error"}:
            failures.append({"run_id": run.run_id(), "status": status})
        if status != "completed" and status not in {"numerical_failure", "resource_failure"}:
            done = 0
            epochs_path = run_dir / "epochs.jsonl"
            if epochs_path.exists():
                lines = [line for line in epochs_path.read_text().splitlines() if line.strip()]
                done = int(json.loads(lines[-1])["epoch"]) if lines else 0
            start = 25 if run.parent_run_id is not None else 0
            remaining_epochs += max(run.train.epochs - max(done, start), 0)
    total = len(runs)
    terminal = (
        by_status["completed"] + by_status["numerical_failure"] + by_status["resource_failure"]
    )
    return {
        "manifest": str(manifest),
        "n_runs": total,
        "by_status": dict(by_status),
        "by_stage_method": {key: dict(value) for key, value in sorted(by_method.items())},
        "remaining_epochs": remaining_epochs,
        "fraction_completed": by_status["completed"] / total if total else 0.0,
        "all_terminal": terminal == total,
        "failures": failures,
    }


def pack_state(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    session: int,
    manifest: str | Path | None = None,
    limit_bytes: float = 19.0e9,
    light: bool = True,
) -> dict[str, Any]:
    """Empaqueta el estado acumulado de los runs para la sesión siguiente."""
    run_root = Path(run_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    files = _state_files(run_root, light=False) if run_root.exists() else []
    size = _disk_bytes(files)
    if size > limit_bytes:
        raise RuntimeError(
            f"state is {size / 1e9:.1f} GB, above the {limit_bytes / 1e9:.1f} GB output "
            "limit; download it with a light archive or split the manifest"
        )
    state_tar = out_dir / STATE_TAR
    _write_tar(run_root, files, state_tar)
    meta: dict[str, Any] = {
        "session": int(session),
        "created_unix": time.time(),
        "state_tar": STATE_TAR,
        "state_sha256": sha256_file(state_tar),
        "state_bytes": state_tar.stat().st_size,
        "n_files": len(files),
        "code_fingerprint": code_fingerprint(),
    }
    if light:
        light_files = _state_files(run_root, light=True) if run_root.exists() else []
        light_tar = out_dir / LIGHT_TAR
        _write_tar(run_root, light_files, light_tar)
        meta.update(
            {
                "light_tar": LIGHT_TAR,
                "light_sha256": sha256_file(light_tar),
                "light_bytes": light_tar.stat().st_size,
            }
        )
    if manifest is not None:
        meta["progress"] = progress_report(manifest, run_root)
    meta["pack_seconds"] = time.monotonic() - started
    (out_dir / META).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def find_latest_state(search_roots: list[str | Path]) -> tuple[Path, dict[str, Any]] | None:
    """El ``ram_state_meta.json`` con el número de sesión más alto bajo las raíces dadas."""
    best: tuple[Path, dict[str, Any]] | None = None
    for root in search_roots:
        root = Path(root)
        if not root.exists():
            continue
        for meta_path in root.rglob(META):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if best is None or int(meta.get("session", 0)) > int(best[1].get("session", 0)):
                best = (meta_path, meta)
    return best


def restore_state(
    search_roots: list[str | Path],
    run_root: str | Path,
    *,
    verify: bool = True,
    allow_code_change: bool = False,
) -> dict[str, Any]:
    """Restaura el estado más reciente; devuelve ``session=0`` si no hay ninguno."""
    run_root = Path(run_root)
    found = find_latest_state(search_roots)
    if found is None:
        return {"restored": False, "session": 0, "reason": "no previous state found"}
    meta_path, meta = found
    current = code_fingerprint()
    if meta.get("code_fingerprint") != current and not allow_code_change:
        raise RuntimeError(
            "the previous session ran different code "
            f"({str(meta.get('code_fingerprint'))[:16]} != {current[:16]}): its run_ids "
            "would not match this manifest. Restore the same code dataset version, or pass "
            "allow_code_change if you regenerated the manifest on purpose."
        )
    tar_path = meta_path.parent / meta["state_tar"]
    if not tar_path.exists():
        raise FileNotFoundError(f"{tar_path} is listed in {meta_path} but missing")
    if verify:
        digest = sha256_file(tar_path)
        if digest != meta["state_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {tar_path}: the archive is corrupt")
    run_root.mkdir(parents=True, exist_ok=True)
    tar_bin = shutil.which("tar")
    if tar_bin is not None:
        subprocess.run([tar_bin, "-xf", str(tar_path), "-C", str(run_root)], check=True)
    else:  # pragma: no cover
        with tarfile.open(tar_path) as archive:
            archive.extractall(run_root, filter="data")
    return {
        "restored": True,
        "session": int(meta["session"]),
        "source": str(meta_path.parent),
        "state_bytes": meta.get("state_bytes"),
        "verified": verify,
        "previous_progress": meta.get("progress"),
    }
