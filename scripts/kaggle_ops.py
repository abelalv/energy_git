"""Operar el benchmark en Kaggle (GPU T4 x2) desde tu PC con la CLI oficial ``kaggle``.

Requisitos: ``pip install -U kaggle`` y un token de API (Kaggle -> Settings -> API ->
"Generate New Token"; guárdalo en ``~/.kaggle/access_token`` o en la variable
``KAGGLE_API_TOKEN``; el ``kaggle.json`` antiguo también sirve).

Flujo::

    python scripts/kaggle_ops.py check  --user TU_USUARIO
    python scripts/kaggle_ops.py upload-code --user TU_USUARIO
    python scripts/kaggle_ops.py push e0      && python scripts/kaggle_ops.py status e0 --wait
    python scripts/kaggle_ops.py push pilot   && python scripts/kaggle_ops.py status pilot --wait
    python scripts/kaggle_ops.py download pilot
    python scripts/kaggle_ops.py push main    # sesión 1; repetir push main para 2, 3, ...
    python scripts/kaggle_ops.py status main --wait
    python scripts/kaggle_ops.py download main --light   # o sin --light para todo

Cada sesión del benchmark es un notebook distinto (``energia-2-main-s01``, ``-s02``...)
que adjunta como entrada la salida de la sesión anterior. El registro local de
sesiones vive en ``dist/kaggle/sessions.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist" / "kaggle"
REGISTRY = DIST / "sessions.json"
CODE_DATASET = "energia-2-code"
ACCELERATOR = "NvidiaTeslaT4"  # GPU T4 x2 en Kaggle

NOTEBOOKS = {
    "e0": ("01_e0_e1/01_e0_e1.ipynb", "energia-2-e0-e1", False),
    "pilot": ("02_pilot/02_pilot.ipynb", "energia-2-pilot", True),
    "main": ("03_main_session/03_main_session.ipynb", "energia-2-main-s{session:02d}", True),
}
CODE_EXCLUDE = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    ".container-home",
    "dist",
    "runs",
    "data",
    "E0",
    "E1",
    "E6",
    "analysis",
    "exports",
    "logs",
    "results",
}
#: Descarga ligera: el tar sin checkpoints y todos los json/csv/log (pequeños). Excluye
#: ram_state.tar. Funciona tanto si Kaggle compara la ruta completa como el nombre.
LIGHT_PATTERN = r"(results_light\.tar|\.json$|\.csv$|\.log$)"


# --- utilidades ------------------------------------------------------------------


def _run(
    args: list[str], *, check: bool = True, capture: bool = False
) -> subprocess.CompletedProcess:
    print("$", " ".join(args), flush=True)
    return subprocess.run(args, check=check, text=True, capture_output=capture)


def _kaggle() -> str:
    executable = shutil.which("kaggle")
    if executable is None:
        raise SystemExit("No encuentro la CLI 'kaggle'. Instálala con: pip install -U kaggle")
    return executable


def _registry() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {"user": None, "main_sessions": []}


def _save_registry(registry: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")


def _user(args: argparse.Namespace) -> str:
    registry = _registry()
    user = getattr(args, "user", None) or registry.get("user")
    if not user:
        raise SystemExit("Indica tu usuario de Kaggle con --user (se recuerda después).")
    if registry.get("user") != user:
        registry["user"] = user
        _save_registry(registry)
    return user


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint_status() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from ram_experiments.config import code_fingerprint
    from ram_experiments.manifest import read_manifest

    current = code_fingerprint(ROOT)
    status = {"current": current}
    for name in ("pilot_manifest", "main_manifest"):
        recorded = {
            run.code_fingerprint for run in read_manifest(ROOT / "configs" / f"{name}.jsonl")
        }
        status[name] = recorded == {current}
    return status


def _slug(which: str, session: int | None) -> str:
    template = NOTEBOOKS[which][1]
    return template.format(session=session or 0)


def _next_session(registry: dict) -> int:
    sessions = [item["session"] for item in registry.get("main_sessions", [])]
    return max(sessions, default=0) + 1


def _last_session(registry: dict) -> int:
    sessions = [item["session"] for item in registry.get("main_sessions", [])]
    if not sessions:
        raise SystemExit("Aún no has lanzado ninguna sesión main (push main).")
    return max(sessions)


# --- subcomandos -------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> int:
    user = _user(args)
    kaggle = _kaggle()
    _run([kaggle, "--version"], check=False)
    listing = _run(
        [kaggle, "kernels", "list", "--mine", "--page-size", "1"], check=False, capture=True
    )
    if listing.returncode != 0:
        print(listing.stderr)
        raise SystemExit(
            "La CLI no autentica: revisa el token (~/.kaggle/access_token o kaggle.json)."
        )
    print("credenciales OK para", user)
    status = _fingerprint_status()
    print("huella del código:", status["current"][:16])
    for name in ("pilot_manifest", "main_manifest"):
        print(f"  {name}: {'coincide' if status[name] else 'NO coincide (regenera manifiestos)'}")
    return 0 if all(status[name] for name in ("pilot_manifest", "main_manifest")) else 1


def _build_code_zip(target: Path) -> str:
    """Zip del código (sin datos ni resultados). Prefiere ``git archive`` si está limpio."""
    target.parent.mkdir(parents=True, exist_ok=True)
    git = shutil.which("git")
    if git and (ROOT / ".git").exists():
        dirty = subprocess.run(
            [git, "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
        )
        if dirty.returncode == 0 and not dirty.stdout.strip():
            subprocess.run(
                [git, "archive", "--format=zip", "--prefix=energia-2/", "-o", str(target), "HEAD"],
                cwd=ROOT,
                check=True,
            )
            return "git archive HEAD"
        print("AVISO: hay cambios sin commit; se empaqueta el árbol de trabajo tal cual.")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if set(relative.parts) & CODE_EXCLUDE or not path.is_file():
                continue
            if path.suffix in {".pt", ".npz", ".tar"}:
                continue
            bundle.write(path, Path("energia-2") / relative)
    return "working tree"


def cmd_build_code(args: argparse.Namespace) -> int:
    """Solo construye energia-2-code.zip (para subirlo por la web de Kaggle)."""
    status = _fingerprint_status()
    if not (status["pilot_manifest"] and status["main_manifest"]):
        raise SystemExit("Los manifiestos no corresponden al código: regenéralos antes.")
    target = DIST / "code-dataset" / f"{CODE_DATASET}.zip"
    method = _build_code_zip(target)
    print(f"{target} ({method}, {target.stat().st_size / 1e6:.1f} MB)")
    print(
        "Súbelo en kaggle.com -> Datasets -> New Dataset, con el nombre energia-2-code (privado)."
    )
    return 0


def cmd_upload_code(args: argparse.Namespace) -> int:
    user = _user(args)
    kaggle = _kaggle()
    status = _fingerprint_status()
    if not (status["pilot_manifest"] and status["main_manifest"]):
        raise SystemExit(
            "Los manifiestos no corresponden al código actual. Regenera con:\n"
            "  python -m ram_experiments.cli manifest --stage pilot "
            "--out configs/pilot_manifest.jsonl\n"
            "  python -m ram_experiments.cli manifest --stage main "
            "--out configs/main_manifest.jsonl"
        )
    registry = _registry()
    if registry.get("main_sessions") and not args.force:
        raise SystemExit(
            "Ya lanzaste sesiones del benchmark con la versión actual del código. Subir otra "
            "versión cambiaría la huella y las sesiones siguientes no podrían reanudar. "
            "Usa --force solo si vas a empezar el benchmark de cero."
        )
    folder = DIST / "code-dataset"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    method = _build_code_zip(folder / f"{CODE_DATASET}.zip")
    metadata = {
        "title": CODE_DATASET,
        "id": f"{user}/{CODE_DATASET}",
        "licenses": [{"name": "MIT"}],
    }
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"zip del código ({method}): {(folder / f'{CODE_DATASET}.zip').stat().st_size / 1e6:.1f} MB"
    )
    exists = _run(
        [kaggle, "datasets", "status", f"{user}/{CODE_DATASET}"], check=False, capture=True
    )
    if exists.returncode == 0 and "ready" in (exists.stdout + exists.stderr).lower():
        message = args.message or f"código {status['current'][:16]}"
        _run([kaggle, "datasets", "version", "-p", str(folder), "-m", message])
    else:
        _run([kaggle, "datasets", "create", "-p", str(folder)])
    registry["code_fingerprint"] = status["current"]
    registry["code_uploaded"] = datetime.now(UTC).isoformat()
    _save_registry(registry)
    print("Dataset privado listo:", f"https://www.kaggle.com/datasets/{user}/{CODE_DATASET}")
    print("Kaggle tarda 1-3 minutos en procesarlo antes de poder usarlo en un notebook.")
    return 0


def _patch_config(notebook: dict, values: dict[str, str]) -> None:
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if "RAM_CONFIG = {" not in source:
            continue
        for key, value in values.items():
            source = re.sub(rf'("{key}": )"[^"]*"', rf'\g<1>"{value}"', source)
        cell["source"] = [line + "\n" for line in source.rstrip("\n").splitlines()]
        return


def build_kernel_dir(
    which: str,
    user: str,
    *,
    session: int | None = None,
    config: dict[str, str] | None = None,
    out_root: Path = DIST / "kernels",
) -> Path:
    """Carpeta lista para ``kaggle kernels push``: notebook + kernel-metadata.json."""
    relative, _template, gpu = NOTEBOOKS[which]
    slug = _slug(which, session)
    folder = out_root / slug
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    notebook = json.loads((ROOT / "kaggle" / relative).read_text(encoding="utf-8"))
    if config:
        _patch_config(notebook, config)
    (folder / "notebook.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    kernel_sources = []
    if which == "main" and session and session > 1:
        kernel_sources = [f"{user}/{_slug('main', session - 1)}"]
    metadata = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [f"{user}/{CODE_DATASET}"],
        "competition_sources": [],
        "kernel_sources": kernel_sources,
        "model_sources": [],
    }
    if gpu:
        metadata["machine_shape"] = ACCELERATOR
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


def cmd_push(args: argparse.Namespace) -> int:
    user = _user(args)
    kaggle = None if args.dry_run else _kaggle()
    registry = _registry()
    session = None
    if args.which == "main":
        session = args.session or _next_session(registry)
        if session > 1 and not args.force and kaggle is not None:
            previous = _slug("main", session - 1)
            state = _status_text(kaggle, f"{user}/{previous}")
            if "complete" not in state:
                raise SystemExit(
                    f"La sesión anterior ({previous}) no ha terminado: estado '{state}'. "
                    "Espera (status main --wait) o usa --force."
                )
    config = {}
    if args.session_hours:
        config["RAM_SESSION_LIMIT_HOURS"] = str(args.session_hours)
    if args.workers:
        config["RAM_WORKERS"] = str(args.workers)
    folder = build_kernel_dir(args.which, user, session=session, config=config)
    print("carpeta del kernel:", folder)
    if args.dry_run:
        print((folder / "kernel-metadata.json").read_text())
        return 0
    command = [kaggle, "kernels", "push", "-p", str(folder)]
    if NOTEBOOKS[args.which][2]:
        pushed = _run([*command, "--accelerator", ACCELERATOR], check=False, capture=True)
        if pushed.returncode != 0 and "accelerator" in (pushed.stderr + pushed.stdout).lower():
            print("Tu CLI no acepta --accelerator; se usa machine_shape del metadata.")
            pushed = _run(command, check=False, capture=True)
    else:
        pushed = _run(command, check=False, capture=True)
    print(pushed.stdout, pushed.stderr)
    if pushed.returncode != 0:
        return pushed.returncode
    if args.which == "main":
        registry.setdefault("main_sessions", [])
        registry["main_sessions"] = [
            item for item in registry["main_sessions"] if item["session"] != session
        ] + [
            {
                "session": session,
                "slug": _slug("main", session),
                "pushed": datetime.now(UTC).isoformat(),
            }
        ]
        _save_registry(registry)
    print(f"Lanzado: https://www.kaggle.com/code/{user}/{_slug(args.which, session)}")
    return 0


def _status_text(kaggle: str, kernel: str) -> str:
    completed = subprocess.run(
        [kaggle, "kernels", "status", kernel], capture_output=True, text=True
    )
    text = (completed.stdout + completed.stderr).strip().lower()
    for state in ("complete", "running", "queued", "error", "cancel"):
        if state in text:
            return state
    return text or "unknown"


def cmd_status(args: argparse.Namespace) -> int:
    user = _user(args)
    kaggle = _kaggle()
    session = None
    if args.which == "main":
        session = args.session or _last_session(_registry())
    kernel = f"{user}/{_slug(args.which, session)}"
    while True:
        state = _status_text(kaggle, kernel)
        print(f"{datetime.now():%H:%M:%S} {kernel}: {state}", flush=True)
        if not args.wait or state not in {"running", "queued"}:
            break
        time.sleep(args.every * 60)
    return 0 if state in {"complete", "running", "queued"} else 1


def _safe_extract(bundle: tarfile.TarFile, target: Path) -> None:
    """Extrae sin permitir rutas fuera de ``target`` (también en Python < 3.11.4)."""
    try:
        bundle.extractall(target, filter="data")
        return
    except TypeError:  # pragma: no cover - Python sin filtros de extracción
        pass
    root = target.resolve()
    for member in bundle.getmembers():
        destination = (target / member.name).resolve()
        if root not in destination.parents and destination != root:
            raise SystemExit(f"ruta insegura en el tar: {member.name}")
    bundle.extractall(target)  # rutas validadas arriba


def verify_and_extract(folder: Path, *, light: bool) -> dict:
    """Verifica el SHA-256 de los tar descargados y los extrae en ``folder/runs``."""
    metas = sorted(folder.rglob("ram_state_meta.json"))
    if not metas:
        raise SystemExit(f"No hay ram_state_meta.json en {folder}")
    meta_path = metas[0]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    key, sha_key = ("light_tar", "light_sha256") if light else ("state_tar", "state_sha256")
    archive = meta_path.parent / meta[key]
    if not archive.exists():
        raise SystemExit(f"Falta {archive}")
    digest = _sha256(archive)
    if digest != meta[sha_key]:
        raise SystemExit(f"SHA-256 no coincide para {archive}: descarga corrupta, repítela")
    target = folder / "runs"
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        _safe_extract(bundle, target)
    return {"archive": str(archive), "sha256_ok": True, "runs": str(target), "meta": meta}


def cmd_download(args: argparse.Namespace) -> int:
    user = _user(args)
    kaggle = _kaggle()
    session = None
    if args.which == "main":
        session = args.session or _last_session(_registry())
    slug = _slug(args.which, session)
    out = Path(args.out or ROOT / "results" / slug)
    out.mkdir(parents=True, exist_ok=True)
    command = [kaggle, "kernels", "output", f"{user}/{slug}", "-p", str(out), "-o"]
    if args.light:
        result = _run([*command, "--file-pattern", LIGHT_PATTERN], check=False, capture=True)
        if result.returncode != 0 and "file-pattern" in (result.stderr + result.stdout):
            print("Tu CLI no acepta --file-pattern; se descarga todo.")
            result = _run(command, check=False)
    else:
        result = _run(command, check=False)
    if result.returncode != 0:
        print(getattr(result, "stderr", ""))
        return result.returncode
    if args.which == "e0":
        report = next(out.rglob("E0_E1_report.json"), None)
        if report:
            print("E0/E1:", json.loads(report.read_text())["status"])
        return 0
    info = verify_and_extract(out, light=args.light)
    print(f"verificado y extraído en {info['runs']}")
    progress = info["meta"].get("progress")
    if progress:
        print("progreso:", json.dumps(progress["by_status"]))
    budget = next(out.rglob("budget.json"), None)
    if budget:
        report = json.loads(budget.read_text())
        print("presupuesto (h con margen):", report["wall_hours_with_margin_and_reserve"])
        print("sesiones necesarias:", report.get("sessions_needed"))
    print("Análisis local:")
    print(
        f"  uv run python -m ram_experiments.cli analyze --manifest configs/main_manifest.jsonl "
        f"--run-root {info['runs']} --out analysis/main"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="CLI, credenciales y huella del código")
    check.add_argument("--user")
    check.set_defaults(func=cmd_check)

    build = sub.add_parser("build-code", help="Solo crear energia-2-code.zip (subida por la web)")
    build.set_defaults(func=cmd_build_code)

    upload = sub.add_parser("upload-code", help="Crear/actualizar el dataset privado del código")
    upload.add_argument("--user")
    upload.add_argument("--message", default=None)
    upload.add_argument("--force", action="store_true")
    upload.set_defaults(func=cmd_upload_code)

    push = sub.add_parser("push", help="Subir y ejecutar un notebook (Save & Run All)")
    push.add_argument("which", choices=sorted(NOTEBOOKS))
    push.add_argument("--user")
    push.add_argument(
        "--session", type=int, default=None, help="Solo main (por defecto la siguiente)"
    )
    push.add_argument("--session-hours", type=float, default=None, help="Límite de sesión (9 o 12)")
    push.add_argument("--workers", type=int, default=None)
    push.add_argument("--force", action="store_true")
    push.add_argument("--dry-run", action="store_true")
    push.set_defaults(func=cmd_push)

    status = sub.add_parser("status", help="Estado del último run del notebook")
    status.add_argument("which", choices=sorted(NOTEBOOKS))
    status.add_argument("--user")
    status.add_argument("--session", type=int, default=None)
    status.add_argument("--wait", action="store_true")
    status.add_argument("--every", type=float, default=10.0, help="Minutos entre consultas")
    status.set_defaults(func=cmd_status)

    download = sub.add_parser("download", help="Descargar, verificar y extraer resultados")
    download.add_argument("which", choices=sorted(NOTEBOOKS))
    download.add_argument("--user")
    download.add_argument("--session", type=int, default=None)
    download.add_argument("--light", action="store_true", help="Sin checkpoints (*.pt)")
    download.add_argument("--out", default=None)
    download.set_defaults(func=cmd_download)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
