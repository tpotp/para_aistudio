from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _kaggle_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "kaggle", *args]


DEFAULT_STATE: dict[str, Any] = {
    "version": 1,
    "config": {
        "modules": {"enabled": ["seam-carving"]},
        "schedule": {"enabled": False, "runs_per_day": 1, "start_time": "10:00", "long_seconds": 60, "short_seconds": 30, "slots": []},
        "seam_carving": {
            "enabled": True,
            "mode": "seam_carving_gpu",
            "axis": "both",
            "polarity": "beats",
            "response": "liquid",
            "strength": 1.65,
            "proxy_width": 320,
            "temporal_alpha": 0.72,
            "face_protect_weight": 4.0,
        },
        "shuffle": {
            "enabled": True,
            "neighborhood": 5,
            "normal_enabled": True,
            "normal_chance_pct": 10.0,
            "normal_min_sec": 1.0,
            "normal_max_sec": 3.0,
        },
        "boomerang": {
            "enabled": True,
            "locura": 45.0,
            "apply_probability": 0.35,
        },
        "output": {
            "long_min_seconds": 180,
            "long_max_seconds": 720,
            "short_min_seconds": 30,
            "short_max_seconds": 45,
            "short_target_seconds": 36,
            "short_hard_max_seconds": 45,
            "processing_mode": "fast",
            "tts_voice": "es-CL-LorenzoNeural",
            "language": "es",
            "privacy_status": "private",
            "long_publish_hour_utc": 19,
            "short_offset_minutes": 120,
            "max_uploads_per_24h": 2,
            "contains_synthetic_media": False,
        },
    },
    "clips": [],          # Clips aprobados / usados / rechazados
    "jobs": [],           # Cola de compilaciones
    "publications": [],   # Historial de largos y shorts publicados
    "licenses": [],       # Solicitudes de licencia a creadores
    "trends": [],         # Últimas tendencias descubiertas
    "search_calendar": [], # Frases programadas por fecha para Kaggle Schedule
    "checkpoints": {},    # Progreso parcial entre sesiones
}


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return json.loads(json.dumps(DEFAULT_STATE))
    data = json.loads(path.read_text(encoding="utf-8"))
    for k, v in DEFAULT_STATE.items():
        if k not in data:
            data[k] = json.loads(json.dumps(v))
    return data


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def push_bundle_to_kaggle_dataset(
    dataset_slug: str,
    state_file: Path,
    engine_dir: Path,
    staging_dir: Path,
    message: str = "Sync factory state & engine",
    worker_dir: Path | None = None,
    test_inputs_dir: Path | None = None,
    clips_cache_files: list[Path] | None = None,
) -> None:
    """
    Empaqueta factory_state.json + engine/ dentro del Dataset Privado de Kaggle.
    Así NO necesitas re-subir el notebook ni perder Secrets/Schedule en Kaggle.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(state_file, staging_dir / "factory_state.json")

    dst_engine = staging_dir / "engine"
    if dst_engine.exists():
        shutil.rmtree(dst_engine)
    shutil.copytree(engine_dir, dst_engine, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if worker_dir:
        dst_worker = staging_dir / "kaggle_worker"
        if dst_worker.exists():
            shutil.rmtree(dst_worker)
        shutil.copytree(worker_dir, dst_worker, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    modules_dir = Path(__file__).resolve().parent.parent / "modules"
    dst_modules = staging_dir / "modules"
    if dst_modules.exists():
        shutil.rmtree(dst_modules)
    if modules_dir.is_dir():
        shutil.copytree(modules_dir, dst_modules, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*.uploading"))

    dst_test_inputs = staging_dir / "module_test_inputs"
    if dst_test_inputs.exists():
        shutil.rmtree(dst_test_inputs)
    if test_inputs_dir and test_inputs_dir.is_dir():
        shutil.copytree(test_inputs_dir, dst_test_inputs)

    dst_clips_cache = staging_dir / "clips_cache"
    if dst_clips_cache.exists():
        shutil.rmtree(dst_clips_cache)
    if clips_cache_files:
        dst_clips_cache.mkdir(parents=True, exist_ok=True)
        for clip_file in clips_cache_files:
            if clip_file.is_file():
                shutil.copy2(clip_file, dst_clips_cache / clip_file.name)

    # Include token.json only when the target Kaggle dataset is confirmed private.
    root_dir = Path(__file__).resolve().parent.parent
    local_token = root_dir / "token.json"
    staged_token = staging_dir / "token.json"
    staged_token.unlink(missing_ok=True)
    if local_token.is_file():
        pub_check = subprocess.run(
            _kaggle_command("datasets", "list", "-s", dataset_slug),
            capture_output=True, text=True,
        )
        if pub_check.returncode == 0 and dataset_slug.lower() not in pub_check.stdout.lower():
            shutil.copy2(local_token, staged_token)

    meta_file = staging_dir / "dataset-metadata.json"
    if not meta_file.exists():
        meta = {
            "title": "Viral Factory State",
            "id": dataset_slug,
            "licenses": [{"name": "CC0-1.0"}],
        }
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Si existe en Kaggle, crea nueva versión; si no existe aún, créalo privado.
    res = subprocess.run(
        _kaggle_command("datasets", "version", "-p", str(staging_dir), "-m", message, "--dir-mode", "zip"),
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        if "404" in res.stderr or "not found" in res.stderr.lower():
            subprocess.run(
                _kaggle_command("datasets", "create", "-p", str(staging_dir), "--dir-mode", "zip"),
                check=True,
            )
        else:
            raise RuntimeError(f"Error subiendo dataset a Kaggle: {res.stderr}\n{res.stdout}")


def pull_state_from_kaggle_dataset(dataset_slug: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        _kaggle_command("datasets", "download", "-d", dataset_slug, "-p", str(dest_dir), "--unzip", "-q"),
        check=True,
    )
    return dest_dir / "factory_state.json"
