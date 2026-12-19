from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import secrets
import sqlite3
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from uuid import uuid4
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, get_type_hints

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from itsdangerous import BadSignature, URLSafeTimedSerializer
from pydantic import BaseModel

from engine.config import BoomerangConfig, OutputProfileConfig, SeamCarvingConfig, ShuffleConfig
from engine.discovery import fetch_google_trends_rss, fetch_reddit_trends, fetch_youtube_most_popular, search_youtube_candidates
from engine.live_telemetry import pull_live_status
from engine.module_manager import MAX_ARCHIVE_BYTES, MODULE_ID, install_module_archive, list_modules
from engine.pipeline import clip_hash, download_approved_clip, run_daily_factory
from engine.video_titles import make_sfw_title
from engine.state_sync import DEFAULT_STATE, pull_state_from_kaggle_dataset, push_bundle_to_kaggle_dataset, save_state
from engine.youtube_client import count_uploads_last_24h, get_channel_history, get_recent_videos_details, load_youtube_service
from .db import DB_PATH, STATE_LOCK, STATE_PATH, export_to_state_file, get_conn, import_from_state_file, init_db, verify_password

SECRET_KEY = os.environ.get("FACTORY_SECRET_KEY", "").strip()
if len(SECRET_KEY) < 32:
    raise RuntimeError("Configura FACTORY_SECRET_KEY con al menos 32 caracteres en .env.")
logger = logging.getLogger(__name__)
serializer = URLSafeTimedSerializer(SECRET_KEY)
COOKIE_NAME = "factory_session"
ROOT_DIR = Path(__file__).resolve().parent.parent
MODULES_DIR = ROOT_DIR / "modules"
RUN_WORK_DIR = ROOT_DIR / "work" / "manual_run"
RUN_LOCK = threading.Lock()
KAGGLE_LOCK = threading.Lock()
LIVE_CACHE_LOCK = threading.Lock()
LIVE_CACHE: dict[str, Any] = {
    "kaggle": {"ts": 0.0, "data": None},
    "youtube": {"ts": 0.0, "data": None},
}
RUN_STATE: dict[str, Any] = {
    "run_id": None,
    "status": "idle",
    "phase": "idle",
    "message": "Sin ejecuciones todavía",
    "percent": 0,
    "outputs": [],
}


@contextmanager
def _kaggle_operation():
    if not KAGGLE_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ya hay una operación de Kaggle en curso.")
    try:
        yield
    finally:
        KAGGLE_LOCK.release()

app = FastAPI(title="Seam Carving Viral Video Factory CRUD")
init_db()


@app.middleware("http")
async def enforce_same_origin_mutations(request: Request, call_next):
    if request.method in {"POST", "PUT", "DELETE", "PATCH"}:
        origin = request.headers.get("origin")
        fetch_site = request.headers.get("sec-fetch-site", "").lower()
        expected = f"{request.url.scheme}://{request.url.netloc}"
        if fetch_site in {"cross-site", "same-site"} or (origin is not None and origin != expected):
            return JSONResponse({"detail": "Origen no autorizado"}, status_code=403)
        if COOKIE_NAME in request.cookies and origin is None and fetch_site != "same-origin":
            return JSONResponse({"detail": "Origen no autorizado"}, status_code=403)
    return await call_next(request)


def _resume_interrupted_kaggle_run() -> None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT run_id, query, mode, scheduled_for, status, phase, message, percent, outputs_json, started_at FROM run_history WHERE status='running' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    if not row:
        return
    run = dict(row)
    kernel_slug = os.environ.get("KAGGLE_KERNEL_SLUG", "").strip()
    if not kernel_slug:
        return
    try:
        status_out = _kaggle_cli("kernels", "status", kernel_slug, timeout_seconds=25).stdout
        k_state = _parse_kaggle_worker_status(status_out)
    except Exception:
        k_state = ""
    if k_state in {"QUEUED", "RUNNING"}:
        state_path = RUN_WORK_DIR / f"state_{run['run_id']}.json"
        if not state_path.exists():
            RUN_WORK_DIR.mkdir(parents=True, exist_ok=True)
            save_state(state_path, export_to_state_file())
        saved_topic = ""
        try:
            st_data = json.loads(state_path.read_text(encoding="utf-8"))
            req_data = st_data.get("run_request") if isinstance(st_data, dict) else {}
            if isinstance(req_data, dict):
                saved_topic = str(req_data.get("telemetry_topic") or "").strip()
        except Exception:
            pass
        with RUN_LOCK:
            if RUN_STATE.get("status") == "running":
                return
            RUN_STATE.clear()
            RUN_STATE.update({
                "run_id": run["run_id"], "query": run.get("query", ""), "mode": run.get("mode", "manual"),
                "scheduled_for": run.get("scheduled_for", ""), "status": "running",
                "phase": "kaggle_running" if k_state == "RUNNING" else "kaggle_queued",
                "message": "Retomando seguimiento de Kaggle (solo monitoreo; Kaggle procesa y sube)",
                "percent": float(run.get("percent") or 9), "outputs": json.loads(run.get("outputs_json") or "[]"),
                "started_at": run.get("started_at") or datetime.now(timezone.utc).isoformat(),
                "telemetry_topic": saved_topic,
                "live_logs": [],
            })
        threading.Thread(target=_reconcile_kaggle_run, args=(run["run_id"], state_path), daemon=True, name="kaggle-reconcile").start()
        return
    with get_conn() as conn:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("UPDATE run_history SET status='error',phase='error',message='Panel reiniciado; la ejecución anterior quedó interrumpida y Kaggle ya no estaba activo.',error='interrupted_on_startup',finished_at=? WHERE run_id=?", (now, run["run_id"]))


def _reconcile_kaggle_run(run_id: str, state_path: Path) -> None:
    kernel_slug = os.environ.get("KAGGLE_KERNEL_SLUG", "").strip()
    if not kernel_slug:
        return
    started = time.monotonic()
    deadline = started + 10 * 60 * 60
    next_logs_probe_at = 0.0
    saw_active = False
    while time.monotonic() < deadline:
        try:
            status = _kaggle_cli("kernels", "status", kernel_slug, timeout_seconds=30).stdout
            k_state = _parse_kaggle_worker_status(status)
        except Exception:
            time.sleep(20)
            continue
        if k_state in {"QUEUED", "RUNNING"}:
            saw_active = True
            phase = "kaggle_queued" if k_state == "QUEUED" else "kaggle_running"
            msg = "Kaggle en cola; esperando worker..." if k_state == "QUEUED" else "Kaggle ejecutando ahora (descarga/render/módulos/subida). Tu PC solo monitorea."
            # don't overwrite detailed parsed progress
            with RUN_LOCK:
                cur_phase = RUN_STATE.get("phase")
                has_detail = cur_phase not in {"kaggle_queued", "kaggle_running", "starting", "search", "selected", "kaggle_push", "kaggle_launch"}
            if not has_detail:
                _run_progress({"phase": phase, "message": msg, "percent": max(9.0, float(RUN_STATE.get("percent") or 9.0))})
            if k_state == "RUNNING" and time.monotonic() >= next_logs_probe_at:
                got_live = False
                topic = str(RUN_STATE.get("telemetry_topic") or _schedule_telemetry_topic() or "").strip()
                if topic:
                    relay = pull_live_status(topic, expected_run_id=run_id)
                    if relay:
                        upd: dict[str, Any] = {
                            "phase": str(relay.get("phase") or "kaggle_running"),
                            "message": str(relay.get("message") or "Procesando en Kaggle"),
                            "percent": float(relay.get("percent") or 12.0),
                            "upload_percent": relay.get("upload_percent"),
                            "upload_type": str(relay.get("upload_type") or ""),
                            "live_logs": list(relay.get("logs") or []),
                            "gpu": str(relay.get("gpu") or ""),
                        }
                        if relay.get("selected_video"):
                            upd["selected_candidate"] = relay["selected_video"]
                        _run_progress(upd)
                        got_live = True
                        if str(relay.get("status") or "").lower() == "error":
                            with RUN_LOCK:
                                RUN_STATE.update({"status": "error", "phase": "error", "message": str(relay.get("message") or "Error en Kaggle.")})
                                snap = deepcopy(RUN_STATE)
                            _persist_run_history(snap)
                            return
                if not got_live:
                    try:
                        remote_logs = _kaggle_cli("kernels", "logs", kernel_slug, timeout_seconds=90).stdout
                        live_update = _extract_kaggle_telemetry(remote_logs, run_id)
                        if live_update:
                            _run_progress(live_update)
                    except Exception:
                        pass
                next_logs_probe_at = time.monotonic() + 8
            time.sleep(10)
            continue
        elapsed = time.monotonic() - started
        if k_state == "COMPLETE" and (saw_active or elapsed >= 30):
            break
        if k_state in {"ERROR", "FAILED"} and (saw_active or elapsed >= 60):
            with RUN_LOCK:
                RUN_STATE.update({"status": "error", "phase": "error", "message": "Kaggle terminó con error. Revisa los logs del kernel en Kaggle."})
                snap = deepcopy(RUN_STATE)
            _persist_run_history(snap)
            return
        if k_state.startswith("CANCEL") and (saw_active or elapsed >= 60):
            with RUN_LOCK:
                RUN_STATE.update({"status": "error", "phase": "error", "message": "La ejecución en Kaggle fue cancelada."})
                snap = deepcopy(RUN_STATE)
            _persist_run_history(snap)
            return
        time.sleep(20)

    # download result
    output_dir = RUN_WORK_DIR / f"kaggle_output_{run_id}"
    last_err = None
    for attempt in range(3):
        try:
            shutil.rmtree(output_dir, ignore_errors=True)
            _kaggle_cli("kernels", "output", kernel_slug, "-p", str(output_dir), timeout_seconds=600)
            result_file = next((p for p in output_dir.rglob("worker_result.json") if p.is_file()), None)
            if not result_file:
                raise RuntimeError("Kaggle terminó pero no devolvió worker_result.json")
            rendered = json.loads(result_file.read_text(encoding="utf-8"))
            if rendered.get("run_id") and rendered.get("run_id") != run_id:
                # stale result; keep waiting a bit
                raise RuntimeError("worker_result.json pertenece a otro run")
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(10 * (attempt + 1))
    if last_err:
        with RUN_LOCK:
            RUN_STATE.update({"status": "error", "phase": "error", "message": f"Kaggle terminó pero no pude descargar el resultado: {last_err}"})
            snap = deepcopy(RUN_STATE)
        _persist_run_history(snap)
        return

    result_status = rendered.get("status", "")
    msg = {
        "ok": "Videos publicados correctamente desde Kaggle",
        "preview_ok": "Render completado en Kaggle (solo preview; no se subió a YouTube)",
        "schedule_disabled": "Calendario apagado: no se procesó nada",
        "no_valid_downloads": "No se pudo descargar ningún video válido dentro de Kaggle",
    }.get(result_status, result_status or "Ejecución terminada")
    outputs = []
    for result_key, kind in (("long", "horizontal"), ("short", "vertical")):
        item = rendered.get(result_key)
        if item and (item.get("url") or item.get("file")):
            outputs.append({"kind": kind, "title": item.get("title", kind.title()), "url": item.get("url", ""), "studio_url": item.get("studio_url", ""), "file": "", "privacy_status": item.get("privacy_status", rendered.get("privacy", ""))})
    with RUN_LOCK:
        RUN_STATE.update({
            "status": "complete" if result_status in {"ok", "preview_ok", "module_test_ok", "schedule_disabled"} else "error",
            "phase": "complete" if result_status in {"ok", "preview_ok", "module_test_ok", "schedule_disabled"} else "error",
            "message": msg, "percent": 100, "result": rendered, "outputs": outputs,
        })
        snap = deepcopy(RUN_STATE)
    _persist_run_history(snap)


@app.on_event("startup")
def start_daily_search_scheduler() -> None:
    if not getattr(app.state, "search_scheduler_started", False):
        threading.Thread(target=_scheduler_loop, daemon=True, name="viral-search-scheduler").start()
        app.state.search_scheduler_started = True
    threading.Thread(target=_resume_interrupted_kaggle_run, daemon=True, name="kaggle-resume").start()


def get_current_user(request: Request) -> str:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        try:
            data = serializer.loads(token, max_age=86400 * 7)
            return data["u"]
        except BadSignature:
            pass
    host = (request.client.host if request.client else "").strip()
    if host in {"127.0.0.1", "::1", "localhost"}:
        return os.environ.get("FACTORY_ADMIN_USER", "admin")
    raise HTTPException(status_code=401, detail="No autenticado")


class LoginReq(BaseModel):
    username: str
    password: str


class ClipIn(BaseModel):
    title: str
    source_url: str
    category: str = "Mascotas/Chascarros"
    narration: str = ""
    short_hook: str = ""
    status: str = "pending"
    license_status: str = "pending"


class JobIn(BaseModel):
    name: str
    headline: str
    target_type: str = "both"
    status: str = "queued"
    notes: str = ""


class PubIn(BaseModel):
    pub_type: str
    video_id: str
    title: str
    url: str
    studio_url: str = ""
    related_long_id: str = ""
    publish_at: str = ""
    status: str = "scheduled"


class LicenseIn(BaseModel):
    creator_name: str
    contact_channel: str
    clip_url: str
    status: str = "pending"
    notes: str = ""


class RunNowIn(BaseModel):
    query: str = ""
    clip_ids: list[int] = []
    privacy: str = "public"  # "public" | "private" | "preview"
    modules: Optional[list[str]] = None
    long_seconds: Optional[int] = 60
    short_seconds: Optional[int] = 30
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    selected_video_url: str = ""
    selected_video_title: str = ""
    selected_video_duration: Optional[float] = None
    selected_video_channel: str = ""


class ComfyUrlIn(BaseModel):
    url: str = ""


class KaggleTokenIn(BaseModel):
    token: str = ""


class PrivateCampaignIn(BaseModel):
    pairs: int = 2


class ModuleTestIn(BaseModel):
    module_id: str


class SearchIn(BaseModel):
    query: str


class CalendarIn(BaseModel):
    search_date: str
    query: str


class ScheduleTimeIn(BaseModel):
    time: str


class ScheduleEnabledIn(BaseModel):
    enabled: bool


class ScheduleSlotIn(BaseModel):
    query: str
    modules: list[str] = []


class ScheduleSlotsIn(BaseModel):
    runs_per_day: int = 1
    start_time: str = "10:00"
    long_seconds: int = 60
    short_seconds: int = 30
    slots: list[ScheduleSlotIn] = []


def _persist_run_history(snapshot: dict[str, Any] | None = None) -> None:
    if snapshot is None:
        with RUN_LOCK:
            snapshot = deepcopy(RUN_STATE)
    else:
        snapshot = deepcopy(snapshot)
    run_id = snapshot.get("run_id")
    if not run_id:
        return
    with get_conn() as conn:
        conn.execute(
            """UPDATE run_history SET status=?, phase=?, message=?, percent=?, upload_percent=?,
               outputs_json=?, error=?, finished_at=? WHERE run_id=?""",
            (
                snapshot.get("status", "running"), snapshot.get("phase", ""), snapshot.get("message", ""),
                float(snapshot.get("percent", 0) or 0), snapshot.get("upload_percent"),
                json.dumps(snapshot.get("outputs", []), ensure_ascii=False),
                snapshot.get("message", "") if snapshot.get("status") == "error" else "",
                datetime.now(timezone.utc).isoformat() if snapshot.get("status") in {"complete", "error"} else "",
                run_id,
            ),
        )


def _run_progress(update: dict[str, Any]) -> None:
    with RUN_LOCK:
        if RUN_STATE.get("status") != "running":
            return
        if not str(update.get("phase", "")).startswith("upload_"):
            RUN_STATE["upload_percent"] = None
        RUN_STATE.update(update)
    _persist_run_history()


def _kaggle_cli(*args: str, timeout_seconds: int = 300) -> subprocess.CompletedProcess[str]:
    venv_py = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    try:
        result = subprocess.run(
            [py_exe, "-m", "kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Kaggle CLI superó el límite de {timeout_seconds} segundos.") from exc
    if result.returncode:
        details = (result.stderr or result.stdout or "Kaggle CLI falló").strip()
        raise RuntimeError(details[-1000:])
    return result


def _is_valid_mp4(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 1024:
            return False
        with path.open("rb") as video:
            return b"ftyp" in video.read(32)
    except OSError:
        return False


def _publication_clip_selection(rendered: dict[str, Any], clips: list[dict[str, Any]], run_clips: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    clips_by_hash = {str(c.get("clip_hash") or clip_hash(str(c.get("source_url", "")))): c for c in clips}
    long_order = list((rendered.get("long") or {}).get("clip_hashes") or [c.get("clip_hash") for c in run_clips])
    short_order = list((rendered.get("short") or {}).get("clip_hashes") or [c.get("clip_hash") for c in run_clips])
    long_clips = [clips_by_hash[str(h)] for h in long_order if str(h) in clips_by_hash]
    short_clips = [clips_by_hash[str(h)] for h in short_order if str(h) in clips_by_hash]
    return long_clips, short_clips, (long_clips or short_clips or run_clips or clips or [{}])[0]


def _verify_uploaded_videos(youtube: Any, video_ids: list[str], expected_privacy: str = "public") -> dict[str, dict[str, Any]]:
    for attempt in range(4):
        items = youtube.videos().list(part="snippet,status,contentDetails", id=",".join(video_ids)).execute().get("items", [])
        by_id = {item.get("id"): item for item in items}
        if len(by_id) == len(video_ids) and all(by_id.get(video_id, {}).get("status", {}).get("privacyStatus") == expected_privacy for video_id in video_ids):
            return by_id
        if attempt < 3:
            time.sleep(3)
    raise RuntimeError(f"YouTube no confirmó que ambos videos tengan visibilidad '{expected_privacy}'.")


def _parse_kaggle_worker_status(output: str) -> str:
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", output, re.IGNORECASE)
    if not match:
        match = re.search(r'\bhas status\s+"?([A-Z_]+)', output, re.IGNORECASE)
    return match.group(1).upper() if match else ""


def _parse_kaggle_progress_logs(output: str, run_id: str) -> dict[str, Any] | None:
    try:
        entries = json.loads(output)
        log_text = "\n".join(
            str(entry.get("data", "")) for entry in entries if isinstance(entry, dict)
        )
    except (TypeError, ValueError):
        log_text = output
    if run_id:
        run_marker = f"Run ID Kaggle: {run_id}"
        if run_marker not in log_text:
            return None
        run_log = log_text.rsplit(run_marker, 1)[-1]
    elif "Run ID Kaggle:" in log_text:
        run_log = log_text.rsplit("Run ID Kaggle:", 1)[-1]
    else:
        run_log = log_text
    updates = re.findall(
        r"(?:Campaña|Progreso|Turno\s+\d+\s+·)\s*(\d+(?:\.\d+)?)%\s+\[([a-z0-9_]+)\]:\s*(.*)", run_log,
    )
    if not updates:
        return None
    percent_text, phase, message = updates[-1]
    snapshot: dict[str, Any] = {
        "phase": phase,
        "message": message.strip()[:500],
        "percent": max(0.0, min(100.0, float(percent_text))),
        "upload_percent": None,
    }
    if phase in {"upload_horizontal", "upload_vertical"}:
        upload_match = re.search(r"(?:a YouTube|YouTube|horizontal|Short|vertical)[^0-9]{0,20}(\d+(?:\.\d+)?)%", message)
        if upload_match:
            snapshot["upload_percent"] = max(0.0, min(100.0, float(upload_match.group(1))))
            snapshot["upload_type"] = "horizontal" if phase == "upload_horizontal" else "Short"
    return snapshot


def _extract_kaggle_telemetry(output: str, run_id: str = "") -> dict[str, Any] | None:
    parsed = _parse_kaggle_progress_logs(output, run_id)
    if not parsed:
        return None
    try:
        entries = json.loads(output)
        log_text = "\n".join(str(e.get("data", "")) for e in entries if isinstance(e, dict))
    except (TypeError, ValueError):
        log_text = output
    run_log = log_text.rsplit(f"Run ID Kaggle: {run_id}", 1)[-1] if run_id and f"Run ID Kaggle: {run_id}" in log_text else (
        log_text.rsplit("Run ID Kaggle:", 1)[-1] if "Run ID Kaggle:" in log_text else log_text
    )
    updates = re.findall(r"(?:Campaña|Progreso|Turno\s+\d+\s+·)\s*(\d+(?:\.\d+)?)%\s+\[([a-z0-9_]+)\]:\s*(.*)", run_log)
    live_logs = [f"[{ph}] {float(pct):.0f}% · {msg.strip()[:180]}" for pct, ph, msg in updates[-10:]]
    selected_video = next((msg.strip()[:300] for _, ph, msg in reversed(updates) if ph == "selected" or "Video elegido:" in msg), None)
    out = {**parsed, "live_logs": live_logs}
    if selected_video:
        out["selected_video"] = selected_video
    return out


def _terminal_kaggle_status_is_current(status: str, saw_active: bool, elapsed: float) -> bool:
    terminal = status.startswith("CANCEL") or status in {"ERROR", "FAILED"}
    return not terminal or saw_active or elapsed >= 60


def _run_on_kaggle(run_id: str, state_path: Path) -> dict[str, Any]:
    with KAGGLE_LOCK:
        return _run_on_kaggle_locked(run_id, state_path)


def _run_on_kaggle_locked(run_id: str, state_path: Path, *, resume_only: bool = False) -> dict[str, Any]:
    dataset_slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
    kernel_slug = os.environ.get("KAGGLE_KERNEL_SLUG", "").strip()
    if not dataset_slug or not kernel_slug:
        raise RuntimeError("Configura KAGGLE_STATE_DATASET y KAGGLE_KERNEL_SLUG en .env.")
    if not (os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))):
        raise RuntimeError("Falta autenticación de Kaggle. Añade KAGGLE_API_TOKEN en .env; Run Now no usará el GPU del PC.")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    campaign_mode = RUN_STATE.get("mode") == "private_trend_campaign"
    privacy_mode = str(RUN_STATE.get("privacy") or "public").lower()
    if privacy_mode not in {"public", "private", "preview"}:
        privacy_mode = "public"
    preview_only = privacy_mode == "preview"
    run_clips = list(state.get("clips", []))
    run_clip_hashes = [str(c.get("clip_hash") or clip_hash(str(c.get("source_url", "")))) for c in run_clips]
    # Keep the full library in the Kaggle dataset, while telling the worker which
    # selected clips belong to this run.
    catalog = export_to_state_file()
    catalog_clips = {
        str(c.get("clip_hash") or clip_hash(str(c.get("source_url", "")))): c
        for c in catalog.get("clips", [])
    }
    for clip in run_clips:
        key = str(clip.get("clip_hash") or clip_hash(str(clip.get("source_url", ""))))
        catalog_clips[key] = clip
    state["clips"] = list(catalog_clips.values())
    existing_req = state.get("run_request") if isinstance(state.get("run_request"), dict) else {}
    module_test = RUN_STATE.get("mode") == "module_test" or bool(existing_req.get("module_preview_only"))
    expected_channel = os.environ.get("YT_EXPECTED_CHANNEL_ID", "UC3F0SMi1Y4OzXbyZLrKt1fQ").strip()
    run_modules = RUN_STATE.get("modules")
    if run_modules is None:
        run_modules = list((state.get("config", {}).get("modules") or {}).get("enabled", []))
    search_query = str(existing_req.get("search_query") or RUN_STATE.get("search_query") or "").strip()
    telemetry_topic = str(existing_req.get("telemetry_topic") or RUN_STATE.get("telemetry_topic") or f"vsf-{run_id[:12]}-{secrets.token_hex(6)}")
    long_sec = RUN_STATE.get("long_seconds") or existing_req.get("long_seconds")
    short_sec = RUN_STATE.get("short_seconds") or existing_req.get("short_seconds")
    state["run_request"] = {
        "run_id": run_id,
        "clip_hashes": run_clip_hashes,
        "force_horizontal": not campaign_mode,
        "publish_now": not module_test and not campaign_mode and not preview_only,
        "privacy": privacy_mode,
        "modules": list(run_modules),
        "telemetry_topic": telemetry_topic,
        # Kaggle handles both rendering and direct YouTube upload unless preview-only is requested.
        "dry_run": module_test or preview_only,
        "module_preview_only": module_test,
        "private_trend_campaign": campaign_mode,
        "campaign_pair_count": 2 if campaign_mode else 0,
        # The user explicitly approved exactly four private test uploads.
        "campaign_upload_ceiling_24h": 8 if campaign_mode else 0,
    }
    if long_sec:
        state["run_request"]["long_seconds"] = int(long_sec)
    if short_sec:
        state["run_request"]["short_seconds"] = int(short_sec)
    if search_query:
        state["run_request"]["search_query"] = search_query
    req_start = RUN_STATE.get("start_seconds")
    if req_start is None:
        req_start = existing_req.get("start_seconds")
    req_end = RUN_STATE.get("end_seconds")
    if req_end is None:
        req_end = existing_req.get("end_seconds")
    if req_start is not None:
        state["run_request"]["start_seconds"] = float(req_start)
    if req_end is not None:
        state["run_request"]["end_seconds"] = float(req_end)
    for key in ("selected_video_url", "selected_video_title", "selected_video_channel"):
        val = str(RUN_STATE.get(key) or existing_req.get(key) or "").strip()
        if val:
            state["run_request"][key] = val
    sel_dur = RUN_STATE.get("selected_video_duration")
    if sel_dur is None:
        sel_dur = existing_req.get("selected_video_duration")
    if sel_dur is not None:
        state["run_request"]["selected_video_duration"] = float(sel_dur)
    if not module_test and not preview_only and expected_channel:
        state["run_request"]["expected_channel_id"] = expected_channel
    if any(str(c.get("source_url", "")).startswith("original-pilot:") for c in run_clips):
        state["run_request"]["original_pilot"] = "gato-auditor"
    save_state(state_path, state)

    test_inputs_dir = None
    if module_test:
        rendered_dir = RUN_WORK_DIR / "outputs"
        long_source = next(iter(sorted(rendered_dir.glob("long_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)), None)
        short_source = next(iter(sorted(rendered_dir.glob("short_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)), None)
        if not long_source or not short_source:
            raise RuntimeError("Primero debe existir un horizontal y un Short renderizados en este panel.")
        test_inputs_dir = RUN_WORK_DIR / "module_test_inputs"
        test_inputs_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(long_source, test_inputs_dir / "long.mp4")
        shutil.copy2(short_source, test_inputs_dir / "short.mp4")

    youtube = None
    if not module_test and not campaign_mode and not preview_only:
        youtube = load_youtube_service(token_path=ROOT_DIR / "token.json")
        preflight_history = get_channel_history(youtube)
        if expected_channel and preflight_history["channel_id"] != expected_channel:
            raise RuntimeError(f"El OAuth local apunta a {preflight_history['channel_id']}, no al canal esperado; no se iniciará Kaggle.")

    clips_cache_files: list[Path] = []
    if not module_test and not campaign_mode:
        cache_dir = RUN_WORK_DIR / "clips_cache"
        for c in run_clips:
            ch = str(c.get("clip_hash") or clip_hash(str(c.get("source_url", ""))))
            cached_mp4 = cache_dir / f"{ch}.mp4"
            if cached_mp4.is_file() and _is_valid_mp4(cached_mp4):
                clips_cache_files.append(cached_mp4)

    _run_progress({"phase": "kaggle_push", "message": "Enviando el trabajo y el motor a Kaggle", "percent": 4})
    current = _kaggle_cli("kernels", "status", kernel_slug).stdout
    if _parse_kaggle_worker_status(current) in {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}:
        raise RuntimeError("El notebook Kaggle todavía tiene un trabajo activo o en cola; espera a que termine o cancélalo.")
    push_bundle_to_kaggle_dataset(
        dataset_slug=dataset_slug,
        state_file=state_path,
        engine_dir=ROOT_DIR / "engine",
        staging_dir=ROOT_DIR / "work" / "kaggle_staging",
        message=f"Run Now {run_id[:8]}",
        worker_dir=ROOT_DIR / "kaggle_worker",
        test_inputs_dir=test_inputs_dir,
        clips_cache_files=clips_cache_files or None,
    )

    def _needs_gpu_for_run(sf: Path) -> bool:
        try:
            st = json.loads(sf.read_text(encoding="utf-8"))
            req = st.get("run_request") if isinstance(st.get("run_request"), dict) else {}
            mods = req.get("modules")
            if not isinstance(mods, list):
                mods = (st.get("config") or {}).get("modules", {}).get("enabled", [])
            return any(str(m).strip() == "comfyui" for m in (mods or []))
        except Exception:
            return False

    use_gpu = _needs_gpu_for_run(state_path)
    accel_label = "GPU T4 x2" if use_gpu else "CPU (sin cola GPU)"
    push_dir = ROOT_DIR / "work" / "kaggle_kernel_push"
    push_dir.mkdir(parents=True, exist_ok=True)
    meta_src = ROOT_DIR / "kaggle_worker" / "kernel-metadata.json"
    nb_src = ROOT_DIR / "kaggle_worker" / "run_factory.ipynb"
    meta_data = json.loads(meta_src.read_text(encoding="utf-8"))
    meta_data["enable_gpu"] = "true" if use_gpu else "false"
    (push_dir / "kernel-metadata.json").write_text(json.dumps(meta_data, indent=2), encoding="utf-8")
    shutil.copy2(nb_src, push_dir / "run_factory.ipynb")

    _run_progress({"phase": "kaggle_launch", "message": f"Iniciando notebook remoto en Kaggle ({accel_label})", "percent": 8})
    _kaggle_cli("kernels", "push", "-p", str(push_dir), timeout_seconds=600)
    _run_progress({"phase": "kaggle_running", "message": f"Kaggle ({accel_label}) arrancando; el PC no renderiza ni usa su GPU", "percent": 12})
    push_started = time.monotonic()
    deadline = push_started + 10 * 60 * 60
    saw_active = False
    consecutive_status_errors = 0
    consecutive_unknown_statuses = 0
    consecutive_unparsed_statuses = 0
    next_probe_at = push_started + 60
    next_logs_probe_at = push_started
    next_queue_msg_at = push_started
    last_reported_kaggle_state = ""
    while True:
        if time.monotonic() >= deadline:
            raise RuntimeError("Kaggle superó el tiempo máximo de espera de 10 horas.")
        try:
            status = _kaggle_cli("kernels", "status", kernel_slug).stdout
            consecutive_status_errors = 0
        except Exception as exc:
            consecutive_status_errors += 1
            if consecutive_status_errors >= 5:
                raise RuntimeError(f"No se pudo consultar el estado de Kaggle tras 5 intentos: {exc}") from exc
            time.sleep(20)
            continue
        k_state = _parse_kaggle_worker_status(status)
        if not k_state:
            consecutive_unparsed_statuses += 1
            if consecutive_unparsed_statuses >= 5:
                raise RuntimeError("Kaggle devolvió un formato de estado desconocido: " + status.strip()[-500:])
            time.sleep(20)
            continue
        consecutive_unparsed_statuses = 0
        if k_state == "QUEUED" and (last_reported_kaggle_state != "QUEUED" or time.monotonic() >= next_queue_msg_at):
            waited_min = int((time.monotonic() - push_started) // 60)
            if use_gpu:
                q_msg = f"En cola de Kaggle pidiendo GPU T4 x2 ({waited_min} min). La cola gratis suele saturarse; si no usas LTX-2.3 22B, cancela esta versión en Kaggle y usa un módulo CPU."
            else:
                q_msg = f"En cola de Kaggle pidiendo worker CPU ({waited_min} min, sin cola de GPU). Suele iniciar en 10–30 s; si tarda más de 2 min, revisa Active Events en Kaggle."
            _run_progress({
                "phase": "kaggle_queued",
                "message": q_msg,
                "percent": 9,
            })
            next_queue_msg_at = time.monotonic() + 60
        last_reported_kaggle_state = k_state
        if k_state in {"QUEUED", "RUNNING"}:
            saw_active = True
            consecutive_unknown_statuses = 0
            if k_state == "RUNNING" and time.monotonic() >= next_logs_probe_at:
                got_live = False
                topic = str(RUN_STATE.get("telemetry_topic") or "").strip()
                if topic:
                    relay = pull_live_status(topic, expected_run_id=run_id)
                    if relay:
                        upd: dict[str, Any] = {
                            "phase": str(relay.get("phase") or "kaggle_running"),
                            "message": str(relay.get("message") or "Kaggle procesando..."),
                            "percent": float(relay.get("percent") or 12.0),
                            "upload_percent": relay.get("upload_percent"),
                            "upload_type": str(relay.get("upload_type") or ""),
                            "live_logs": list(relay.get("logs") or []),
                            "gpu": str(relay.get("gpu") or ""),
                        }
                        if relay.get("selected_video"):
                            upd["selected_candidate"] = relay["selected_video"]
                        _run_progress(upd)
                        got_live = True
                        if str(relay.get("status") or "").lower() == "error":
                            raise RuntimeError(str(relay.get("message") or "Error en Kaggle."))
                if not got_live:
                    try:
                        remote_logs = _kaggle_cli("kernels", "logs", kernel_slug, timeout_seconds=90).stdout
                        live_update = _extract_kaggle_telemetry(remote_logs, run_id)
                        if live_update:
                            _run_progress(live_update)
                            got_live = True
                    except Exception as exc:
                        logger.info("Progreso de Kaggle aún no disponible para %s: %s", run_id[:8], exc)
                if not got_live and RUN_STATE.get("phase") in {"kaggle_queued", "kaggle_launch", "kaggle_push", "kaggle_running"}:
                    elapsed_s = int(time.monotonic() - push_started)
                    _run_progress({
                        "phase": "kaggle_running",
                        "message": f"Kaggle en ejecución ({elapsed_s}s); descargando/renderizando...",
                        "percent": max(12.0, float(RUN_STATE.get("percent") or 12.0)),
                    })
                next_logs_probe_at = time.monotonic() + 8
        elif k_state == "COMPLETE":
            if saw_active:
                break
            # A fast module test may finish before the first poll; accept COMPLETE
            # only after its output proves that this run_id completed.
            if time.monotonic() >= next_probe_at:
                probe_dir = RUN_WORK_DIR / f"kaggle_probe_{run_id}"
                shutil.rmtree(probe_dir, ignore_errors=True)
                try:
                    _kaggle_cli("kernels", "output", kernel_slug, "-p", str(probe_dir), timeout_seconds=600)
                    probe_result = next((p for p in probe_dir.rglob("worker_result.json") if p.is_file()), None)
                    if probe_result and json.loads(probe_result.read_text(encoding="utf-8")).get("run_id") == run_id:
                        break
                except Exception as exc:
                    logger.info("Salida de prueba Kaggle todavía no disponible: %s", exc)
                finally:
                    shutil.rmtree(probe_dir, ignore_errors=True)
                next_probe_at = time.monotonic() + 60
            if time.monotonic() - push_started >= 5 * 60:
                raise RuntimeError("Kaggle sigue reportando COMPLETE sin una salida worker_result del run_id actual; se cancela la espera segura.")
        elif k_state.startswith("CANCEL"):
            if _terminal_kaggle_status_is_current(k_state, saw_active, time.monotonic() - push_started):
                raise RuntimeError("El notebook Kaggle fue cancelado: " + status.strip()[-500:])
        elif k_state in {"ERROR", "FAILED"}:
            if _terminal_kaggle_status_is_current(k_state, saw_active, time.monotonic() - push_started):
                raise RuntimeError("El notebook Kaggle terminó con error: " + status.strip()[-500:])
        else:
            consecutive_unknown_statuses += 1
            if consecutive_unknown_statuses >= 15:
                raise RuntimeError("Kaggle devolvió un estado que el panel no reconoce: " + status.strip()[-500:])
        time.sleep(20)

    _run_progress({"phase": "kaggle_sync", "message": "Descargando el resultado de Kaggle y actualizando el panel", "percent": 92})
    try:
        final_logs = _kaggle_cli("kernels", "logs", kernel_slug, timeout_seconds=60).stdout
        final_tel = _extract_kaggle_telemetry(final_logs, run_id)
        if final_tel:
            tel_update: dict[str, Any] = {"live_logs": final_tel.get("live_logs", [])}
            if final_tel.get("selected_video"):
                tel_update["selected_video"] = final_tel["selected_video"]
            _run_progress(tel_update)
    except Exception:
        pass
    output_dir = RUN_WORK_DIR / f"kaggle_output_{run_id}"
    last_output_error = None
    for attempt in range(3):
        try:
            _run_progress({"phase": "kaggle_sync", "message": f"Descargando resultado de Kaggle (intento {attempt + 1}/3)...", "percent": 92})
            shutil.rmtree(output_dir, ignore_errors=True)
            _kaggle_cli("kernels", "output", kernel_slug, "-p", str(output_dir), timeout_seconds=600)
            candidate_result = next((p for p in output_dir.rglob("worker_result.json") if p.is_file()), None)
            if not candidate_result:
                raise RuntimeError("download returned no worker_result.json")
            candidate_rendered = json.loads(candidate_result.read_text(encoding="utf-8"))
            if candidate_rendered.get("run_id") != run_id:
                raise RuntimeError(
                    f"worker_result.json corresponde a otra corrida ({str(candidate_rendered.get('run_id'))[:8]} ≠ {run_id[:8]})"
                )
            last_output_error = None
            break
        except Exception as exc:
            last_output_error = exc
            if "otra corrida" in str(exc):
                break
            if attempt < 2:
                time.sleep(10 * (attempt + 1))
    if last_output_error:
        raise RuntimeError(f"Kaggle terminó, pero falló la descarga de sus artefactos tras 3 intentos: {last_output_error}") from last_output_error

    result_file = next((p for p in output_dir.rglob("worker_result.json") if p.is_file()), None)
    if not result_file:
        raise RuntimeError("Kaggle no devolvió worker_result.json para esta ejecución; no se usarán resultados anteriores.")
    rendered = json.loads(result_file.read_text(encoding="utf-8"))
    if rendered.get("run_id") != run_id:
        raise RuntimeError("El resultado de Kaggle pertenece a otra ejecución; se descarta para evitar publicar archivos viejos.")
    if campaign_mode:
        result_root = result_file.parent.resolve()
        output_state = result_root / "factory_state.json"
        if not output_state.is_file():
            raise RuntimeError("Kaggle terminó la campaña sin devolver factory_state.json.")
        shutil.copy2(output_state, state_path)
        import_from_state_file(state_path)
        if rendered.get("status") == "ok":
            outputs: list[dict[str, Any]] = []
            for index, pair in enumerate(rendered.get("pairs", []), start=1):
                for key, kind in (("horizontal", "horizontal"), ("short", "vertical")):
                    item = pair.get(key) or {}
                    outputs.append({
                        "kind": kind,
                        "title": item.get("title", f"Par {index}"),
                        "url": item.get("url", ""),
                        "studio_url": item.get("studio_url", ""),
                        "file": "",
                        "privacy_status": "private",
                        "trend": pair.get("trend", ""),
                        "duration_seconds": pair.get("durations_seconds", {}).get("horizontal" if key == "horizontal" else "short"),
                    })
            rendered["outputs"] = outputs
        return rendered
    if rendered.get("status") != "ok":
        return {**rendered, "status": rendered.get("status", "remote_incomplete"), "errors": rendered.get("errors", [])}

    result_root = result_file.parent.resolve()
    output_state = result_root / "factory_state.json"
    if not output_state.is_file():
        raise RuntimeError("Kaggle completó, pero no devolvió factory_state.json para esta ejecución.")
    remote_state = output_state

    previews = RUN_WORK_DIR / "outputs"
    previews.mkdir(parents=True, exist_ok=True)
    def copy_current_artifact(kind: str, field: str, suffix: str, required: bool = False) -> Path | None:
        item = rendered.get(kind)
        value = item.get(field) if isinstance(item, dict) else None
        if not value:
            if required:
                raise RuntimeError(f"Kaggle no reportó el archivo {kind}.{field} para esta ejecución.")
            return None
        name = str(value)
        if Path(name).name != name or Path(name).suffix.lower() != suffix:
            raise RuntimeError(f"Kaggle reportó una ruta inválida para {kind}.{field}.")
        source = (result_root / name).resolve()
        if source.parent != result_root or not source.is_file():
            if required:
                raise RuntimeError(f"Falta el artefacto actual {kind}.{field} devuelto por Kaggle.")
            return None
        if suffix == ".mp4" and not _is_valid_mp4(source):
            if required:
                raise RuntimeError(f"El MP4 actual {kind} está vacío, truncado o no tiene cabecera ISO-BMFF válida.")
            return None
        destination = previews / f"{kind}_{run_id}{suffix}"
        shutil.copy2(source, destination)
        return destination

    if module_test:
        long_name = result_file.parent / "horizontal_module_preview.mp4"
        short_name = result_file.parent / "vertical_module_preview.mp4"
        if not long_name.is_file() or not short_name.is_file():
            return {"status": "remote_incomplete", "message": "Kaggle no devolvió ambos previews de este módulo."}
        if not _is_valid_mp4(long_name) or not _is_valid_mp4(short_name):
            return {"status": "remote_incomplete", "message": "Uno de los previews de este módulo no es un MP4 válido."}
        long_file = previews / f"module_horizontal_{run_id}.mp4"
        short_file = previews / f"module_vertical_{run_id}.mp4"
        shutil.copy2(long_name, long_file)
        shutil.copy2(short_name, short_file)
        shutil.copy2(remote_state, state_path)
        try:
            push_bundle_to_kaggle_dataset(
                dataset_slug=dataset_slug, state_file=STATE_PATH, engine_dir=ROOT_DIR / "engine",
                staging_dir=ROOT_DIR / "work" / "kaggle_staging", message=f"Clean module test {run_id[:8]}",
                worker_dir=ROOT_DIR / "kaggle_worker",
            )
        except Exception as exc:
            logger.warning("No se pudieron retirar los videos temporales de prueba del Dataset Kaggle: %s", exc)
        return {
            "status": "module_test_ok",
            "long": {"file": str(long_file), "title": "Prueba del torneo de Cell · horizontal"},
            "short": {"file": str(short_file), "title": "Prueba del torneo de Cell · vertical"},
        }

    if preview_only:
        long_file = copy_current_artifact("long", "file", ".mp4", required=True)
        short_file = copy_current_artifact("short", "file", ".mp4", required=True)
        shutil.copy2(remote_state, state_path)
        return {
            "status": "preview_ok",
            "long": {"file": str(long_file), "title": "Preview horizontal (sin subir a YouTube)"},
            "short": {"file": str(short_file), "title": "Preview vertical (sin subir a YouTube)"},
        }

    shutil.copy2(remote_state, state_path)
    import_from_state_file(state_path)
    with LIVE_CACHE_LOCK:
        LIVE_CACHE["youtube"]["ts"] = 0.0
    yt_privacy = "private" if privacy_mode == "private" else "public"
    long_res = rendered.get("long") if isinstance(rendered.get("long"), dict) else None
    short_res = rendered.get("short") if isinstance(rendered.get("short"), dict) else None
    if long_res:
        long_res = {**long_res, "privacy_status": yt_privacy}
    if short_res:
        short_res = {**short_res, "privacy_status": yt_privacy}
    return {"status": "ok", "privacy": yt_privacy, "long": long_res, "short": short_res}


def _run_now_worker(run_id: str, state_path: Path) -> str:
    try:
        result = _run_on_kaggle(run_id, state_path)

        outputs: list[dict[str, Any]] = []
        for index, pair in enumerate(result.get("pairs", []), start=1):
            if not isinstance(pair, dict):
                continue
            for result_key, kind in (("horizontal", "horizontal"), ("short", "vertical")):
                item = pair.get(result_key)
                if not isinstance(item, dict):
                    continue
                outputs.append({
                    "kind": kind,
                    "title": item.get("title", f"Par {index}"),
                    "url": item.get("url", ""),
                    "studio_url": item.get("studio_url", ""),
                    "file": "",
                    "privacy_status": "private",
                    "trend": pair.get("trend", ""),
                    "duration_seconds": pair.get("durations_seconds", {}).get("horizontal" if result_key == "horizontal" else "short"),
                })
        for result_key, kind in (("long", "horizontal"), ("short", "vertical")):
            item = result.get(result_key)
            if item and (item.get("url") or item.get("file")):
                outputs.append({
                    "kind": kind,
                    "title": item.get("title", kind.title()),
                    "url": item.get("url", ""),
                    "studio_url": item.get("studio_url", ""),
                    "file": Path(item["file"]).name if item.get("file") else "",
                    "privacy_status": item.get("privacy_status", result.get("privacy", "")),
                })

        warning = ""

        with RUN_LOCK:
            result_status = result.get("status", "")
            status_message = {
                "ok": "Videos subidos como privados al canal y verificados" if result.get("privacy") == "private" else "Videos publicados correctamente desde Kaggle",
                "preview_ok": "Render completado en Kaggle (solo preview en el panel; no se subió a YouTube)",
                "skipped_daily_limit": (
                    "La campaña privada superaría el límite autorizado para esta prueba"
                    if RUN_STATE.get("mode") == "private_trend_campaign"
                    else "No quedan dos espacios de subida para publicar ambas versiones hoy"
                ),
                "insufficient_trend_sources": "No se encontraron dos tendencias con fuentes CC de 2–10 s; no se publicó un par incompleto",
                "module_test_ok": "Prueba del módulo completada en Kaggle; los previews están en el panel",
                "remote_incomplete": "Kaggle terminó, pero el panel no detectó las dos publicaciones",
                "no_approved_clips": "No hay clips aprobados con licencia para publicar",
                "no_valid_downloads": "No se pudo descargar ningún video válido",
                "insufficient_long_material": "yt-dlp descargó el video, pero dura menos de los 8:30 necesarios para crear la versión horizontal",
            }.get(result_status, result_status or "Ejecución terminada")
            if result_status == "ok" and RUN_STATE.get("mode") == "private_trend_campaign":
                status_message = "Dos pares procesados y subidos como privados desde Kaggle"
            if result_status == "error" and result.get("errors"):
                detail = result["errors"][0].get("error", "")
                if detail:
                    status_message = detail[:500]
            if result_status == "insufficient_long_material":
                available = int(result.get("available_seconds", 0))
                required = int(result.get("required_seconds", 510))
                status_message += f" ({available // 60}:{available % 60:02d} disponibles; {required // 60}:{required % 60:02d} requeridos)."
            if result_status == "no_valid_downloads" and result.get("errors"):
                detail = result["errors"][0].get("error", "")
                if detail:
                    status_message += ". Motivo: " + detail[:360]
            RUN_STATE.update({
                "status": "complete" if result_status in {"ok", "module_test_ok", "preview_ok"} else "error",
                "phase": "complete" if result_status in {"ok", "module_test_ok", "preview_ok"} else "error",
                "message": warning or status_message,
                "percent": 100,
                "result": result,
                "outputs": outputs,
                "warning": warning,
            })
            final_status = RUN_STATE["status"]
            final_snapshot = deepcopy(RUN_STATE)
        _persist_run_history(final_snapshot)
        return final_status
    except Exception as exc:
        partial_outputs: list[dict[str, Any]] = []
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            started_at = RUN_STATE.get("started_at", "")
            for item in saved.get("publications", []):
                if item.get("created_at", "") < started_at:
                    continue
                partial_outputs.append({
                    "kind": "vertical" if item.get("type") == "short" else "horizontal",
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "studio_url": item.get("studio_url", ""),
                    "file": "",
                })
        except Exception:
            pass
        with RUN_LOCK:
            RUN_STATE.update({
                "status": "error",
                "phase": "error",
                "message": str(exc)[:500],
                "percent": RUN_STATE.get("percent", 0),
                "outputs": partial_outputs,
            })
            final_snapshot = deepcopy(RUN_STATE)
        _persist_run_history(final_snapshot)
        return "error"


def _effective_query(search_date: str) -> str:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT query FROM search_calendar WHERE search_date <= ? ORDER BY search_date DESC LIMIT 1",
            (search_date,),
        ).fetchone()
    return str(row["query"]) if row else ""


def _schedule_time() -> str:
    with get_conn() as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key='search_time'").fetchone()
    return json.loads(row["value_json"]) if row else os.environ.get("FACTORY_SEARCH_TIME", "10:00")


def _launch_query_run(
    query: str,
    mode: str,
    scheduled_for: str = "",
    privacy: str = "public",
    modules: list[str] | None = None,
    long_seconds: int | None = None,
    short_seconds: int | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    selected_video_url: str = "",
    selected_video_title: str = "",
    selected_video_duration: float | None = None,
    selected_video_channel: str = "",
) -> dict[str, Any]:
    query = " ".join(query.split())[:200]
    if not query and not selected_video_url.strip():
        raise HTTPException(status_code=400, detail="Escribe una frase para buscar o elige un video.")
    if not query and selected_video_title:
        query = " ".join(selected_video_title.split())[:200]
    privacy_mode = str(privacy or "public").lower()
    if privacy_mode not in {"public", "private", "preview"}:
        raise HTTPException(status_code=422, detail="privacy debe ser 'public', 'private' o 'preview'.")
    if start_seconds is not None and end_seconds is not None:
        if end_seconds <= start_seconds:
            raise HTTPException(status_code=422, detail="El tiempo final debe ser mayor al tiempo inicial.")
        long_seconds = max(5, int(round(end_seconds - start_seconds)))
    if long_seconds is not None and not 5 <= int(long_seconds) <= 3600:
        raise HTTPException(status_code=422, detail="La duración horizontal debe estar entre 5 y 3600 segundos.")
    if short_seconds is not None and not 5 <= int(short_seconds) <= 59:
        raise HTTPException(status_code=422, detail="La duración vertical (Short) debe estar entre 5 y 59 segundos.")
    if modules is not None:
        installed = {m["id"] for m in list_modules(MODULES_DIR)}
        if any(not isinstance(m, str) or m not in installed for m in modules):
            raise HTTPException(status_code=400, detail="Uno o más módulos seleccionados no están instalados.")
    with RUN_LOCK:
        if RUN_STATE.get("status") == "running":
            raise HTTPException(status_code=409, detail="Ya hay una ejecución en curso.")
        run_id = uuid4().hex
        telemetry_topic = f"vsf-{run_id[:12]}-{secrets.token_hex(6)}"
        now = datetime.now(timezone.utc).isoformat()
        RUN_WORK_DIR.mkdir(parents=True, exist_ok=True)
        state_path = RUN_WORK_DIR / f"state_{run_id}.json"
        save_state(state_path, export_to_state_file())
        RUN_STATE.clear()
        RUN_STATE.update({
            "run_id": run_id, "query": query, "search_query": query, "mode": mode, "privacy": privacy_mode, "modules": modules,
            "long_seconds": int(long_seconds) if long_seconds is not None else None,
            "short_seconds": int(short_seconds) if short_seconds is not None else None,
            "start_seconds": float(start_seconds) if start_seconds is not None else None,
            "end_seconds": float(end_seconds) if end_seconds is not None else None,
            "selected_video_url": selected_video_url.strip(),
            "selected_video_title": selected_video_title.strip(),
            "selected_video_duration": float(selected_video_duration) if selected_video_duration is not None else None,
            "selected_video_channel": selected_video_channel.strip(),
            "telemetry_topic": telemetry_topic,
            "scheduled_for": scheduled_for,
            "status": "running", "phase": "search", "message": f"Buscando: {query}",
            "percent": 2, "upload_percent": None, "outputs": [], "candidates": [], "live_logs": [], "started_at": now,
        })
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO run_history(run_id,query,mode,scheduled_for,status,phase,message,percent,outputs_json,started_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (run_id, query, mode, scheduled_for, "running", "search", f"Buscando: {query}", 2, "[]", now),
            )
            if scheduled_for:
                conn.execute(
                    "INSERT OR REPLACE INTO schedule_runs(run_date,query,run_id,status,updated_at) VALUES(?,?,?,?,?)",
                    (scheduled_for, query, run_id, "running", now),
                )
        threading.Thread(target=_run_query_worker, args=(run_id, state_path, query, scheduled_for), daemon=True).start()
    return {"run_id": run_id, "status": "running", "query": query, "mode": mode, "privacy": privacy_mode}


def _run_query_worker(run_id: str, state_path: Path, query: str, scheduled_for: str) -> None:
    try:
        # Todo el trabajo pesado (búsqueda, descarga, render, módulos, subida) corre en Kaggle.
        # El panel local solo envía la orden y monitorea el progreso.
        dataset_slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
        kernel_slug = os.environ.get("KAGGLE_KERNEL_SLUG", "").strip()
        has_kaggle_auth = bool(os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))
        if dataset_slug and kernel_slug and has_kaggle_auth:
            _run_progress({"phase": "kaggle_push", "message": f"Enviando a Kaggle: buscar '{query}', descargar, renderizar y subir (todo en Kaggle)", "percent": 4})
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["clips"] = []
            request = state.get("run_request") if isinstance(state.get("run_request"), dict) else {}
            request.update({
                "run_id": run_id,
                "search_query": query,
                "telemetry_topic": str(RUN_STATE.get("telemetry_topic") or "").strip(),
                "publish_now": str(RUN_STATE.get("privacy") or "public") != "preview",
                "modules": RUN_STATE.get("modules"),
                "long_seconds": RUN_STATE.get("long_seconds"),
                "short_seconds": RUN_STATE.get("short_seconds"),
                "start_seconds": RUN_STATE.get("start_seconds"),
                "end_seconds": RUN_STATE.get("end_seconds"),
                "selected_video_url": RUN_STATE.get("selected_video_url") or "",
                "selected_video_title": RUN_STATE.get("selected_video_title") or "",
                "selected_video_duration": RUN_STATE.get("selected_video_duration"),
                "selected_video_channel": RUN_STATE.get("selected_video_channel") or "",
            })
            state["run_request"] = request
            save_state(state_path, state)
            final_status = _run_now_worker(run_id, state_path)
            if scheduled_for:
                with get_conn() as conn:
                    conn.execute("UPDATE schedule_runs SET status=?,updated_at=? WHERE run_date=?", (final_status, datetime.now(timezone.utc).isoformat(), scheduled_for))
            return

        # Fallback local (sin Kaggle configurado): buscar localmente.
        _run_progress({"phase": "search", "message": f"Buscando compilaciones recientes de: {query}", "percent": 5})
        youtube = load_youtube_service(token_path=ROOT_DIR / "token.json")

        youtube_used = set(get_channel_history(youtube).get("used_hashes", set()))
        with get_conn() as conn:
            database_used = {
                row["clip_hash"] for row in conn.execute(
                    "SELECT clip_hash FROM clips WHERE COALESCE(used_in_publication,'') != ''"
                ).fetchall()
            }
        already_used = youtube_used | database_used
        search_queries = [query]
        lowered = query.casefold()
        if "compilation" in lowered or "compilado" in lowered:
            search_queries.extend([query.replace("compilation", "moments").replace("compilado", "momentos"), query.replace("compilation", "videos").replace("compilado", "videos")])
        state = json.loads(state_path.read_text(encoding="utf-8"))
        out_cfg = state.get("config", {}).get("output") or {}
        long_override = RUN_STATE.get("long_seconds")
        long_min_sec = max(10, int(long_override or out_cfg.get("long_min_seconds", 180)))
        long_max_sec = max(long_min_sec, int(long_override or out_cfg.get("long_max_seconds", 720)))
        candidates_by_id: dict[str, dict[str, Any]] = {}
        for search_query in dict.fromkeys(search_queries):
            for item in search_youtube_candidates(
                youtube, search_query,
                region=os.environ.get("YT_CHANNEL_REGION", "CL"),
                minimum_seconds=long_min_sec,
            ):
                if clip_hash(str(item["url"])) not in already_used:
                    candidates_by_id[item["video_id"]] = item
        candidates = sorted(candidates_by_id.values(), key=lambda item: (item["views_per_day"], item["score"]), reverse=True)
        with get_conn() as conn:
            conn.execute("DELETE FROM search_candidates WHERE query=?", (query,))
            now = datetime.now(timezone.utc).isoformat()
            for candidate in candidates:
                conn.execute(
                    """INSERT OR REPLACE INTO search_candidates(query,video_id,title,url,score,metadata_json,created_at)
                       VALUES(?,?,?,?,?,?,?)""",
                    (query, candidate["video_id"], candidate["title"], candidate["url"], candidate["score"], json.dumps(candidate, ensure_ascii=False), now),
                )
        with RUN_LOCK:
            RUN_STATE["candidates"] = candidates[:8]
        if not candidates:
            with RUN_LOCK:
                RUN_STATE.update({"status": "error", "phase": "error", "message": f"No encontré videos nuevos para '{query}' de al menos {long_min_sec}s. Prueba otra frase o baja la duración mínima.", "percent": 100})
            _persist_run_history()
            if scheduled_for:
                with get_conn() as conn:
                    conn.execute("UPDATE schedule_runs SET status='error',updated_at=? WHERE run_date=?", (datetime.now(timezone.utc).isoformat(), scheduled_for))
            return

        selected = candidates[0]
        _run_progress({
            "phase": "selected",
            "message": f"Video elegido: {selected['title']} ({selected['duration_seconds']}s · {selected['channel_name']} · {selected['views_per_day']:,} vistas/día)",
            "percent": 8,
            "selected_candidate": selected,
        })
        source_duration = max(long_min_sec, int(selected["duration_seconds"]))
        window_seconds = random.randint(long_min_sec, min(long_max_sec, source_duration))
        max_start = max(0, source_duration - window_seconds)
        source_start = random.randint(0, max_start)
        clip = {
            "clip_hash": clip_hash(selected["url"]), "title": selected["title"], "source_url": selected["url"],
            "source_description": selected.get("description", ""),
            "category": query, "narration": f"Comentario original sobre {selected['title']}",
            "short_hook": f"El compilado más visto hoy de {query}", "status": "approved",
            "license_status": "owned_or_cc", "source_license": selected["license"],
            "source_channel_name": selected["channel_name"], "duration": selected["duration_seconds"],
            "source_start_seconds": source_start, "source_window_seconds": window_seconds,
        }
        state["clips"] = [clip]
        save_state(state_path, state)
        _run_progress({"phase": "download", "message": "Enviando candidato a Kaggle para descarga y renderizado", "percent": 10})
        final_status = _run_now_worker(run_id, state_path)
        if scheduled_for:
            with get_conn() as conn:
                conn.execute("UPDATE schedule_runs SET status=?,updated_at=? WHERE run_date=?", (final_status, datetime.now(timezone.utc).isoformat(), scheduled_for))
    except Exception as exc:
        with RUN_LOCK:
            RUN_STATE.update({"status": "error", "phase": "error", "message": str(exc)[:500], "percent": 100})
        _persist_run_history()
        if scheduled_for:
            with get_conn() as conn:
                conn.execute("UPDATE schedule_runs SET status='error',updated_at=? WHERE run_date=?", (datetime.now(timezone.utc).isoformat(), scheduled_for))


def _schedule_telemetry_topic() -> str:
    with STATE_LOCK:
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
            cfg = json.loads(row["value_json"]) if row else deepcopy(DEFAULT_STATE["config"])
            sched = cfg.setdefault("schedule", {})
            topic = str(sched.get("telemetry_topic") or "").strip()
            if not topic:
                topic = f"vsf-sched-{secrets.token_hex(8)}"
                sched["telemetry_topic"] = topic
                conn.execute("UPDATE settings SET value_json=? WHERE key='factory_config'", (json.dumps(cfg),))
                export_to_state_file()
            return topic


def _schedule_config() -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
    cfg = json.loads(row["value_json"]) if row else {}
    sched = cfg.get("schedule") if isinstance(cfg.get("schedule"), dict) else {}
    runs_per_day = max(1, min(6, int(sched.get("runs_per_day", 1) or 1)))
    start_time = str(sched.get("start_time") or _schedule_time() or "10:00")
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", start_time):
        start_time = "10:00"
    slots = sched.get("slots") if isinstance(sched.get("slots"), list) else []
    base_h, base_m = (int(p) for p in start_time.split(":"))
    step_minutes = (24 * 60) // runs_per_day
    computed_slots: list[dict[str, Any]] = []
    for idx in range(runs_per_day):
        total_min = (base_h * 60 + base_m + idx * step_minutes) % (24 * 60)
        slot_time = f"{total_min // 60:02d}:{total_min % 60:02d}"
        raw = slots[idx] if idx < len(slots) and isinstance(slots[idx], dict) else {}
        computed_slots.append({
            "slot": idx + 1,
            "time": slot_time,
            "query": str(raw.get("query", "")).strip(),
            "modules": [str(m) for m in (raw.get("modules") or []) if isinstance(m, str)],
        })
    computed_slots.sort(key=lambda s: s["time"])
    return {
        "enabled": bool(sched.get("enabled", False)),
        "runs_per_day": runs_per_day,
        "start_time": start_time,
        "long_seconds": max(10, min(3600, int(sched.get("long_seconds", 60) or 60))),
        "short_seconds": max(5, min(59, int(sched.get("short_seconds", 30) or 30))),
        "interval_hours": round(24 / runs_per_day, 2),
        "slots": computed_slots,
    }


def _schedule_enabled() -> bool:
    return bool(_schedule_config()["enabled"])


def _sync_state_to_kaggle_if_configured(reason: str = "Sync schedule") -> bool:
    slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
    has_auth = bool(os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))
    if not slug or not has_auth:
        return False
    with _kaggle_operation():
        export_to_state_file()
        push_bundle_to_kaggle_dataset(
            dataset_slug=slug,
            state_file=STATE_PATH,
            engine_dir=ROOT_DIR / "engine",
            staging_dir=ROOT_DIR / "work" / "kaggle_staging",
            message=reason,
            worker_dir=ROOT_DIR / "kaggle_worker",
        )
    return True


def _local_utc_offset_minutes() -> int:
    offset = datetime.now().astimezone().utcoffset()
    return int(offset.total_seconds() // 60) if offset is not None else -180


def _scheduler_loop() -> None:
    # Autonomous daily runs execute inside Kaggle Schedule using publishAt slots
    # so the user's PC can stay turned off for weeks without duplicating uploads.
    return


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html_path = Path(__file__).parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.post("/api/auth/login")
def login(body: LoginReq):
    with get_conn() as conn:
        row = conn.execute("SELECT username, password_hash FROM users WHERE username = ?", (body.username,)).fetchone()
    if not row or not verify_password(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Credenciales incorrectas")
    tok = serializer.dumps({"u": row["username"]})
    resp = JSONResponse({"ok": True, "username": row["username"]})
    resp.set_cookie(COOKIE_NAME, tok, httponly=True, samesite="lax", max_age=86400 * 7)
    return resp


@app.post("/api/auth/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE_NAME)
    return resp


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/me")
def me(user: str = Depends(get_current_user)):
    return {"username": user}


def _fetch_kaggle_live(refresh: bool = False) -> dict[str, Any]:
    dataset_slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
    kernel_slug = os.environ.get("KAGGLE_KERNEL_SLUG", "").strip()
    has_auth = bool(os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))
    with RUN_LOCK:
        run_snap = deepcopy(RUN_STATE)
    kernel_url = f"https://www.kaggle.com/code/{kernel_slug}/edit" if kernel_slug else "https://www.kaggle.com/code"
    elapsed_min = None
    last_started = str(run_snap.get("started_at") or "")
    if not last_started:
        try:
            with get_conn() as conn:
                row_last = conn.execute("SELECT started_at FROM run_history ORDER BY started_at DESC LIMIT 1").fetchone()
                if row_last:
                    last_started = str(row_last["started_at"] or "")
        except Exception:
            pass
    if last_started:
        try:
            started_dt = datetime.fromisoformat(last_started.replace("Z", "+00:00"))
            elapsed_min = round(max(0.0, (datetime.now(timezone.utc) - started_dt).total_seconds() / 60.0), 1)
        except Exception:
            pass

    base: dict[str, Any] = {
        "configured": bool(dataset_slug and kernel_slug and has_auth),
        "dataset_slug": dataset_slug,
        "kernel_slug": kernel_slug,
        "kernel_url": kernel_url,
        "elapsed_min": elapsed_min,
        "worker_status": "UNCONFIGURED" if not (dataset_slug and kernel_slug and has_auth) else "UNKNOWN",
        "auth_expired": False,
        "advice_level": "idle",
        "advice_title": "",
        "advice_steps": [],
        "live_phase": run_snap.get("phase", "idle"),
        "live_message": run_snap.get("message", ""),
        "live_percent": run_snap.get("percent", 0),
        "upload_percent": run_snap.get("upload_percent"),
        "upload_type": run_snap.get("upload_type", ""),
        "gpu": run_snap.get("gpu", ""),
        "selected_video": (
            f"{run_snap['selected_candidate'].get('title', '')} ({run_snap['selected_candidate'].get('duration_seconds', 0)}s · {run_snap['selected_candidate'].get('channel_name', '')})"
            if isinstance(run_snap.get("selected_candidate"), dict)
            else run_snap.get("selected_video")
        ),
        "live_logs": run_snap.get("live_logs", []),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "error": "",
    }
    if not base["configured"]:
        return base
    if run_snap.get("status") == "running":
        base["worker_status"] = "RUNNING"
        return base
    now_mono = time.monotonic()
    with LIVE_CACHE_LOCK:
        cached = LIVE_CACHE["kaggle"]
        if not refresh and cached["data"] is not None and (now_mono - cached["ts"]) < 8.0:
            return deepcopy(cached["data"])
    try:
        status_out = _kaggle_cli("kernels", "status", kernel_slug, timeout_seconds=25).stdout
        k_state = _parse_kaggle_worker_status(status_out) or "UNKNOWN"
        base["worker_status"] = k_state
        if k_state in {"RUNNING", "QUEUED", "COMPLETE"}:
            if k_state == "QUEUED":
                base["live_phase"] = "kaggle_queued"
                mins = float(base.get("elapsed_min") or 0.0)
                if mins >= 3.0:
                    base["live_message"] = f"Kaggle lleva {mins:.0f} min en cola (posible cola de GPU T4 x2)."
                    base["advice_level"] = "danger"
                    base["advice_title"] = f"⚠ Kaggle lleva {mins:.0f} min en COLA (no está avanzando)"
                    base["advice_steps"] = [
                        "1. Abre VideoTube en Kaggle (botón de abajo).",
                        "2. Abajo a la izquierda abre 'Active Events' → en la versión que dice 'Queued' pulsa '⋯' → Cancel.",
                        "3. Vuelve aquí y pulsa 'Destrabar panel' → marca un módulo CPU (ej. ComfyUI AI Artístico (CPU)) y pulsa 'Ejecutar'.",
                    ]
                else:
                    base["live_message"] = f"En cola de Kaggle ({mins:.0f} min); esperando asignación de worker..."
                    base["advice_level"] = "warn"
                    base["advice_title"] = "⏳ En cola de Kaggle — espera 1–2 minutos"
                    base["advice_steps"] = [
                        "Si pediste un módulo CPU suele arrancar en 10–30 segundos.",
                        "Si pediste 'ComfyUI LTX-2.3 (GPU)' puede demorar mucho por fila de GPU gratis.",
                    ]
            elif k_state == "RUNNING":
                base["live_phase"] = "kaggle_running"
                base["live_message"] = "Kaggle ejecutando notebook remoto..."
                base["advice_level"] = "ok"
                base["advice_title"] = "✅ Todo va bien — Kaggle está procesando el video"
                base["advice_steps"] = [
                    "No necesitas dejar abierta ninguna pestaña de Kaggle ni de Chrome: las corridas se ejecutan en segundo plano en VideoTube.",
                    "Solo mantén abierta la pestaña de Kaggle si estás usando ComfyUI en modo interactivo (túnel).",
                ]
                relay = pull_live_status(_schedule_telemetry_topic())
                if relay and relay.get("status") == "running":
                    base["live_phase"] = str(relay.get("phase") or "kaggle_running")
                    base["live_message"] = str(relay.get("message") or base["live_message"])
                    base["live_percent"] = float(relay.get("percent") or 12.0)
                    base["upload_percent"] = relay.get("upload_percent")
                    base["upload_type"] = str(relay.get("upload_type") or "")
                    base["gpu"] = str(relay.get("gpu") or "")
                    if isinstance(relay.get("selected_video"), dict):
                        sv = relay["selected_video"]
                        base["selected_video"] = f"{sv.get('title', '')} ({sv.get('duration_seconds', 0)}s · {sv.get('channel_name', '')})"
                    base["live_logs"] = list(relay.get("logs") or [])
            if k_state == "COMPLETE" or not base["live_logs"]:
                try:
                    logs_out = _kaggle_cli("kernels", "logs", kernel_slug, timeout_seconds=25).stdout
                    parsed = _extract_kaggle_telemetry(logs_out, "")
                    if parsed and (k_state == "RUNNING" or not run_snap.get("run_id")):
                        base["live_phase"] = parsed["phase"]
                        base["live_message"] = parsed["message"]
                        base["live_percent"] = parsed["percent"]
                        base["upload_percent"] = parsed.get("upload_percent")
                        base["upload_type"] = parsed.get("upload_type", "")
                        if parsed.get("selected_video"):
                            base["selected_video"] = parsed["selected_video"]
                        base["live_logs"] = parsed.get("live_logs", [])
                    elif parsed and not base["live_logs"]:
                        base["live_logs"] = parsed.get("live_logs", [])
                except Exception:
                    pass
    except Exception as exc:
        err_msg = str(exc)
        base["error"] = err_msg[:240]
        if any(tok in err_msg.lower() for tok in ("authentication required", "401", "403", "unauthorized", "permission", "datasets.get")):
            base["auth_expired"] = True
            base["worker_status"] = "AUTH_EXPIRED"
    with LIVE_CACHE_LOCK:
        LIVE_CACHE["kaggle"] = {"ts": time.monotonic(), "data": deepcopy(base)}
    return base


def _fetch_youtube_live(max_uploads_per_24h: int, refresh: bool = False) -> dict[str, Any]:
    tok_path = ROOT_DIR / "token.json"
    base: dict[str, Any] = {
        "configured": tok_path.is_file(),
        "channel_id": "",
        "channel_title": "",
        "channel_url": "",
        "uploads_24h": 0,
        "max_uploads_per_24h": max_uploads_per_24h,
        "remaining_today": max_uploads_per_24h,
        "recent_videos": [],
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "error": "",
    }
    if not tok_path.is_file():
        return base
    now_mono = time.monotonic()
    with LIVE_CACHE_LOCK:
        cached = LIVE_CACHE["youtube"]
        if not refresh and cached["data"] is not None and (now_mono - cached["ts"]) < 45.0:
            data = deepcopy(cached["data"])
            data["max_uploads_per_24h"] = max_uploads_per_24h
            data["remaining_today"] = max(0, max_uploads_per_24h - int(data.get("uploads_24h", 0)))
            return data
    try:
        yt = load_youtube_service(token_path=tok_path)
        hist = get_channel_history(yt, max_pages=1)
        videos = hist.get("videos", [])
        uploads_24h = count_uploads_last_24h(videos)
        top_ids = [v["video_id"] for v in videos[:6] if v.get("video_id")]
        details = get_recent_videos_details(yt, top_ids) if top_ids else {}
        recent = []
        for v in videos[:6]:
            vid = v.get("video_id", "")
            d = details.get(vid, {})
            recent.append({
                "video_id": vid,
                "title": v.get("title", ""),
                "published_at": v.get("published_at", ""),
                "url": f"https://www.youtube.com/watch?v={vid}",
                "studio_url": f"https://studio.youtube.com/video/{vid}/edit",
                "privacy_status": d.get("privacy_status", ""),
                "publish_at": d.get("publish_at", ""),
            })
        base.update({
            "channel_id": hist["channel_id"],
            "channel_title": hist["channel_title"],
            "channel_url": f"https://www.youtube.com/channel/{hist['channel_id']}",
            "uploads_24h": uploads_24h,
            "remaining_today": max(0, max_uploads_per_24h - uploads_24h),
            "recent_videos": recent,
        })
    except Exception as exc:
        err_msg = str(exc)
        base["error"] = err_msg[:240]
        if any(tok in err_msg.lower() for tok in ("authentication required", "401", "403", "unauthorized", "permission", "datasets.get")):
            base["auth_expired"] = True
            base["worker_status"] = "AUTH_EXPIRED"
    with LIVE_CACHE_LOCK:
        LIVE_CACHE["youtube"] = {"ts": time.monotonic(), "data": deepcopy(base)}
    return base


@app.get("/api/status/live")
def live_status(refresh: bool = False, user: str = Depends(get_current_user)):
    counts = dashboard(user)
    cfg = get_settings(user)
    out_cfg = cfg.get("output") if isinstance(cfg.get("output"), dict) else {}
    seam_cfg = cfg.get("seam_carving") if isinstance(cfg.get("seam_carving"), dict) else {}
    shuf_cfg = cfg.get("shuffle") if isinstance(cfg.get("shuffle"), dict) else {}
    boom_cfg = cfg.get("boomerang") if isinstance(cfg.get("boomerang"), dict) else {}
    max_24h = int(out_cfg.get("max_uploads_per_24h", 2))

    panel_run = get_run_now_status(user)
    today = datetime.now().astimezone().date().isoformat()
    effective_query = _effective_query(today)
    schedule_cfg = _schedule_config()
    sched_time = schedule_cfg["start_time"]
    tz_name = datetime.now().astimezone().tzname() or "hora local"
    with get_conn() as conn:
        today_run_row = conn.execute("SELECT run_date, query, run_id, status, updated_at FROM schedule_runs WHERE run_date=?", (today,)).fetchone()
    today_run = dict(today_run_row) if today_run_row else None
    if today_run:
        daily_state = "completed" if today_run["status"] in {"complete", "ok"} else ("running" if today_run["status"] == "running" else "error")
    elif not schedule_cfg["enabled"]:
        daily_state = "paused"
    elif not effective_query:
        daily_state = "no_query"
    else:
        daily_state = "pending"

    installed_mods = {m["id"]: m for m in list_modules(MODULES_DIR)}
    enabled_ids = list((cfg.get("modules") or {}).get("enabled", []))
    enabled_mods = [
        {"id": mid, "name": installed_mods[mid]["name"], "runtime": installed_mods[mid]["runtime"]}
        for mid in enabled_ids if mid in installed_mods
    ]

    kaggle_live = _fetch_kaggle_live(refresh=refresh)
    gpu_str = str(kaggle_live.get("gpu") or "")
    gpu_active = bool(re.search(r"cuda|tesla|t4|p100|gpu|a100|l4|v100", gpu_str, re.I)) and "cpu" not in gpu_str.lower()
    comfy_url = str((cfg.get("comfyui") or {}).get("url") or "").strip()

    return {
        "counts": counts,
        "panel_run": panel_run,
        "kaggle": kaggle_live,
        "gpu_active": gpu_active,
        "comfyui_url": comfy_url,
        "youtube": _fetch_youtube_live(max_24h, refresh=refresh),
        "daily_task": {
            "today": today,
            "schedule_enabled": schedule_cfg["enabled"],
            "schedule_time": sched_time,
            "long_seconds": schedule_cfg["long_seconds"],
            "short_seconds": schedule_cfg["short_seconds"],
            "timezone": tz_name,
            "effective_query": effective_query,
            "status": daily_state,
            "run": today_run,
        },
        "pipeline_summary": {
            "seam_carving_enabled": bool(seam_cfg.get("enabled", True)),
            "seam_carving_mode": str(seam_cfg.get("mode", "seam_carving_gpu")),
            "seam_carving_strength": float(seam_cfg.get("strength", 1.65)),
            "shuffle_enabled": bool(shuf_cfg.get("enabled", True)),
            "boomerang_enabled": bool(boom_cfg.get("enabled", True)),
            "processing_mode": str(out_cfg.get("processing_mode", "fast")),
            "enabled_modules": enabled_mods,
        },
    }


@app.get("/api/dashboard")
def dashboard(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        clips_ok = conn.execute("SELECT COUNT(*) c FROM clips WHERE status='approved' AND used_in_publication=''").fetchone()["c"]
        clips_used = conn.execute("SELECT COUNT(*) c FROM clips WHERE used_in_publication!=''").fetchone()["c"]
        pubs = conn.execute("SELECT COUNT(*) c FROM publications").fetchone()["c"]
        jobs_q = conn.execute("SELECT COUNT(*) c FROM jobs WHERE status='queued'").fetchone()["c"]
        lic_p = conn.execute("SELECT COUNT(*) c FROM licenses WHERE status='pending'").fetchone()["c"]
        trends_c = conn.execute("SELECT COUNT(*) c FROM trends").fetchone()["c"]
    return {
        "clips_ready": clips_ok,
        "clips_used": clips_used,
        "publications": pubs,
        "jobs_queued": jobs_q,
        "licenses_pending": lic_p,
        "trends_cached": trends_c,
        "kaggle_dataset": os.environ.get("KAGGLE_STATE_DATASET", ""),
        "kaggle_kernel": os.environ.get("KAGGLE_KERNEL_SLUG", ""),
    }


# ---------------- DESCUBRIMIENTO ----------------
@app.get("/api/discovery")
def list_trends(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM trends ORDER BY id DESC LIMIT 60").fetchall()]


@app.post("/api/discovery/refresh")
def refresh_trends(user: str = Depends(get_current_user)):
    region = os.environ.get("YT_CHANNEL_REGION", "CL")
    items = fetch_reddit_trends() + fetch_google_trends_rss(region)
    tok_path = ROOT_DIR / "token.json"
    if tok_path.exists():
        try:
            yt = load_youtube_service(token_path=tok_path)
            items += fetch_youtube_most_popular(yt, region=region)
        except Exception:
            pass
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        for it in items:
            conn.execute(
                "INSERT INTO trends(source, title, url, score, status, created_at) VALUES(?,?,?,?,?,?)",
                (it["source"], it["title"], it.get("media_url") or it["url"], int(it.get("score", 0)), "new", now),
            )
    export_to_state_file()
    return {"added": len(items)}


@app.get("/api/calendar")
def get_calendar(days: int = 21, user: str = Depends(get_current_user)):
    days = max(7, min(days, 60))
    today = datetime.now().astimezone().date()
    with get_conn() as conn:
        entries = [dict(r) for r in conn.execute("SELECT search_date,query FROM search_calendar ORDER BY search_date").fetchall()]
        runs = {r["run_date"]: dict(r) for r in conn.execute("SELECT run_date,query,status,updated_at FROM schedule_runs").fetchall()}
    overrides = {e["search_date"]: e["query"] for e in entries}
    effective = ""
    past = sorted((d, q) for d, q in overrides.items() if d <= today.isoformat())
    if past:
        effective = past[-1][1]
    rendered = []
    for offset in range(days):
        day = (today + timedelta(days=offset)).isoformat()
        if day in overrides:
            effective = overrides[day]
        rendered.append({"date": day, "query": effective, "is_override": day in overrides, "run": runs.get(day)})
    return {
        "days": rendered,
        "entries": entries,
        "time": _schedule_time(),
        "enabled": _schedule_enabled(),
        "schedule": _schedule_config(),
        "timezone": datetime.now().astimezone().tzname() or "hora local",
    }


@app.put("/api/calendar/slots")
def save_calendar_slots(body: ScheduleSlotsIn, user: str = Depends(get_current_user)):
    if not 1 <= body.runs_per_day <= 6:
        raise HTTPException(status_code=422, detail="runs_per_day debe estar entre 1 y 6.")
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", body.start_time):
        raise HTTPException(status_code=422, detail="start_time debe tener formato HH:MM.")
    if not 10 <= body.long_seconds <= 3600:
        raise HTTPException(status_code=422, detail="La duración horizontal debe estar entre 10 y 3600 segundos.")
    if not 5 <= body.short_seconds <= 59:
        raise HTTPException(status_code=422, detail="La duración del Short debe estar entre 5 y 59 segundos.")
    installed = {m["id"] for m in list_modules(MODULES_DIR)}
    cleaned_slots: list[dict[str, Any]] = []
    for idx in range(body.runs_per_day):
        slot_in = body.slots[idx] if idx < len(body.slots) else ScheduleSlotIn(query="", modules=[])
        q = " ".join(slot_in.query.split())[:200]
        mods = [m for m in dict.fromkeys(slot_in.modules) if m in installed]
        cleaned_slots.append({"slot": idx + 1, "query": q, "modules": mods})
    with STATE_LOCK:
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
            cfg = json.loads(row["value_json"]) if row else deepcopy(DEFAULT_STATE["config"])
            prev_sched = cfg.get("schedule") if isinstance(cfg.get("schedule"), dict) else {}
            cfg["schedule"] = {
                "enabled": bool(prev_sched.get("enabled", False)),
                "runs_per_day": body.runs_per_day,
                "start_time": body.start_time,
                "long_seconds": body.long_seconds,
                "short_seconds": body.short_seconds,
                "utc_offset_minutes": _local_utc_offset_minutes(),
                "slots": cleaned_slots,
            }
            out_cfg = cfg.setdefault("output", {})
            out_cfg["max_uploads_per_24h"] = max(int(out_cfg.get("max_uploads_per_24h", 2) or 2), body.runs_per_day * 2)
            conn.execute("UPDATE settings SET value_json=? WHERE key='factory_config'", (json.dumps(cfg),))
            conn.execute(
                "INSERT INTO settings(key,value_json) VALUES('search_time',?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                (json.dumps(body.start_time),),
            )
        export_to_state_file()
    synced = False
    try:
        synced = _sync_state_to_kaggle_if_configured(f"Update {body.runs_per_day} daily slots")
    except Exception as exc:
        logger.warning("No se pudieron sincronizar los turnos a Kaggle: %s", exc)
    return {"ok": True, "schedule": _schedule_config(), "synced_to_kaggle": synced}


@app.put("/api/calendar/enabled")
def set_calendar_enabled(body: ScheduleEnabledIn, user: str = Depends(get_current_user)):
    with STATE_LOCK:
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
            cfg = json.loads(row["value_json"]) if row else deepcopy(DEFAULT_STATE["config"])
            sched = cfg.get("schedule") if isinstance(cfg.get("schedule"), dict) else {}
            cfg["schedule"] = {**sched, "enabled": bool(body.enabled)}
            conn.execute("UPDATE settings SET value_json=? WHERE key='factory_config'", (json.dumps(cfg),))
        export_to_state_file()
    synced = False
    try:
        synced = _sync_state_to_kaggle_if_configured(f"Schedule {'ON' if body.enabled else 'OFF'}")
    except Exception as exc:
        logger.warning("No se pudo sincronizar el estado del calendario a Kaggle: %s", exc)
    return {"ok": True, "enabled": bool(body.enabled), "synced_to_kaggle": synced}


@app.post("/api/calendar")
def save_calendar_entry(body: CalendarIn, user: str = Depends(get_current_user)):
    try:
        parsed = date.fromisoformat(body.search_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Fecha inválida.") from exc
    query = " ".join(body.query.split())[:200]
    if not query:
        raise HTTPException(status_code=400, detail="La búsqueda no puede quedar vacía.")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO search_calendar(search_date,query,created_at) VALUES(?,?,?) ON CONFLICT(search_date) DO UPDATE SET query=excluded.query,created_at=excluded.created_at",
            (parsed.isoformat(), query, datetime.now(timezone.utc).isoformat()),
        )
    export_to_state_file()
    return {"ok": True, "date": parsed.isoformat(), "query": query}


@app.delete("/api/calendar/{search_date}")
def delete_calendar_entry(search_date: str, user: str = Depends(get_current_user)):
    try:
        date.fromisoformat(search_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Fecha inválida.") from exc
    with get_conn() as conn:
        conn.execute("DELETE FROM search_calendar WHERE search_date=?", (search_date,))
    export_to_state_file()
    return {"ok": True}


@app.put("/api/calendar/time")
def set_calendar_time(body: ScheduleTimeIn, user: str = Depends(get_current_user)):
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", body.time):
        raise HTTPException(status_code=400, detail="Usa una hora entre 00:00 y 23:59.")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO settings(key,value_json) VALUES('search_time',?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
            (json.dumps(body.time),),
        )
    return {"ok": True, "time": body.time}


@app.get("/api/run-history")
def list_run_history(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM run_history ORDER BY started_at DESC LIMIT 30").fetchall()
    output = []
    for row in rows:
        item = dict(row)
        item["outputs"] = json.loads(item.pop("outputs_json", "[]"))
        output.append(item)
    return output


@app.delete("/api/discovery/{tid}")
def delete_trend(tid: int, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM trends WHERE id=?", (tid,))
    export_to_state_file()
    return {"ok": True}


# ---------------- BIBLIOTECA (CLIPS CRUD) ----------------
@app.get("/api/clips")
def list_clips(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM clips ORDER BY id DESC").fetchall()]


@app.post("/api/clips")
def create_clip(body: ClipIn, user: str = Depends(get_current_user)):
    source_url = body.source_url.strip()
    if not source_url:
        raise HTTPException(status_code=422, detail="source_url no puede estar vacío.")
    h = clip_hash(source_url)
    now = datetime.now(timezone.utc).isoformat()
    status = "approved" if body.status == "approved" and body.license_status in {"owned_or_cc", "granted"} else "pending"
    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO clips(clip_hash, title, source_url, category, narration, short_hook, status, license_status, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (h, body.title, source_url, body.category, body.narration, body.short_hook, status, body.license_status, now),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Ya existe un clip con esa URL.") from exc
    export_to_state_file()
    return {"ok": True, "clip_hash": h}


@app.put("/api/clips/{cid}")
def update_clip(cid: int, body: ClipIn, user: str = Depends(get_current_user)):
    source_url = body.source_url.strip()
    if not source_url:
        raise HTTPException(status_code=422, detail="source_url no puede estar vacío.")
    h = clip_hash(source_url)
    status = "approved" if body.status == "approved" and body.license_status in {"owned_or_cc", "granted"} else "pending"
    try:
        with get_conn() as conn:
            conn.execute(
                """UPDATE clips SET clip_hash=?, title=?, source_url=?, category=?, narration=?, short_hook=?, status=?, license_status=? WHERE id=?""",
                (h, body.title, source_url, body.category, body.narration, body.short_hook, status, body.license_status, cid),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Ya existe un clip con esa URL.") from exc
    export_to_state_file()
    return {"ok": True}


@app.delete("/api/clips/{cid}")
def delete_clip(cid: int, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM clips WHERE id=?", (cid,))
    export_to_state_file()
    return {"ok": True}


# ---------------- PROCESAMIENTO (JOBS CRUD) ----------------
@app.get("/api/jobs")
def list_jobs(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()]


@app.post("/api/run-campaign")
def start_private_campaign(body: PrivateCampaignIn, user: str = Depends(get_current_user)):
    if body.pairs != 2:
        raise HTTPException(status_code=400, detail="La campaña de prueba está limitada a dos pares.")
    with RUN_LOCK:
        if RUN_STATE.get("status") == "running":
            raise HTTPException(status_code=409, detail="Ya hay una ejecución en curso.")
        run_id = uuid4().hex
        state = export_to_state_file()
        RUN_WORK_DIR.mkdir(parents=True, exist_ok=True)
        state_path = RUN_WORK_DIR / f"state_{run_id}.json"
        save_state(state_path, state)
        started_at = datetime.now(timezone.utc).isoformat()
        query = "Dos pares privados · tendencias actuales · Kaggle"
        message = "Preparando campaña privada en Kaggle"
        RUN_STATE.clear()
        RUN_STATE.update({
            "run_id": run_id,
            "query": query,
            "mode": "private_trend_campaign",
            "status": "running",
            "phase": "starting",
            "message": message,
            "percent": 1,
            "upload_percent": None,
            "outputs": [],
            "started_at": started_at,
        })
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO run_history(run_id,query,mode,status,phase,message,percent,outputs_json,started_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (run_id, query, "private_trend_campaign", "running", "starting", message, 1, "[]", started_at),
            )
        threading.Thread(target=_run_now_worker, args=(run_id, state_path), daemon=True).start()
    return {"run_id": run_id, "status": "running", "pairs": 2, "uploads": 4, "privacy_status": "private"}


@app.post("/api/run-now")
def start_run_now(body: RunNowIn, user: str = Depends(get_current_user)):
    privacy_mode = str(body.privacy or "public").lower()
    if privacy_mode not in {"public", "private", "preview"}:
        raise HTTPException(status_code=422, detail="privacy debe ser 'public', 'private' o 'preview'.")
    if body.query.strip() or body.selected_video_url.strip():
        return _launch_query_run(
            body.query,
            "manual",
            privacy=privacy_mode,
            modules=body.modules,
            long_seconds=body.long_seconds,
            short_seconds=body.short_seconds,
            start_seconds=body.start_seconds,
            end_seconds=body.end_seconds,
            selected_video_url=body.selected_video_url,
            selected_video_title=body.selected_video_title,
            selected_video_duration=body.selected_video_duration,
            selected_video_channel=body.selected_video_channel,
        )
    clip_ids = list(dict.fromkeys(body.clip_ids))
    if not clip_ids or len(clip_ids) > 20:
        raise HTTPException(status_code=400, detail="Selecciona entre 1 y 20 clips.")
    if body.long_seconds is not None and not 10 <= body.long_seconds <= 3600:
        raise HTTPException(status_code=422, detail="Duración horizontal fuera de rango.")
    if body.short_seconds is not None and not 5 <= body.short_seconds <= 59:
        raise HTTPException(status_code=422, detail="Duración del Short fuera de rango.")

    placeholders = ",".join("?" for _ in clip_ids)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM clips WHERE id IN ({placeholders})",
            clip_ids,
        ).fetchall()
    clips = [dict(row) for row in rows]
    if len(clips) != len(clip_ids):
        raise HTTPException(status_code=404, detail="Uno o más clips seleccionados ya no existen.")
    if any(c["status"] != "approved" or c["license_status"] not in {"owned_or_cc", "granted", "operator_approved"} for c in clips):
        raise HTTPException(status_code=400, detail="Solo se pueden ejecutar clips aprobados con permiso o licencia confirmada.")
    if privacy_mode != "preview" and any(c.get("used_in_publication") for c in clips):
        raise HTTPException(status_code=400, detail="La selección incluye clips ya publicados.")

    with RUN_LOCK:
        if RUN_STATE.get("status") == "running":
            raise HTTPException(status_code=409, detail="Ya hay una ejecución en curso.")
        run_id = uuid4().hex
        state = export_to_state_file()
        state["clips"] = clips
        RUN_WORK_DIR.mkdir(parents=True, exist_ok=True)
        state_path = RUN_WORK_DIR / f"state_{run_id}.json"
        save_state(state_path, state)
        RUN_STATE.clear()
        RUN_STATE.update({
            "run_id": run_id,
            "query": "Ejecución desde Biblioteca",
            "mode": "manual_clip",
            "privacy": privacy_mode,
            "long_seconds": body.long_seconds,
            "short_seconds": body.short_seconds,
            "status": "running",
            "phase": "starting",
            "message": "Preparando la ejecución",
            "percent": 1,
            "upload_percent": None,
            "outputs": [],
            "started_at": datetime.now(timezone.utc).isoformat(),
        })
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO run_history(run_id,query,mode,status,phase,message,percent,outputs_json,started_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (run_id, "Ejecución desde Biblioteca", "manual_clip", "running", "starting", "Preparando la ejecución", 1, "[]", RUN_STATE["started_at"]),
            )
        threading.Thread(target=_run_now_worker, args=(run_id, state_path), daemon=True).start()
    return {"run_id": run_id, "status": "running", "selected": len(clips), "privacy": privacy_mode}


@app.get("/api/run-now")
def get_run_now_status(user: str = Depends(get_current_user)):
    with RUN_LOCK:
        snapshot = dict(RUN_STATE)
    if snapshot.get("status") != "idle":
        return snapshot
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM run_history ORDER BY started_at DESC LIMIT 1").fetchone()
    if row:
        latest = dict(row)
        latest["outputs"] = json.loads(latest.pop("outputs_json", "[]"))
        return latest
    return snapshot


@app.post("/api/run-now/reset")
def reset_run_now_state(user: str = Depends(get_current_user)):
    now = datetime.now(timezone.utc).isoformat()
    with RUN_LOCK:
        old_id = str(RUN_STATE.get("run_id") or "")
        RUN_STATE.clear()
        RUN_STATE.update({
            "run_id": "",
            "status": "idle",
            "phase": "idle",
            "message": "Estado liberado manualmente; listo para ejecutar.",
            "percent": 0,
            "upload_percent": None,
            "outputs": [],
            "live_logs": [],
        })
    with get_conn() as conn:
        if old_id:
            conn.execute(
                "UPDATE run_history SET status='error', phase='cancelled', message=?, finished_at=? WHERE run_id=? AND status='running'",
                ("Cancelado manualmente desde el panel.", now, old_id),
            )
        conn.execute(
            "UPDATE run_history SET status='error', phase='cancelled', message=?, finished_at=? WHERE status='running'",
            ("Liberado manualmente desde el panel.", now),
        )
    with LIVE_CACHE_LOCK:
        LIVE_CACHE["kaggle"] = {"ts": 0.0, "data": None}
    return {"ok": True, "message": "Panel destrabado. Si Kaggle sigue en QUEUED, cancela esa versión en Active Events de Kaggle."}


@app.get("/api/run-files/{filename}")
def get_run_file(filename: str, user: str = Depends(get_current_user)):
    root = (RUN_WORK_DIR / "outputs").resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root or candidate.suffix.lower() != ".mp4" or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Preview no encontrado.")
    return FileResponse(candidate, media_type="video/mp4", headers={"Cache-Control": "no-store, max-age=0"})


@app.post("/api/jobs")
def create_job(body: JobIn, user: str = Depends(get_current_user)):
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO jobs(name, headline, target_type, status, notes, created_at) VALUES(?,?,?,?,?,?)",
            (body.name, body.headline, body.target_type, body.status, body.notes, now),
        )
    export_to_state_file()
    return {"ok": True}


@app.put("/api/jobs/{jid}")
def update_job(jid: int, body: JobIn, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute(
            "UPDATE jobs SET name=?, headline=?, target_type=?, status=?, notes=? WHERE id=?",
            (body.name, body.headline, body.target_type, body.status, body.notes, jid),
        )
    export_to_state_file()
    return {"ok": True}


@app.delete("/api/jobs/{jid}")
def delete_job(jid: int, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM jobs WHERE id=?", (jid,))
    export_to_state_file()
    return {"ok": True}


# ---------------- PUBLICACIONES CRUD ----------------
@app.get("/api/publications")
def list_publications(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM publications ORDER BY id DESC").fetchall()]


@app.post("/api/publications")
def create_publication(body: PubIn, user: str = Depends(get_current_user)):
    now = datetime.now(timezone.utc).isoformat()
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO publications(pub_type, video_id, title, url, studio_url, related_long_id, publish_at, status, created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (body.pub_type, body.video_id, body.title, body.url, body.studio_url, body.related_long_id, body.publish_at, body.status, now),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Ya existe una publicación con ese video_id.") from exc
    export_to_state_file()
    return {"ok": True}


@app.delete("/api/publications/{pid}")
def delete_publication(pid: int, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM publications WHERE id=?", (pid,))
    export_to_state_file()
    return {"ok": True}


# ---------------- SOLICITUDES DE LICENCIA CRUD ----------------
@app.get("/api/licenses")
def list_licenses(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM licenses ORDER BY id DESC").fetchall()]


@app.post("/api/licenses")
def create_license(body: LicenseIn, user: str = Depends(get_current_user)):
    msg = (
        f"Hola {body.creator_name}, nos encantó tu clip ({body.clip_url}). "
        "Hacemos ediciones visuales con Seam Carving y damos crédito en la descripción. "
        "¿Nos autorizas usarlo? ¡Muchas gracias!"
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO licenses(creator_name, contact_channel, clip_url, status, template_msg, notes, created_at) VALUES(?,?,?,?,?,?,?)",
            (body.creator_name, body.contact_channel, body.clip_url, body.status, msg, body.notes, now),
        )
    export_to_state_file()
    return {"ok": True}


@app.put("/api/licenses/{lid}")
def update_license(lid: int, body: LicenseIn, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute(
            "UPDATE licenses SET creator_name=?, contact_channel=?, clip_url=?, status=?, notes=? WHERE id=?",
            (body.creator_name, body.contact_channel, body.clip_url, body.status, body.notes, lid),
        )
    export_to_state_file()
    return {"ok": True}


@app.delete("/api/licenses/{lid}")
def delete_license(lid: int, user: str = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM licenses WHERE id=?", (lid,))
    export_to_state_file()
    return {"ok": True}


# ---------------- MÓDULOS DE TRANSFORMACIÓN ----------------
@app.get("/api/modules")
def get_modules(user: str = Depends(get_current_user)):
    cfg = get_settings(user)
    modules = cfg.get("modules") if isinstance(cfg, dict) else None
    enabled = modules.get("enabled", []) if isinstance(modules, dict) else []
    order_index = {mid: idx for idx, mid in enumerate(enabled)}
    items = list_modules(MODULES_DIR, enabled)
    items.sort(key=lambda m: (0, order_index[m["id"]]) if m["id"] in order_index else (1, m["id"]))
    return items


@app.post("/api/modules/upload")
async def upload_module(request: Request, user: str = Depends(get_current_user)):
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Content-Length inválido.") from exc
    if length > MAX_ARCHIVE_BYTES:
        raise HTTPException(status_code=413, detail="El ZIP no puede superar 50 MB.")
    if "zip" not in request.headers.get("content-type", "").lower():
        raise HTTPException(status_code=415, detail="Envía el módulo como application/zip.")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_ARCHIVE_BYTES:
            raise HTTPException(status_code=413, detail="El ZIP no puede superar 50 MB.")
        raw.extend(chunk)
    with _kaggle_operation():
        try:
            manifest = install_module_archive(bytes(raw), MODULES_DIR)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "module": manifest}


@app.put("/api/modules")
def set_enabled_modules(body: dict[str, Any], user: str = Depends(get_current_user)):
    enabled = body.get("enabled", [])
    if not isinstance(enabled, list) or any(not isinstance(item, str) or not MODULE_ID.fullmatch(item) for item in enabled):
        raise HTTPException(status_code=422, detail="enabled debe ser una lista de IDs de módulo válidos.")
    with STATE_LOCK:
        installed = {item["id"] for item in list_modules(MODULES_DIR)}
        if not set(enabled).issubset(installed):
            raise HTTPException(status_code=400, detail="Solo se pueden activar módulos ya instalados.")
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
            cfg = json.loads(row["value_json"]) if row else {}
            cfg["modules"] = {"enabled": list(dict.fromkeys(enabled))}
            conn.execute("UPDATE settings SET value_json=? WHERE key='factory_config'", (json.dumps(cfg),))
        export_to_state_file()
        return {"ok": True, "enabled": cfg["modules"]["enabled"]}


@app.delete("/api/modules/{module_id}")
def delete_module(module_id: str, user: str = Depends(get_current_user)):
    if not MODULE_ID.fullmatch(module_id):
        raise HTTPException(status_code=400, detail="ID de m\u00f3dulo inv\u00e1lido.")
    with _kaggle_operation(), STATE_LOCK:
        target = MODULES_DIR / module_id
        if not target.is_dir():
            raise HTTPException(status_code=404, detail="M\u00f3dulo no encontrado.")
        shutil.rmtree(target)
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
            cfg = json.loads(row["value_json"]) if row else {}
            modules = cfg.get("modules") if isinstance(cfg, dict) else None
            modules = modules if isinstance(modules, dict) else {}
            enabled = modules.get("enabled", [])
            cfg["modules"] = {**modules, "enabled": [item for item in enabled if item != module_id] if isinstance(enabled, list) else []}
            conn.execute("UPDATE settings SET value_json=? WHERE key='factory_config'", (json.dumps(cfg),))
        export_to_state_file()
        return {"ok": True}


@app.post("/api/modules/test")
def test_module(body: ModuleTestIn, user: str = Depends(get_current_user)):
    if not MODULE_ID.fullmatch(body.module_id) or body.module_id not in {m["id"] for m in list_modules(MODULES_DIR)}:
        raise HTTPException(status_code=404, detail="Módulo no instalado.")
    outputs_dir = RUN_WORK_DIR / "outputs"
    if not any(outputs_dir.glob("long_*.mp4")) or not any(outputs_dir.glob("short_*.mp4")):
        raise HTTPException(status_code=409, detail="Primero renderiza un horizontal y un Short para usarlos como muestra de prueba.")
    with RUN_LOCK:
        if RUN_STATE.get("status") == "running":
            raise HTTPException(status_code=409, detail="Ya hay una ejecución en curso.")
        run_id = uuid4().hex
        state = export_to_state_file()
        state.setdefault("config", {}).setdefault("modules", {})["enabled"] = [body.module_id]
        state_path = RUN_WORK_DIR / f"state_{run_id}.json"
        RUN_WORK_DIR.mkdir(parents=True, exist_ok=True)
        save_state(state_path, state)
        started_at = datetime.now(timezone.utc).isoformat()
        RUN_STATE.clear()
        RUN_STATE.update({
            "run_id": run_id, "query": f"Prueba módulo: {body.module_id}", "mode": "module_test",
            "status": "running", "phase": "starting", "message": "Preparando prueba de módulo en Kaggle",
            "percent": 1, "upload_percent": None, "outputs": [], "started_at": started_at,
        })
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO run_history(run_id,query,mode,status,phase,message,percent,outputs_json,started_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (run_id, RUN_STATE["query"], "module_test", "running", "starting", RUN_STATE["message"], 1, "[]", started_at),
            )
        threading.Thread(target=_run_now_worker, args=(run_id, state_path), daemon=True).start()
    return {"run_id": run_id, "status": "running", "module_id": body.module_id}


# ---------------- CONFIGURACIÓN & KAGGLE SYNC ----------------
@app.get("/api/settings")
def get_settings(user: str = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
    return json.loads(row["value_json"]) if row else {}


def _merge_config_section(name: str, incoming: Any, current: dict[str, Any], schema: type) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise HTTPException(status_code=422, detail=f"{name} debe ser un objeto.")
    defaults = DEFAULT_STATE["config"][name]
    existing = current.get(name)
    if not isinstance(existing, dict):
        existing = defaults
    values = {**asdict(schema()), **defaults, **existing, **incoming}
    hints = get_type_hints(schema)
    for key, value in values.items():
        expected = hints.get(key)
        finite_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if finite_number:
            try:
                finite_number = math.isfinite(value)
            except OverflowError:
                finite_number = False
        valid = (
            isinstance(value, bool) if expected is bool else
            isinstance(value, int) and not isinstance(value, bool) if expected is int else
            finite_number if expected is float else
            isinstance(value, str) if expected is str else
            expected is not None and isinstance(value, expected)
        )
        if not valid:
            raise HTTPException(status_code=422, detail=f"{name}.{key} tiene un tipo inválido.")
    try:
        schema(**values)
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=f"Configuración inválida en {name}.") from exc
    return values


@app.put("/api/settings")
def put_settings(cfg: dict[str, Any], user: str = Depends(get_current_user)):
    with STATE_LOCK:
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
        current = json.loads(row["value_json"]) if row else deepcopy(DEFAULT_STATE["config"])
        if not isinstance(current, dict):
            current = deepcopy(DEFAULT_STATE["config"])
        updates = cfg
        cfg = {**current, **updates}
        schemas = {
            "output": OutputProfileConfig,
            "seam_carving": SeamCarvingConfig,
            "shuffle": ShuffleConfig,
            "boomerang": BoomerangConfig,
        }
        for name, schema in schemas.items():
            cfg[name] = _merge_config_section(name, updates.get(name, {}), current, schema)
        defaults = DEFAULT_STATE["config"]["modules"]
        current_modules = current.get("modules")
        if not isinstance(current_modules, dict):
            current_modules = defaults
        incoming_modules = updates.get("modules", {})
        if not isinstance(incoming_modules, dict):
            raise HTTPException(status_code=422, detail="modules debe ser un objeto.")
        modules = {**defaults, **current_modules, **incoming_modules}
        enabled = modules.get("enabled", [])
        if not isinstance(enabled, list) or any(not isinstance(item, str) or not MODULE_ID.fullmatch(item) for item in enabled):
            raise HTTPException(status_code=422, detail="modules.enabled debe ser una lista de IDs válidos.")
        installed = {item["id"] for item in list_modules(MODULES_DIR)}
        if not set(enabled).issubset(installed):
            raise HTTPException(status_code=400, detail="Solo se pueden activar módulos ya instalados.")
        cfg["modules"] = {**modules, "enabled": list(dict.fromkeys(enabled))}
        output = cfg["output"]
        if output.get("processing_mode", "fast") not in {"fast", "stable"}:
            raise HTTPException(status_code=422, detail="processing_mode debe ser 'fast' o 'stable'.")
        dimensions = ("long_width", "long_height", "short_width", "short_height")
        if any(output[key] <= 0 or output[key] % 2 for key in dimensions):
            raise HTTPException(status_code=422, detail="Las dimensiones de salida deben ser pares positivos.")
        if output["long_fps"] <= 0 or output["short_fps"] <= 0:
            raise HTTPException(status_code=422, detail="Los FPS de salida deben ser positivos.")
        if output["long_min_seconds"] < 10 or output["long_max_seconds"] < output["long_min_seconds"]:
            raise HTTPException(status_code=422, detail="Rango de duración inválido para el video horizontal (mínimo 10 s).")
        if output["short_min_seconds"] < 5 or output["short_max_seconds"] < output["short_min_seconds"]:
            raise HTTPException(status_code=422, detail="Rango de duración inválido para el Short (mínimo 5 s).")
        if output["short_max_seconds"] > 59:
            raise HTTPException(status_code=422, detail="Un Short debe durar menos de 60 segundos (máximo 59 s).")
        output["short_target_seconds"] = max(output["short_min_seconds"], min(output["short_max_seconds"], int(output.get("short_target_seconds", output["short_max_seconds"]))))
        output["short_hard_max_seconds"] = max(output["short_max_seconds"], int(output.get("short_hard_max_seconds", 59)))
        if not 0 <= output["long_publish_hour_utc"] <= 23 or output["short_offset_minutes"] < 0:
            raise HTTPException(status_code=422, detail="Horario de publicación fuera de rango.")
        if output["max_uploads_per_24h"] < 2:
            raise HTTPException(status_code=422, detail="max_uploads_per_24h debe ser al menos 2.")
        seam = cfg["seam_carving"]
        if seam["mode"] not in {"seam_carving_gpu", "discrete_dp"}:
            raise HTTPException(status_code=422, detail="seam_carving.mode no es válido.")
        if seam["axis"] not in {"both", "vert", "horiz"}:
            raise HTTPException(status_code=422, detail="seam_carving.axis no es válido.")
        if seam["polarity"] not in {"beats", "silence"} or seam["response"] not in {"liquid", "strobe"}:
            raise HTTPException(status_code=422, detail="Parámetros de respuesta de seam carving no válidos.")
        if isinstance(seam["strength"], bool) or not 0.5 <= float(seam["strength"]) <= 4.0:
            raise HTTPException(status_code=422, detail="La potencia de seam carving debe estar entre 50% y 400%.")
        if seam["proxy_width"] < 16 or not 0 <= seam["temporal_alpha"] <= 1 or seam["face_protect_weight"] < 0:
            raise HTTPException(status_code=422, detail="Parámetros numéricos de seam carving fuera de rango.")
        shuffle = cfg["shuffle"]
        if shuffle["neighborhood"] < 1 or not 0 <= shuffle["normal_chance_pct"] <= 100:
            raise HTTPException(status_code=422, detail="Parámetros de shuffle fuera de rango.")
        if shuffle["normal_min_sec"] <= 0 or shuffle["normal_max_sec"] < shuffle["normal_min_sec"]:
            raise HTTPException(status_code=422, detail="Rango de duración inválido para shuffle.")
        boomerang = cfg["boomerang"]
        if not 0 <= boomerang["locura"] <= 100 or not 0 <= boomerang["apply_probability"] <= 1:
            raise HTTPException(status_code=422, detail="Parámetros de boomerang fuera de rango.")
        cfg["seam_carving"]["temporal_alpha"] = 0.72 if output.get("processing_mode", "fast") == "stable" else 0.0
        try:
            config_json = json.dumps(cfg, allow_nan=False)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="La configuración solo admite números finitos.") from exc
        with get_conn() as conn:
            conn.execute("UPDATE settings SET value_json=? WHERE key='factory_config'", (config_json,))
        export_to_state_file()
    synced = False
    if bool((cfg.get("schedule") or {}).get("enabled")):
        try:
            synced = _sync_state_to_kaggle_if_configured("Update scheduled video settings")
        except Exception as exc:
            logger.warning("No se pudo sincronizar la configuración de turnos a Kaggle: %s", exc)
    return {"ok": True, "synced_to_kaggle": synced}


@app.post("/api/kaggle/push")
def kaggle_push(user: str = Depends(get_current_user)):
    with _kaggle_operation():
        slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
        if not slug:
            raise HTTPException(status_code=400, detail="Falta KAGGLE_STATE_DATASET en .env")
        export_to_state_file()
        push_bundle_to_kaggle_dataset(
            dataset_slug=slug,
            state_file=STATE_PATH,
            engine_dir=ROOT_DIR / "engine",
            staging_dir=ROOT_DIR / "work" / "kaggle_staging",
            worker_dir=ROOT_DIR / "kaggle_worker",
        )
        return {"ok": True, "message": "Estado y motor sincronizados al Dataset Privado de Kaggle."}


@app.post("/api/kaggle/pull")
def kaggle_pull(user: str = Depends(get_current_user)):
    with _kaggle_operation():
        slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
        if not slug:
            raise HTTPException(status_code=400, detail="Falta KAGGLE_STATE_DATASET en .env")
        st_file = pull_state_from_kaggle_dataset(slug, ROOT_DIR / "work" / "kaggle_pull")
        import_from_state_file(st_file)
        return {"ok": True, "message": "Estado descargado e importado desde Kaggle."}


@app.post("/api/kaggle/run-kernel")
def kaggle_run_kernel(user: str = Depends(get_current_user)):
    with _kaggle_operation():
        kernel_dir = ROOT_DIR / "kaggle_worker"
        try:
            res = _kaggle_cli("kernels", "push", "-p", str(kernel_dir), timeout_seconds=600)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "stdout": res.stdout}


def _verify_kaggle_token_http(token: str) -> tuple[bool, int, str]:
    import requests as _req
    tok = token.strip()
    if not tok:
        return False, 0, "Token vacío."
    slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
    url = f"https://www.kaggle.com/api/v1/datasets/view/{slug}" if slug else "https://www.kaggle.com/api/v1/datasets/list?group=my"
    try:
        r = _req.get(url, headers={"Authorization": f"Bearer {tok}"}, timeout=10)
        if r.status_code == 200:
            return True, 200, "Token válido y con acceso al dataset privado."
        return False, r.status_code, f"Kaggle respondió HTTP {r.status_code} (token vencido o sin permisos)."
    except Exception as exc:
        return False, 0, f"No se pudo conectar a Kaggle: {exc}"


@app.get("/api/kaggle/token-status")
def kaggle_token_status(user: str = Depends(get_current_user)):
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        acc = Path.home() / ".kaggle" / "access_token"
        if acc.is_file():
            tok = acc.read_text(encoding="utf-8").strip()
    ok, code, msg = _verify_kaggle_token_http(tok)
    return {"valid": ok, "status_code": code, "message": msg, "prefix": (tok[:8] + "…") if tok else ""}


@app.post("/api/kaggle/token")
def save_kaggle_token(body: KaggleTokenIn, user: str = Depends(get_current_user)):
    tok = body.token.strip()
    if not tok or len(tok) < 12 or any(ch.isspace() for ch in tok):
        raise HTTPException(status_code=422, detail="Pega un token válido (sin espacios, ej: KGAT_...).")
    ok, code, msg = _verify_kaggle_token_http(tok)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    kdir = Path.home() / ".kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "access_token").write_text(tok, encoding="utf-8")
    env_path = ROOT_DIR / ".env"
    txt = env_path.read_text(encoding="utf-8") if env_path.is_file() else ""
    if re.search(r"^KAGGLE_API_TOKEN=", txt, re.M):
        txt = re.sub(r"^KAGGLE_API_TOKEN=.*$", f"KAGGLE_API_TOKEN={tok}", txt, flags=re.M)
    else:
        txt = txt.rstrip() + f"\nKAGGLE_API_TOKEN={tok}\n"
    env_path.write_text(txt, encoding="utf-8")
    os.environ["KAGGLE_API_TOKEN"] = tok
    with LIVE_CACHE_LOCK:
        LIVE_CACHE["kaggle"] = {"ts": 0.0, "data": None}
    return {"ok": True, "valid": True, "status_code": code, "message": "Token verificado y guardado en .env y ~/.kaggle/access_token."}


def _comfy_discovery_topic(cfg: dict[str, Any]) -> str:
    comfy = cfg.get("comfyui") if isinstance(cfg.get("comfyui"), dict) else {}
    explicit = str(comfy.get("discovery_topic") or "").strip()
    if explicit:
        return explicit
    sched = cfg.get("schedule") if isinstance(cfg.get("schedule"), dict) else {}
    base = str(sched.get("telemetry_topic") or "").strip()
    return f"{base}-comfy" if base else "vsf-comfy-tunnel"


def _probe_comfy_url(url: str) -> tuple[bool, str, bool]:
    if not url:
        return False, "", False
    try:
        import requests as _req
        r = _req.get(f"{url.rstrip('/')}/system_stats", timeout=4)
        if r.status_code == 200:
            devs = (r.json().get("devices") or [])
            if devs:
                dev_name = str(devs[0].get("name") or devs[0].get("type") or "")
                gpu_ok = str(devs[0].get("type") or "").lower() == "cuda"
                return True, dev_name, gpu_ok
            return True, "", False
    except Exception:
        pass
    return False, "", False


def _save_comfy_url_db(url: str) -> None:
    with get_conn() as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key='factory_config'").fetchone()
        cfg = json.loads(row["value_json"]) if row else {}
        comfy = cfg.get("comfyui") if isinstance(cfg.get("comfyui"), dict) else {}
        comfy["url"] = url.strip().rstrip("/")
        cfg["comfyui"] = comfy
        conn.execute("INSERT OR REPLACE INTO settings(key, value_json) VALUES('factory_config', ?)", (json.dumps(cfg),))
    export_to_state_file()


def _discover_comfy_url(topic: str) -> str:
    try:
        import requests as _req
        resp = _req.get(f"https://ntfy.sh/{topic}/json?poll=1&since=24h", timeout=5)
        if resp.status_code != 200 or not resp.text.strip():
            return ""
        candidates: list[str] = []
        for line in resp.text.splitlines():
            line = line.strip()
            if not line:
                continue
            outer = json.loads(line)
            if outer.get("event") != "message":
                continue
            msg = str(outer.get("message") or "").strip()
            try:
                data = json.loads(msg)
                cand = str(data.get("url") or "").strip().rstrip("/")
            except Exception:
                cand = msg.rstrip("/")
            if cand.startswith(("https://", "http://")):
                candidates.append(cand)
        for cand in reversed(candidates):
            ok, _, _ = _probe_comfy_url(cand)
            if ok:
                return cand
    except Exception:
        pass
    return ""


@app.get("/api/comfyui/config")
def get_comfyui_config(user: str = Depends(get_current_user), auto_discover: bool = True):
    cfg = get_settings(user)
    url = str((cfg.get("comfyui") or {}).get("url") or "").strip()
    topic = _comfy_discovery_topic(cfg)
    reachable, device_name, gpu_active = _probe_comfy_url(url)
    discovered = False
    if not reachable and auto_discover:
        found = _discover_comfy_url(topic)
        if found:
            url = found
            _save_comfy_url_db(url)
            reachable, device_name, gpu_active = _probe_comfy_url(url)
            discovered = reachable
    return {
        "url": url,
        "reachable": reachable,
        "device": device_name,
        "gpu_active": gpu_active,
        "discovery_topic": topic,
        "auto_discovered": discovered,
    }


@app.post("/api/comfyui/discover")
def discover_comfyui_tunnel(user: str = Depends(get_current_user)):
    cfg = get_settings(user)
    topic = _comfy_discovery_topic(cfg)
    found = _discover_comfy_url(topic)
    if found:
        _save_comfy_url_db(found)
        reachable, device_name, gpu_active = _probe_comfy_url(found)
        return {
            "found": True,
            "url": found,
            "reachable": reachable,
            "device": device_name,
            "gpu_active": gpu_active,
            "discovery_topic": topic,
        }
    return {"found": False, "url": "", "reachable": False, "device": "", "gpu_active": False, "discovery_topic": topic}


@app.put("/api/comfyui/config")
def put_comfyui_config(body: ComfyUrlIn, user: str = Depends(get_current_user)):
    url = body.url.strip().rstrip("/")
    if url and not re.match(r"^https?://", url):
        raise HTTPException(status_code=422, detail="La URL de ComfyUI debe comenzar con https:// o http://")
    _save_comfy_url_db(url)
    return get_comfyui_config(user, auto_discover=False)


@app.get("/api/youtube/search")
def youtube_live_search(q: str, horizontal_only: bool = False, user: str = Depends(get_current_user)):
    query = " ".join(str(q or "").split())[:200]
    if not query:
        return {"items": []}
    try:
        youtube = load_youtube_service(token_path=ROOT_DIR / "token.json")
        items = search_youtube_candidates(
            youtube,
            query,
            region=os.environ.get("YT_CHANNEL_REGION", "CL"),
            horizontal_only=horizontal_only,
            minimum_seconds=5,
        )
        return {"items": items[:12]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error buscando en YouTube: {exc}") from exc
