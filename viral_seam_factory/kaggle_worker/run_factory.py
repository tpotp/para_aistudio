from __future__ import annotations

import json
import logging
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("kaggle_worker")
CURRENT_RUN_ID = ""


def configure_compute(processing_mode: str) -> str:
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if processing_mode == "stable":
        cv_threads = ffmpeg_threads = 1
    else:
        cv_threads = max(1, (cpu_count + 1) // 2)
        ffmpeg_threads = max(1, cpu_count - cv_threads)
    os.environ["FACTORY_FFMPEG_THREADS"] = str(ffmpeg_threads)
    os.environ["OMP_NUM_THREADS"] = str(cv_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cv_threads)
    os.environ["MKL_NUM_THREADS"] = str(cv_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(cv_threads)

    import cv2
    cv2.setNumThreads(cv_threads)
    gpu_desc = f"CPU ({cpu_count} núcleos)"
    try:
        import torch
        torch.set_num_threads(cv_threads)
        cuda = torch.cuda.is_available() and processing_mode != "stable"
        if cuda:
            gpu_desc = f"GPU CUDA: {torch.cuda.get_device_name(0)}"
    except ImportError:
        cuda = False

    logger.info(
        "Recursos Kaggle (%s): %d CPU disponibles; OpenCV/Torch=%d hilos; FFmpeg=%d hilos; %s",
        processing_mode, cpu_count, cv_threads, ffmpeg_threads, gpu_desc,
    )
    return gpu_desc


def get_secret(name: str) -> str:
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret(name)
        if val:
            return val
    except Exception as exc:
        logger.warning("No se pudo leer Kaggle Secret %s (%s)", name, type(exc).__name__)
    return os.environ.get(name, "")


def ensure_system_deps() -> None:
    import importlib.util

    # Skip apt-get completely if ffmpeg, unzip, and curl are already in the Kaggle image.
    packages = [cmd for cmd in ("ffmpeg", "unzip", "curl") if not shutil.which(cmd)]
    if packages:
        logger.info("Instalando paquetes faltantes: %s", ", ".join(packages))
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", *packages], check=True)

    persist_site = Path("/tmp/vsf_py_deps")
    persist_site.mkdir(parents=True, exist_ok=True)
    if str(persist_site) not in sys.path:
        sys.path.insert(0, str(persist_site))
    existing_pp = os.environ.get("PYTHONPATH", "")
    if str(persist_site) not in existing_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{persist_site}{os.pathsep}{existing_pp}" if existing_pp else str(persist_site)

    required_pkgs = {
        "yt_dlp": "yt-dlp[default]",
        "edge_tts": "edge-tts",
        "gtts": "gTTS",
        "kaggle": "kaggle",
        "googleapiclient": "google-api-python-client",
        "google_auth_oauthlib": "google-auth-oauthlib",
        "google_auth_httplib2": "google-auth-httplib2",
    }
    missing = [pip_name for mod_name, pip_name in required_pkgs.items() if importlib.util.find_spec(mod_name) is None]
    if missing:
        persist_site.mkdir(parents=True, exist_ok=True)
        if str(persist_site) not in sys.path:
            sys.path.insert(0, str(persist_site))
        logger.info("Instalando dependencias Python en %s: %s", persist_site, ", ".join(missing))
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--target", str(persist_site), *missing],
            check=True,
        )

    deno_bin = Path("/tmp/.deno/bin")
    if deno_bin.is_dir():
        os.environ["PATH"] = str(deno_bin) + os.pathsep + os.environ.get("PATH", "")
    if not shutil.which("deno"):
        deno_root = Path("/tmp/.deno")
        deno_env = {**os.environ, "DENO_INSTALL": str(deno_root)}
        subprocess.run(
            ["bash", "-o", "pipefail", "-c", "curl -fsSL https://deno.land/install.sh | sh"],
            env=deno_env, check=True,
        )
        os.environ["PATH"] = str(deno_root / "bin") + os.pathsep + os.environ.get("PATH", "")


def find_state_dataset(input_root: Path = Path("/kaggle/input")) -> Path:
    """Find the mounted state dataset across Kaggle's namespaced input layout."""
    state_files = [
        path for path in input_root.rglob("factory_state.json")
        if (path.parent / "engine" / "pipeline.py").is_file()
    ]
    if len(state_files) != 1:
        found = [str(path) for path in state_files]
        raise RuntimeError(
            "Se esperaba exactamente un Dataset Privado con factory_state.json y "
            f"engine/pipeline.py bajo {input_root}; encontrados: {found}"
        )
    return state_files[0].parent


def write_error_result(result_dir: Path, run_id: str, exc: Exception, state_file: Path | None = None) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    result = {"status": "error", "run_id": run_id, "errors": [{"error": str(exc)[-1000:]}]}
    (result_dir / "worker_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if state_file and state_file.is_file():
        shutil.copy2(state_file, result_dir / "factory_state.json")


def recover_error_run_id(current_run_id: str, state_file: Path | None) -> str:
    if current_run_id or not state_file or not state_file.is_file():
        return current_run_id
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        request = state.get("run_request", {}) if isinstance(state, dict) else {}
        return str(request.get("run_id", "")) if isinstance(request, dict) else ""
    except (OSError, ValueError, TypeError):
        return ""


def _run_worker() -> None:
    global CURRENT_RUN_ID
    CURRENT_RUN_ID = ""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    # Kaggle monta datasets como /kaggle/input/datasets/<owner>/<slug>/.
    ds_dir = find_state_dataset()

    work_dir = Path("/kaggle/temp/factory_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    result_dir = Path("/kaggle/working/factory_result")
    result_dir.mkdir(parents=True, exist_ok=True)
    for previous in result_dir.iterdir():
        if previous.is_dir():
            shutil.rmtree(previous)
        else:
            previous.unlink()
    state_work = work_dir / "factory_state.json"
    shutil.copy2(ds_dir / "factory_state.json", state_work)

    state = json.loads(state_work.read_text(encoding="utf-8"))
    request = state.pop("run_request", {})
    run_id = str(request.get("run_id", ""))
    CURRENT_RUN_ID = run_id
    engine_src = ds_dir / "engine"
    sys.path.insert(0, str(ds_dir))
    sys.path.insert(0, str(ds_dir / "kaggle_worker"))
    from engine.live_telemetry import LiveTelemetryReporter
    from engine.pipeline import clip_hash, run_daily_factory

    sched_topic = str((state.get("config") or {}).get("schedule", {}).get("telemetry_topic") or "").strip()
    telemetry_topic = str(request.get("telemetry_topic") or sched_topic or "").strip()
    reporter = LiveTelemetryReporter(
        topic=telemetry_topic,
        run_id=run_id or f"auto_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        mode="manual" if run_id else "scheduled",
    )
    if run_id:
        logger.info("Run ID Kaggle: %s", run_id)
        logger.info("Campaña 2% [starting]: Worker iniciado en Kaggle; verificando dependencias...")
        reporter.update(phase="starting", percent=3, message="Verificando dependencias en Kaggle...", urgent=True)
    else:
        logger.info("Worker Kaggle iniciado en modo programado (Schedule)")
        reporter.update(phase="starting", percent=3, message="Turno programado iniciado en Kaggle...", urgent=True)

    try:
        ensure_system_deps()

        k_user = get_secret("KAGGLE_USERNAME")
        k_api_token = get_secret("KAGGLE_API_TOKEN")
        k_key = get_secret("KAGGLE_KEY")  # Legacy credential fallback.
        if k_api_token:
            os.environ["KAGGLE_API_TOKEN"] = k_api_token
        elif k_user and k_key:
            k_dir = Path.home() / ".kaggle"
            k_dir.mkdir(parents=True, exist_ok=True)
            k_json = k_dir / "kaggle.json"
            k_json.write_text(json.dumps({"username": k_user, "key": k_key}), encoding="utf-8")
            os.chmod(k_json, 0o600)

        yt_secret = get_secret("YOUTUBE_TOKEN_JSON")
        if not yt_secret and (ds_dir / "token.json").is_file():
            yt_secret = (ds_dir / "token.json").read_text(encoding="utf-8")
            logger.info("Usando token.json del Dataset Privado de Kaggle.")
        os.environ["YOUTUBE_TOKEN_JSON"] = yt_secret

        gpu_desc = configure_compute(state.get("config", {}).get("output", {}).get("processing_mode", "fast"))
        reporter.update(phase="starting", percent=5, message=f"Entorno listo ({gpu_desc})", gpu_info=gpu_desc, urgent=True)

        module_source = ds_dir / "modules"
        module_dir = work_dir / "modules"
        shutil.rmtree(module_dir, ignore_errors=True)
        if module_source.is_dir():
            shutil.copytree(module_source, module_dir)
            for script in module_dir.rglob("*.sh"):
                script.chmod(0o700)
                script.write_bytes(script.read_bytes().removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n").replace(b"\r", b"\n"))

        staged_cache = ds_dir / "clips_cache"
        if staged_cache.is_dir():
            dst_cache = work_dir / "clips_cache"
            dst_cache.mkdir(parents=True, exist_ok=True)
            for item in staged_cache.iterdir():
                if item.is_file():
                    shutil.copy2(item, dst_cache / item.name)
        if (ds_dir / "cookies.txt").is_file():
            shutil.copy2(ds_dir / "cookies.txt", work_dir / "cookies.txt")

        if request.get("module_preview_only"):
            from engine.module_runner import ModuleRunner

            inputs = ds_dir / "module_test_inputs"
            runner = ModuleRunner(module_dir, state.get("config", {}), report=lambda m: reporter.update(phase="module", percent=50, message=m))
            for variant, filename in (("horizontal", "long.mp4"), ("vertical", "short.mp4")):
                source = inputs / filename
                if not source.is_file():
                    raise RuntimeError(f"Falta el preview de prueba: {source}")
                output = result_dir / f"{variant}_module_preview.mp4"
                shutil.copy2(source, output)
                runner.apply(output, variant)
            summary = {"status": "ok", "module_preview_only": True, "run_id": run_id}
            (result_dir / "worker_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            shutil.copy2(state_work, result_dir / "factory_state.json")
            reporter.update(status="complete", phase="complete", percent=100, message="Prueba de módulo lista", urgent=True)
            return
        if request.get("private_trend_campaign"):
            from engine.campaign import run_private_trend_campaign

            def on_camp(phase: str, message: str, percent: float) -> None:
                logger.info("Campaña %.0f%% [%s]: %s", percent, phase, message)
                reporter.update(phase=phase, percent=percent, message=message)

            summary = run_private_trend_campaign(
                state_path=state_work,
                work_dir=work_dir,
                run_id=run_id,
                pair_count=int(request.get("campaign_pair_count", 2)),
                expected_channel_id=str(request.get("expected_channel_id", "")),
                upload_ceiling_24h=int(request.get("campaign_upload_ceiling_24h", 8)),
                progress=on_camp,
                module_dir=module_dir,
            )
            summary["run_id"] = run_id
            (result_dir / "worker_result.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
            )
            shutil.copy2(state_work, result_dir / "factory_state.json")
            reporter.update(status="complete", phase="complete", percent=100, message="Campaña privada completada", urgent=True)
            return
        if request.get("expected_channel_id"):
            os.environ["YT_EXPECTED_CHANNEL_ID"] = request["expected_channel_id"]
        if request.get("original_pilot") == "gato-auditor":
            from pilot_story import create_pilot

            source, title, hook = create_pilot(work_dir / "pilot_source")
            pilot_clip = next((clip for clip in state.get("clips", []) if str(clip.get("source_url", "")).startswith("original-pilot:")), None)
            if not pilot_clip:
                raise RuntimeError("El trabajo original llegó sin clip en la biblioteca.")
            pilot_clip.update({
                "clip_hash": clip_hash(str(source)),
                "title": title,
                "source_url": str(source),
                "category": "Historia animada original",
                "narration": "El caso de la vienesa desaparecida: una investigación felina con un giro inesperado.",
                "short_hook": hook,
                "status": "approved",
                "license_status": "owned_or_cc",
            })
            state["clips"] = [pilot_clip]
            state_work.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

        long_sec_override = int(request["long_seconds"]) if request.get("long_seconds") else None
        short_sec_override = int(request["short_seconds"]) if request.get("short_seconds") else None
        req_start_sec = float(request["start_seconds"]) if request.get("start_seconds") is not None else None
        req_end_sec = float(request["end_seconds"]) if request.get("end_seconds") is not None else None
        if req_start_sec is not None and req_end_sec is not None and req_end_sec > req_start_sec:
            long_sec_override = max(5, int(round(req_end_sec - req_start_sec)))
        requested_hashes = list(dict.fromkeys(str(value) for value in request.get("clip_hashes", [])))
        search_query = str(request.get("search_query") or "").strip()
        selected_video_url = str(request.get("selected_video_url") or "").strip()
        if selected_video_url and not requested_hashes and request.get("original_pilot") != "gato-auditor":
            src_title = str(request.get("selected_video_title") or selected_video_url)
            chash = clip_hash(selected_video_url)
            src_start = max(0.0, req_start_sec or 0.0)
            win_sec = long_sec_override or 60
            chosen_clip = {
                "clip_hash": chash, "title": src_title, "source_url": selected_video_url,
                "category": search_query or "manual", "narration": f"Comentario original sobre {src_title}",
                "short_hook": src_title, "status": "approved",
                "license_status": "owned_or_cc", "source_license": str(request.get("selected_video_license") or ""),
                "source_channel_name": str(request.get("selected_video_channel") or ""),
                "duration": float(request.get("selected_video_duration") or win_sec),
                "source_start_seconds": src_start, "source_window_seconds": win_sec,
                "allow_vertical": True,
            }
            state["clips"] = [chosen_clip]
            requested_hashes = [chash]
            state_work.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        elif search_query and not requested_hashes and request.get("original_pilot") != "gato-auditor":
            from engine.discovery import search_youtube_candidates
            from engine.youtube_client import get_channel_history, load_youtube_service

            logger.info("Campaña 6%% [search]: Buscando videos horizontales en YouTube: %s", search_query)
            reporter.update(phase="search", percent=6, message=f"Buscando videos horizontales para '{search_query}'...", urgent=True)
            youtube = load_youtube_service()
            used_hashes = set(get_channel_history(youtube).get("used_hashes", set())) | {
                str(c.get("clip_hash") or clip_hash(str(c.get("source_url", ""))))
                for c in state.get("clips", []) if c.get("used_in_publication")
            }
            out_cfg = state.get("config", {}).get("output") or {}
            long_min_sec = long_sec_override or max(10, int(out_cfg.get("long_min_seconds", 180)))
            long_max_sec = long_sec_override or max(long_min_sec, int(out_cfg.get("long_max_seconds", 720)))
            candidates = [
                item for item in search_youtube_candidates(
                    youtube, search_query,
                    region=os.environ.get("YT_CHANNEL_REGION", "CL"),
                    horizontal_only=True,
                    minimum_seconds=max(185, long_min_sec),
                )
                if clip_hash(str(item["url"])) not in used_hashes
            ]
            if not candidates:
                summary = {"status": "no_candidates", "run_id": run_id, "message": f"No se encontraron videos horizontales nuevos para '{search_query}'."}
                (result_dir / "worker_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                shutil.copy2(state_work, result_dir / "factory_state.json")
                reporter.update(status="error", phase="error", percent=100, message=summary["message"], urgent=True)
                return
            selected = candidates[0]
            fallback_clips: list[dict[str, object]] = []
            slice_target = max(long_min_sec, short_sec_override or 30)
            for cand in candidates[:5]:
                chash = clip_hash(cand["url"])
                src_dur = max(slice_target, int(cand["duration_seconds"]))
                win_sec = min(src_dur, slice_target) if long_sec_override else random.randint(long_min_sec, min(long_max_sec, src_dur))
                src_start = random.randint(0, max(0, src_dur - win_sec))
                fallback_clips.append({
                    "clip_hash": chash, "title": cand["title"], "source_url": cand["url"],
                    "category": search_query, "narration": f"Comentario original sobre {cand['title']}",
                    "short_hook": f"Lo mejor de {search_query}", "status": "approved",
                    "license_status": "owned_or_cc", "source_license": cand["license"],
                    "source_channel_name": cand["channel_name"], "duration": cand["duration_seconds"],
                    "source_start_seconds": src_start, "source_window_seconds": win_sec,
                })
            logger.info(
                "Campaña 10%% [selected]: Video elegido: %s (%ss · %s) | %s",
                selected.get("title", "Video"), selected.get("duration_seconds", 0),
                selected.get("channel_name", ""), selected.get("url", ""),
            )
            reporter.update(
                phase="selected",
                percent=10,
                message=f"Video elegido: {selected.get('title', 'Video')} ({selected.get('duration_seconds', 0)}s)",
                selected_video={
                    "title": selected.get("title", ""),
                    "url": selected.get("url", ""),
                    "channel_name": selected.get("channel_name", ""),
                    "duration_seconds": selected.get("duration_seconds", 0),
                    "views_per_day": selected.get("views_per_day", 0),
                },
                urgent=True,
            )
            state["clips"] = fallback_clips
            requested_hashes = [str(c["clip_hash"]) for c in fallback_clips]
            state_work.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

        if not run_id and not request:
            schedule_enabled = bool((state.get("config") or {}).get("schedule", {}).get("enabled", False))
            if not schedule_enabled:
                logger.info("Calendario automático apagado desde el panel; Kaggle no procesa ni sube videos.")
                summary = {"status": "schedule_disabled", "run_id": "", "message": "Calendario automático apagado desde el panel."}
                (result_dir / "worker_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                shutil.copy2(state_work, result_dir / "factory_state.json")
                reporter.update(status="complete", phase="complete", percent=100, message=summary["message"], urgent=True)
                return
            from engine.discovery import search_youtube_candidates
            from engine.youtube_client import get_channel_history, load_youtube_service

            sched_cfg = (state.get("config") or {}).get("schedule") or {}
            long_target_seconds = max(10, min(3600, int(sched_cfg.get("long_seconds", 60) or 60)))
            short_target_seconds = max(5, min(59, int(sched_cfg.get("short_seconds", 30) or 30)))
            utc_offset_min = int(sched_cfg.get("utc_offset_minutes", -180) or 0)
            local_tz = timezone(timedelta(minutes=utc_offset_min))
            now_local = datetime.now(local_tz)
            today_str = now_local.date().isoformat()
            cal_entries = sorted(
                (e for e in state.get("search_calendar", []) if isinstance(e, dict) and str(e.get("search_date", "")) <= today_str),
                key=lambda e: str(e.get("search_date", "")),
            )
            fallback_query = str(cal_entries[-1]["query"]).strip() if cal_entries else ""
            runs_per_day = max(1, min(6, int(sched_cfg.get("runs_per_day", 1) or 1)))
            start_time = str(sched_cfg.get("start_time") or "10:00")
            try:
                base_h, base_m = (int(p) for p in start_time.split(":"))
            except Exception:
                base_h, base_m = 10, 0
            step_min = (24 * 60) // runs_per_day
            raw_slots = sched_cfg.get("slots") if isinstance(sched_cfg.get("slots"), list) else []
            planned_slots: list[dict[str, object]] = []
            for idx in range(runs_per_day):
                raw = raw_slots[idx] if idx < len(raw_slots) and isinstance(raw_slots[idx], dict) else {}
                q = str(raw.get("query", "")).strip() or fallback_query
                if not q:
                    continue
                total_min = (base_h * 60 + base_m + idx * step_min) % (24 * 60)
                target_local = now_local.replace(hour=total_min // 60, minute=total_min % 60, second=0, microsecond=0)
                target_utc = target_local.astimezone(timezone.utc)
                while target_utc <= datetime.now(timezone.utc) + timedelta(minutes=15):
                    target_utc += timedelta(days=1)
                mods = [str(m) for m in raw["modules"]] if isinstance(raw.get("modules"), list) else None
                planned_slots.append({"slot": idx + 1, "query": q, "modules": mods, "publish_at": target_utc})

            if not planned_slots:
                logger.info("No hay frases configuradas en los turnos ni en el calendario para %s.", today_str)
                summary = {"status": "no_calendar_query", "run_id": "", "message": f"Sin frases configuradas para {today_str}."}
                (result_dir / "worker_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                shutil.copy2(state_work, result_dir / "factory_state.json")
                reporter.update(status="error", phase="error", percent=100, message=summary["message"], urgent=True)
                return

            auto_run_id = f"auto_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            logger.info("Run ID Kaggle: %s", auto_run_id)
            logger.info("Campaña 5%% [starting]: Turno automático (%d/%d) iniciando en Kaggle", len(planned_slots), runs_per_day)
            reporter.update(phase="starting", percent=5, message=f"Iniciando {len(planned_slots)} turno(s) automáticos", urgent=True)

            youtube = load_youtube_service()
            used_hashes = set(get_channel_history(youtube).get("used_hashes", set())) | {
                str(c.get("clip_hash") or clip_hash(str(c.get("source_url", ""))))
                for c in state.get("clips", []) if c.get("used_in_publication")
            }
            long_min_sec = long_target_seconds
            dataset_slug = f"{k_user}/viral-factory-state" if k_user else ""
            slot_summaries: list[dict[str, object]] = []
            for slot in planned_slots:
                logger.info("Campaña 8%% [search]: Turno %s: buscando '%s'", slot["slot"], slot["query"])
                reporter.update(phase="search", percent=8, message=f"Turno {slot['slot']}: buscando '{slot['query']}'...", urgent=True)
                candidates = [
                    item for item in search_youtube_candidates(
                        youtube, str(slot["query"]),
                        region=os.environ.get("YT_CHANNEL_REGION", "CL"),
                        horizontal_only=True,
                        minimum_seconds=max(185, long_target_seconds),
                    )
                    if clip_hash(str(item["url"])) not in used_hashes
                ]
                if not candidates:
                    slot_summaries.append({"slot": slot["slot"], "query": slot["query"], "status": "no_candidates"})
                    continue
                selected = candidates[0]
                logger.info(
                    "Campaña 10%% [selected]: Video elegido: %s (%ss · %s) | %s",
                    selected.get("title", "Video"),
                    selected.get("duration_seconds", 0),
                    selected.get("channel_name", ""),
                    selected.get("url", ""),
                )
                reporter.update(
                    phase="selected",
                    percent=10,
                    message=f"Turno {slot['slot']}: {selected.get('title', 'Video')}",
                    selected_video={
                        "title": selected.get("title", ""),
                        "url": selected.get("url", ""),
                        "channel_name": selected.get("channel_name", ""),
                        "duration_seconds": selected.get("duration_seconds", 0),
                        "views_per_day": selected.get("views_per_day", 0),
                    },
                    urgent=True,
                )
                chash = clip_hash(selected["url"])
                used_hashes.add(chash)
                src_dur = max(long_min_sec, int(selected["duration_seconds"]))
                win_sec = long_target_seconds
                src_start = random.randint(0, max(0, src_dur - win_sec))
                auto_clip = {
                    "clip_hash": chash, "title": selected["title"], "source_url": selected["url"],
                    "category": str(slot["query"]), "narration": f"Comentario original sobre {selected['title']}",
                    "short_hook": f"El compilado más visto hoy de {slot['query']}", "status": "approved",
                    "license_status": "owned_or_cc", "source_license": selected["license"],
                    "source_channel_name": selected["channel_name"], "duration": selected["duration_seconds"],
                    "source_start_seconds": src_start, "source_window_seconds": win_sec,
                }
                cur_state = json.loads(state_work.read_text(encoding="utf-8"))
                cur_state["clips"] = [auto_clip]
                state_work.write_text(json.dumps(cur_state, indent=2, ensure_ascii=False), encoding="utf-8")

                def on_slot_progress(upd: dict, sn=slot["slot"]) -> None:
                    pct = float(upd.get("percent", 0))
                    ph = str(upd.get("phase", "running"))
                    msg = str(upd.get("message", ""))
                    logger.info("Turno %s · %.0f%% [%s]: %s", sn, pct, ph, msg)
                    reporter.update(
                        phase=ph, percent=pct, message=f"Turno {sn}: {msg}",
                        upload_percent=upd.get("upload_percent"), upload_type=upd.get("upload_type"),
                    )

                slot_res = run_daily_factory(
                    state_path=state_work,
                    work_dir=work_dir,
                    dataset_slug=dataset_slug or None,
                    engine_dir=engine_src,
                    dry_run=False,
                    force_horizontal=True,
                    publish_now=False,
                    publish_at_override=slot["publish_at"],  # type: ignore[arg-type]
                    worker_dir=ds_dir / "kaggle_worker",
                    module_dir=module_dir,
                    modules_override=slot["modules"],  # type: ignore[arg-type]
                    long_target_seconds=long_target_seconds,
                    short_target_seconds_override=short_target_seconds,
                    progress_callback=on_slot_progress,
                )
                slot_summaries.append({"slot": slot["slot"], "query": slot["query"], "publish_at": slot["publish_at"].isoformat(), "result": slot_res})

            summary = {"status": "ok", "autonomous_schedule": True, "slots": slot_summaries}
            (result_dir / "worker_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            shutil.copy2(state_work, result_dir / "factory_state.json")
            reporter.update(status="complete", phase="complete", percent=100, message="Turnos diarios completados", urgent=True)
            return

        if requested_hashes and request.get("original_pilot") != "gato-auditor":
            clips_by_hash = {
                str(clip.get("clip_hash") or clip_hash(str(clip.get("source_url", "")))): clip
                for clip in state.get("clips", [])
            }
            if any(value not in clips_by_hash for value in requested_hashes):
                raise RuntimeError("El Dataset Kaggle no contiene todos los clips seleccionados para esta ejecución.")
            selected_clips = [clips_by_hash[value] for value in requested_hashes]
            state["clips"] = selected_clips
            state_work.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

        dataset_slug = f"{k_user}/viral-factory-state" if k_user else ""
        raw_modules = request.get("modules")
        modules_override = [str(m) for m in raw_modules] if isinstance(raw_modules, list) else None

        def on_manual_progress(upd: dict) -> None:
            pct = float(upd.get("percent", 0))
            ph = str(upd.get("phase", "running"))
            msg = str(upd.get("message", ""))
            logger.info("Campaña %.0f%% [%s]: %s", pct, ph, msg)
            reporter.update(
                phase=ph, percent=pct, message=msg,
                upload_percent=upd.get("upload_percent"), upload_type=upd.get("upload_type"),
            )

        summary = run_daily_factory(
            state_path=state_work,
            work_dir=work_dir,
            dataset_slug=dataset_slug or None,
            engine_dir=engine_src,
            dry_run=bool(request.get("dry_run")),
            force_horizontal=bool(request.get("force_horizontal")),
            publish_now=bool(request.get("publish_now")),
            worker_dir=ds_dir / "kaggle_worker",
            module_dir=module_dir,
            privacy_override=str(request.get("privacy") or "") or None,
            modules_override=modules_override,
            long_target_seconds=long_sec_override,
            short_target_seconds_override=short_sec_override,
            horizontal_only_sources=not bool(selected_video_url),
            progress_callback=on_manual_progress,
        )
        summary["run_id"] = run_id
        logger.info("Resumen final Kaggle: %s", json.dumps(summary, indent=2))
        outputs_dir = (work_dir / "outputs").resolve()
        if bool(request.get("dry_run")):
            for kind in ("long", "short"):
                item = summary.get(kind)
                if not isinstance(item, dict):
                    continue
                for field in ("file", "thumb"):
                    value = item.get(field)
                    if not value:
                        continue
                    artifact = Path(value).resolve()
                    try:
                        artifact.relative_to(outputs_dir)
                    except ValueError as exc:
                        raise RuntimeError(f"Artefacto {kind}.{field} fuera del directorio de outputs") from exc
                    if not artifact.is_file():
                        if field == "file":
                            raise RuntimeError(f"Falta el video renderizado {kind}: {artifact}")
                        item[field] = None
                        continue
                    shutil.copy2(artifact, result_dir / artifact.name)
                    item[field] = artifact.name
        else:
            for kind in ("long", "short"):
                item = summary.get(kind)
                if isinstance(item, dict) and "file" in item:
                    item["file"] = ""

        (result_dir / "worker_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.copy2(state_work, result_dir / "factory_state.json")
        if summary.get("status") == "ok":
            reporter.update(status="complete", phase="complete", percent=100, message="Videos procesados y publicados desde Kaggle", urgent=True)
        else:
            err_msg = str(summary.get("status", "error"))
            if isinstance(summary.get("errors"), list) and summary["errors"]:
                first_err = str(summary["errors"][0].get("error") or "").strip()
                if first_err:
                    err_msg = f"{err_msg}: {first_err}"
            reporter.update(status="error", phase="error", percent=100, message=err_msg[:300], urgent=True)
    except Exception as exc:
        reporter.update(status="error", phase="error", percent=100, message=str(exc)[:300], urgent=True)
        raise
    finally:
        reporter.flush()


def main() -> None:
    try:
        _run_worker()
    except Exception as exc:
        logger.exception("Falló la corrida; se escribe un resultado diagnosticable")
        result_dir = Path("/kaggle/working/factory_result")
        state_work = Path("/kaggle/temp/factory_work/factory_state.json")
        if not CURRENT_RUN_ID:
            try:
                state_work = find_state_dataset() / "factory_state.json"
            except Exception:
                if not state_work.is_file():
                    state_work = None
        run_id = recover_error_run_id(CURRENT_RUN_ID, state_work)
        write_error_result(result_dir, run_id, exc, state_work)


if __name__ == "__main__":
    main()
