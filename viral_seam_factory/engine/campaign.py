from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import BoomerangConfig, OutputProfileConfig, SeamCarvingConfig, ShuffleConfig
from .discovery import fetch_google_trends_rss, search_youtube_candidates
from .effects import probe_video_info
from .module_runner import ModuleRunner
from .pipeline import clip_hash, download_approved_clip, render_clip_with_seam_carving, reorder_description_phrases
from .seam_carving import SeamCarvingEngine
from .state_sync import load_state, push_bundle_to_kaggle_dataset, save_state
from .thumbnailer import generate_viral_thumbnail
from .video_titles import make_sfw_title
from .youtube_client import count_uploads_last_24h, get_channel_history, load_youtube_service, upload_video_with_thumbnail

logger = logging.getLogger(__name__)


def _verify_private_upload(youtube: Any, video_id: str, timeout_seconds: int = 600) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        response = youtube.videos().list(
            part="status,processingDetails", id=video_id, maxResults=1,
        ).execute()
        items = response.get("items", [])
        if not items:
            raise RuntimeError(f"YouTube no devolvió el video recién subido {video_id}.")
        item = items[0]
        status = item.get("status", {})
        if status.get("privacyStatus") != "private":
            raise RuntimeError(f"El video {video_id} no quedó privado; se detiene la campaña.")
        if status.get("uploadStatus") in {"failed", "rejected", "deleted"}:
            raise RuntimeError(f"YouTube rechazó el video {video_id}: {status.get('uploadStatus')}.")
        processing = item.get("processingDetails", {}).get("processingStatus", "")
        if processing == "succeeded" or status.get("uploadStatus") == "processed":
            return item
        if processing in {"failed", "terminated"}:
            raise RuntimeError(f"YouTube no pudo procesar el video {video_id}: {processing}.")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"YouTube sigue procesando el video {video_id} tras {timeout_seconds} segundos.")
        time.sleep(10)


def run_private_trend_campaign(
    *,
    state_path: Path,
    work_dir: Path,
    run_id: str,
    pair_count: int = 2,
    expected_channel_id: str = "",
    upload_ceiling_24h: int = 8,
    progress: Callable[[str, str, float], None] | None = None,
    module_dir: Path | None = None,
) -> dict[str, Any]:
    """Discover, seam-carve and upload private horizontal/Short pairs entirely in Kaggle."""
    if pair_count != 2:
        raise ValueError("La campaña de prueba está limitada a dos pares.")

    state = load_state(state_path)
    cfg = state["config"]
    seam_cfg = SeamCarvingConfig(**cfg["seam_carving"])
    output_cfg = OutputProfileConfig(**cfg["output"])
    shuffle_cfg = ShuffleConfig(**cfg["shuffle"])
    boomerang_cfg = BoomerangConfig(**cfg["boomerang"])
    seam_cfg.temporal_alpha = 0.0 if output_cfg.processing_mode != "stable" else 0.72

    youtube = load_youtube_service()
    history = get_channel_history(youtube)
    if expected_channel_id and history["channel_id"] != expected_channel_id:
        raise RuntimeError(
            f"El secreto OAuth apunta al canal {history['channel_id']}, no al esperado {expected_channel_id}."
        )
    uploads_24h = count_uploads_last_24h(history["videos"])
    required_uploads = pair_count * 2
    if uploads_24h + required_uploads > upload_ceiling_24h:
        return {
            "status": "skipped_daily_limit",
            "uploads_24h": uploads_24h,
            "required_uploads": required_uploads,
            "campaign_ceiling_24h": upload_ceiling_24h,
            "pairs": [],
        }

    trends = fetch_google_trends_rss(os.environ.get("YT_CHANNEL_REGION", "CL"))
    if not trends:
        raise RuntimeError("Google Trends no devolvió tendencias para iniciar la campaña.")
    if progress:
        progress("trend_search", f"Consultando {len(trends)} tendencias de Google Trends", 8)

    used_hashes = history["used_hashes"]
    candidate_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_video_ids: set[str] = set()
    for trend_index, trend in enumerate(trends[:12], start=1):
        title = " ".join(str(trend.get("title", "")).split())
        if not title:
            continue
        if progress:
            progress("source_search", f"Tendencia {trend_index}/12: buscando fuente CC de 2–10 s para «{title}»", min(12, 8 + trend_index * 0.3))
        for candidate in search_youtube_candidates(
            youtube, title, region=os.environ.get("YT_CHANNEL_REGION", "CL"),
            max_results=15, minimum_seconds=2, maximum_seconds=10,
        ):
            video_id = str(candidate.get("video_id", ""))
            source_hash = clip_hash(str(candidate.get("url", "")))
            if not video_id or video_id in seen_video_ids or source_hash in used_hashes:
                continue
            candidate["clip_hash"] = source_hash
            candidate["trend_title"] = title
            candidate["trend_url"] = str(trend.get("url", ""))
            candidate_pairs.append((trend, candidate))
            seen_video_ids.add(video_id)
            break
        if len(candidate_pairs) == pair_count:
            break
    if len(candidate_pairs) != pair_count:
        return {
            "status": "insufficient_trend_sources",
            "trends_checked": min(12, len(trends)),
            "eligible_pairs_found": len(candidate_pairs),
            "required_pairs": pair_count,
            "pairs": [],
        }

    if progress:
        progress("source_selected", "Dos fuentes CC elegibles verificadas; preparando el procesamiento", 12)

    campaign_dir = work_dir / "private_trend_campaign" / run_id
    source_dir = campaign_dir / "sources"
    output_dir = campaign_dir / "outputs"
    source_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    seam_engine = SeamCarvingEngine(seam_cfg, device="cpu" if output_cfg.processing_mode == "stable" else None)
    module_runner = ModuleRunner(
        module_dir, cfg,
        report=lambda msg: progress("module", msg, 50) if progress else None,
        modules_override=[] if module_dir is None else None,
    )
    results: list[dict[str, Any]] = []

    for index, (trend, candidate) in enumerate(candidate_pairs, start=1):
        pair_start = 14 + (index - 1) * 40
        if progress:
            progress("download", f"Par {index}/2: descargando «{candidate.get('title', 'fuente CC')}» ({candidate.get('video_id', '')}) en Kaggle", pair_start)
        source_path = source_dir / f"{candidate['clip_hash']}.mp4"
        download_approved_clip(str(candidate["url"]), source_path)
        source_info = probe_video_info(source_path)
        source_duration = float(source_info["duration"])
        if not 2 <= source_duration <= 10:
            raise RuntimeError(
                f"La fuente {candidate.get('video_id')} dura {source_duration:.3f}s tras descargar; se exige 2–10s."
            )

        clip = {
            "clip_hash": candidate["clip_hash"],
            "title": str(candidate.get("title", "Video CC")),
            "source_description": str(candidate.get("description", "")),
            "source_url": str(candidate["url"]),
            "source_channel_name": str(candidate.get("channel_name", "Autor")),
            "source_license": "Creative Commons Attribution (CC BY)",
            "category": str(trend.get("title", "Tendencia")),
            "narration": "",
            "short_hook": str(trend.get("title", "Tendencia")),
            "status": "approved",
            "license_status": "owned_or_cc",
            "duration": source_duration,
            "trend_source": str(trend.get("source", "google_trends")),
            "trend_url": str(trend.get("url", "")),
        }
        state.setdefault("clips", []).append(clip)
        save_state(state_path, state)

        pair_stem = f"pair_{index}_{candidate['clip_hash']}"
        horizontal_path = output_dir / f"{pair_stem}_horizontal.mp4"
        short_path = output_dir / f"{pair_stem}_short.mp4"
        horizontal_thumb = output_dir / f"{pair_stem}_horizontal.jpg"
        short_thumb = output_dir / f"{pair_stem}_short.jpg"
        if progress:
            progress("render_horizontal", f"Par {index}/2: Seam Carving horizontal, fotogramas 0%", pair_start + 2)
        render_clip_with_seam_carving(
            source_path, horizontal_path,
            output_cfg.long_width, output_cfg.long_height, output_cfg.long_fps,
            seam_engine, shuffle_cfg, boomerang_cfg,
            narration_text="", section_title=str(trend.get("title", "Tendencia")),
            tts_voice=output_cfg.tts_voice, lang=output_cfg.language,
            is_short=False, seed=1000 + index,
            progress_callback=(lambda pct, n=index, start=pair_start: progress(
                "render_horizontal", f"Par {n}/2: Seam Carving horizontal, fotogramas {pct:.0f}%", start + 2 + pct * 0.14,
            )) if progress else None,
        )
        module_runner.apply(horizontal_path, "horizontal")
        if progress:
            progress("render_vertical", f"Par {index}/2: Seam Carving vertical para Short, fotogramas 0%", pair_start + 16)
        render_clip_with_seam_carving(
            source_path, short_path,
            output_cfg.short_width, output_cfg.short_height, output_cfg.short_fps,
            seam_engine, shuffle_cfg, boomerang_cfg,
            narration_text="", section_title=str(trend.get("title", "Tendencia")),
            tts_voice=output_cfg.tts_voice, lang=output_cfg.language,
            is_short=True, seed=5000 + index,
            progress_callback=(lambda pct, n=index, start=pair_start: progress(
                "render_vertical", f"Par {n}/2: Seam Carving vertical para Short, fotogramas {pct:.0f}%", start + 16 + pct * 0.14,
            )) if progress else None,
        )
        module_runner.apply(short_path, "vertical")
        horizontal_info = probe_video_info(horizontal_path)
        short_info = probe_video_info(short_path)
        durations = {
            "horizontal": float(horizontal_info["duration"]),
            "short": float(short_info["duration"]),
        }
        if any(not 2 <= duration <= 10 for duration in durations.values()):
            raise RuntimeError(f"El par {index} quedó fuera de 2–10 s: {durations}.")
        if horizontal_info["width"] <= horizontal_info["height"] or short_info["height"] <= short_info["width"]:
            raise RuntimeError(f"El par {index} no tiene orientación horizontal/vertical correcta.")
        if not horizontal_info["has_audio"] or not short_info["has_audio"]:
            raise RuntimeError(f"El par {index} perdió su pista de audio durante el render.")
        generate_viral_thumbnail(horizontal_path, str(trend.get("title", "Tendencia")), horizontal_thumb, size=(1280, 720))
        generate_viral_thumbnail(short_path, str(trend.get("title", "Tendencia")), short_thumb, size=(1080, 1920))

        if progress:
            progress("upload_horizontal", f"Par {index}/2: subiendo horizontal privado a YouTube, 0%", pair_start + 30)
        title_base = f"{trend.get('title', 'Tendencia')} · Seam Carving"
        credit = "\n\n".join(part for part in (
            reorder_description_phrases(clip["source_description"], seed=candidate["clip_hash"]),
            f"Fuente CC BY: {clip['title']} — {clip['source_channel_name']}\n{clip['source_url']}",
            f"[clip:{candidate['clip_hash']}]",
        ) if part)
        horizontal_pub = upload_video_with_thumbnail(
            youtube, horizontal_path, make_sfw_title(title_base), credit,
            tags=["tendencia", "seam carving", "Creative Commons", "video de prueba"],
            privacy_status="private", contains_synthetic_media=output_cfg.contains_synthetic_media,
            thumbnail_file=horizontal_thumb,
            progress_callback=(lambda pct, n=index, start=pair_start: progress(
                "upload_horizontal", f"Par {n}/2: carga del horizontal privado a YouTube {pct:.0f}%", start + 30 + pct * 0.05,
            )) if progress else None,
        )
        if progress:
            progress("verify_upload", f"Par {index}/2: verificando privacidad y procesamiento del horizontal", pair_start + 35)
        _verify_private_upload(youtube, horizontal_pub["video_id"])
        now = datetime.now(timezone.utc).isoformat()
        state["publications"].append({
            "type": "long", "video_id": horizontal_pub["video_id"],
            "title": make_sfw_title(title_base), "url": horizontal_pub["url"],
            "studio_url": horizontal_pub["studio_url"], "publish_at": "",
            "privacy_status": "private", "trend": str(trend.get("title", "")),
            "source_clip_hash": candidate["clip_hash"], "created_at": now,
        })
        clip["used_in_publication"] = horizontal_pub["video_id"]
        save_state(state_path, state)

        if progress:
            progress("upload_vertical", f"Par {index}/2: subiendo Short privado a YouTube, 0%", pair_start + 35)
        short_title = make_sfw_title(str(trend.get("title", "Tendencia")), is_short=True)
        short_description = credit
        short_pub = upload_video_with_thumbnail(
            youtube, short_path, short_title, short_description,
            tags=["shorts", "tendencia", "seam carving", "Creative Commons", "video de prueba"],
            privacy_status="private", contains_synthetic_media=output_cfg.contains_synthetic_media,
            thumbnail_file=short_thumb,
            progress_callback=(lambda pct, n=index, start=pair_start: progress(
                "upload_vertical", f"Par {n}/2: carga del Short privado a YouTube {pct:.0f}%", start + 35 + pct * 0.05,
            )) if progress else None,
        )
        if progress:
            progress("verify_upload", f"Par {index}/2: verificando privacidad y procesamiento del Short", pair_start + 40)
        _verify_private_upload(youtube, short_pub["video_id"])
        state["publications"].append({
            "type": "short", "video_id": short_pub["video_id"],
            "title": short_title, "url": short_pub["url"],
            "studio_url": short_pub["studio_url"], "related_long_id": horizontal_pub["video_id"],
            "publish_at": "", "privacy_status": "private", "trend": str(trend.get("title", "")),
            "source_clip_hash": candidate["clip_hash"], "created_at": datetime.now(timezone.utc).isoformat(),
        })
        save_state(state_path, state)
        results.append({
            "trend": str(trend.get("title", "")),
            "source_title": clip["title"],
            "source_url": clip["source_url"],
            "source_duration_seconds": round(source_duration, 3),
            "durations_seconds": {key: round(value, 3) for key, value in durations.items()},
            "horizontal": {**horizontal_pub, "title": make_sfw_title(title_base), "privacy_status": "private"},
            "short": {**short_pub, "title": short_title, "privacy_status": "private"},
        })

    sync_warning = ""
    dataset_slug = os.environ.get("KAGGLE_STATE_DATASET", "").strip()
    if dataset_slug:
        try:
            root_dir = Path(__file__).resolve().parent.parent
            push_bundle_to_kaggle_dataset(
                dataset_slug=dataset_slug, state_file=state_path, engine_dir=root_dir / "engine",
                staging_dir=work_dir / "kaggle_push_staging", worker_dir=root_dir / "kaggle_worker",
                message=f"Private trend campaign {run_id[:8]}",
            )
        except Exception as exc:
            sync_warning = str(exc)[:500]
            logger.warning("Subidas completas, pero falló la sincronización del Dataset Kaggle: %s", exc)

    if progress:
        progress("complete", "Dos pares privados subidos y verificados desde Kaggle", 100)
    return {
        "status": "ok",
        "run_id": run_id,
        "privacy_status": "private",
        "pairs": results,
        "uploads_24h_before": uploads_24h,
        "uploads_24h_after": uploads_24h + required_uploads,
        "state_sync_warning": sync_warning,
    }
