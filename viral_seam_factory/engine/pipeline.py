from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .config import BoomerangConfig, OutputProfileConfig, SeamCarvingConfig, ShuffleConfig
from .effects import apply_boomerang_dj, apply_shuffle_neighborhood, detect_black_borders, probe_video_info, require_ffmpeg
from .module_runner import ModuleRunner
from .seam_carving import SeamCarvingEngine, extract_audio_envelope
from .state_sync import load_state, push_bundle_to_kaggle_dataset, save_state
from .thumbnailer import generate_viral_thumbnail
from .video_titles import make_sfw_title
from .youtube_client import count_uploads_last_24h, get_channel_history, load_youtube_service, upload_video_with_thumbnail

logger = logging.getLogger(__name__)


def clip_hash(source_url: str) -> str:
    return hashlib.sha1(source_url.strip().encode("utf-8")).hexdigest()[:12]


def reorder_description_phrases(description: str, seed: str) -> str:
    phrases = re.findall(r".+?(?:[.!?]+(?=\s|$)|(?=\n)|$)\s*", description, re.DOTALL)
    random.Random(seed).shuffle(phrases)
    return "".join(phrases).strip()


def load_source_descriptions(youtube: Any, clips: list[dict[str, Any]]) -> None:
    video_clips: dict[str, list[dict[str, Any]]] = {}
    for clip in clips:
        if clip.get("source_description") is not None:
            continue
        source_url = str(clip.get("source_url") or "")
        parsed = urlparse(source_url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        video_id = str(clip.get("video_id") or "")
        if host == "youtu.be":
            video_id = parsed.path.strip("/").split("/", 1)[0]
        elif host in {"youtube.com", "m.youtube.com", "youtube-nocookie.com"}:
            video_id = (parse_qs(parsed.query).get("v") or [""])[0]
            path_parts = parsed.path.strip("/").split("/")
            if not video_id and len(path_parts) > 1 and path_parts[0] in {"shorts", "live", "embed"}:
                video_id = path_parts[1]
        if video_id:
            video_clips.setdefault(video_id, []).append(clip)

    video_ids = list(video_clips)
    for offset in range(0, len(video_ids), 50):
        batch = video_ids[offset:offset + 50]
        try:
            items = youtube.videos().list(part="snippet", id=",".join(batch), maxResults=len(batch)).execute().get("items", [])
        except Exception as exc:
            raise RuntimeError("No se pudieron cargar las descripciones originales de YouTube; se cancela la publicación.") from exc
        received_ids: set[str] = set()
        for item in items:
            video_id = str(item.get("id", ""))
            received_ids.add(video_id)
            description = str(item.get("snippet", {}).get("description", ""))
            for clip in video_clips.get(video_id, []):
                clip["source_description"] = description
        missing_ids = set(batch) - received_ids
        if missing_ids:
            raise RuntimeError(
                "YouTube no devolvió la descripción original de: " + ", ".join(sorted(missing_ids))
            )


def download_approved_clip(
    url: str,
    out_mp4: Path,
    *,
    section_start_seconds: float | None = None,
    section_duration_seconds: float | None = None,
) -> Path:
    """
    Descarga clip aprobado con yt-dlp o HTTP directo.
    """
    if url.startswith(("http://", "https://")):
        if url.lower().endswith((".mp4", ".mov", ".webm")):
            import requests
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with out_mp4.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        f.write(chunk)
            return out_mp4

        base_cmd = [
            sys.executable, "-m", "yt_dlp",
            "--no-playlist", "--remote-components", "ejs:github",
            "-f", "bv*[height<=1080][ext=mp4][protocol=https]+ba[ext=m4a][protocol=https]/b[height<=1080][ext=mp4][protocol=https]/b[height<=1080][protocol=https]/b[ext=mp4]/b",
            "--merge-output-format", "mp4",
        ]
        cookies_candidates = [
            Path(__file__).resolve().parent.parent / "cookies.txt",
            Path("/kaggle/temp/factory_work/cookies.txt"),
        ]
        cookies_file = next((p for p in cookies_candidates if p.is_file()), None)
        if cookies_file:
            base_cmd += ["--cookies", str(cookies_file)]
        if section_duration_seconds:
            start = max(0.0, float(section_start_seconds or 0.0))
            end = start + max(1.0, float(section_duration_seconds))
            base_cmd += ["--download-sections", f"*{start:.3f}-{end:.3f}", "--force-keyframes-at-cuts"]
        else:
            base_cmd += ["--max-filesize", "250M"]

        attempts = [
            base_cmd + ["-o", str(out_mp4), url],
            base_cmd + ["--extractor-args", "youtube:player_client=tv,android_vr,web", "-o", str(out_mp4), url],
        ]
        last_exc: subprocess.CalledProcessError | None = None
        for cmd in attempts:
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
                return out_mp4
            except subprocess.CalledProcessError as exc:
                last_exc = exc
                out_mp4.unlink(missing_ok=True)
        assert last_exc is not None
        detail = (last_exc.stderr or last_exc.stdout or "yt-dlp terminó sin entregar detalles").strip().splitlines()
        raise RuntimeError("yt-dlp no pudo descargar el video: " + " | ".join(detail[-5:])) from last_exc
    src = Path(url)
    if not src.exists():
        raise FileNotFoundError(f"Clip local no encontrado: {url}")
    shutil.copy2(src, out_mp4)
    return out_mp4


def check_watermark_risk(clip: dict[str, Any]) -> bool:
    """
    Rechaza URLs o títulos con marca obvia de repost sin licencia (TikTok watermark, etc.).
    """
    u = (clip.get("source_url") or "").lower()
    if any(bad in u for bad in ("tiktok.com", "kwai.com", "snaptik")):
        return clip.get("license_status") != "granted"
    return False


def render_clip_with_seam_carving(
    src_mp4: Path,
    dst_mp4: Path,
    out_w: int,
    out_h: int,
    out_fps: int,
    seam_engine: SeamCarvingEngine,
    shuffle_cfg: ShuffleConfig,
    boomerang_cfg: BoomerangConfig,
    narration_text: str,
    section_title: str,
    tts_voice: str,
    lang: str,
    is_short: bool,
    seed: int = 42,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Path:
    """
    Transforma un clip individual:
      1. Extrae audio y envolvente FFT.
      2. Aplica Seam Carving frame a frame (GPU T4 x2) -> formato destino.
      3. Conserva el audio fuente procesado; no agrega rótulos ni locución.
      4. Aplica aleatoriamente Shuffle Neighborhood y/o Boomerang DJ (según probabilidad).
    """
    ffmpeg, _ = require_ffmpeg()
    info = probe_video_info(src_mp4)
    rng = random.Random(seed)
    seam_engine.reset_temporal_state()

    with tempfile.TemporaryDirectory(prefix="clip_render_") as tmp:
        tmp_dir = Path(tmp)
        norm_mp4 = tmp_dir / "norm.mp4"

        # Recorta barras negras estables para que Seam Carving trabaje sobre la imagen real.
        cmd_norm = [ffmpeg, "-y", "-v", "error", "-i", str(src_mp4)]
        crop_filter = None
        crop = detect_black_borders(src_mp4)
        if crop:
            x, y, crop_w, crop_h = crop
            crop_filter = f"crop={crop_w}:{crop_h}:{x}:{y}"
            logger.info("Bordes negros detectados; recorte %dx%d+%d+%d", crop_w, crop_h, x, y)
        # Normalizar FPS con calidad alta y asegurar pista audio estéreo 48kHz.
        if not info["has_audio"]:
            cmd_norm += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-shortest"]
        if crop_filter:
            cmd_norm += ["-vf", crop_filter]
        cmd_norm += [
            "-r", str(out_fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "15",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", str(norm_mp4),
        ]
        subprocess.run(cmd_norm, check=True)

        # Extraer audio PCM s16le para envolvente FFT cuando Seam Carving está activo
        carved_mp4 = tmp_dir / "carved.mp4"
        if not getattr(getattr(seam_engine, "cfg", None), "enabled", True):
            subprocess.run(
                [
                    ffmpeg, "-y", "-v", "error", "-i", str(norm_mp4),
                    "-vf", f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},setsar=1",
                    "-c:v", "libx264", "-threads:v", os.environ.get("FACTORY_FFMPEG_THREADS", "1"),
                    "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "17",
                    "-c:a", "aac", "-b:a", "192k",
                    str(carved_mp4),
                ],
                check=True,
            )
            if progress_callback:
                progress_callback(100.0)
        else:
            raw_audio = tmp_dir / "audio.raw"
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(norm_mp4), "-vn",
                 "-ac", "2", "-ar", "48000", "-f", "s16le", str(raw_audio)],
                check=True,
            )
            pcm = np.frombuffer(raw_audio.read_bytes(), dtype=np.int16).reshape(-1, 2)

            cap = cv2.VideoCapture(str(norm_mp4))
            enc: Optional[subprocess.Popen] = None
            try:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                env = extract_audio_envelope(pcm, 48000, max(1, total_frames), float(out_fps))
                enc = subprocess.Popen(
                    [
                        ffmpeg, "-y", "-v", "error",
                        "-i", str(norm_mp4),
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(out_fps), "-i", "pipe:0",
                        "-map", "1:v", "-map", "0:a",
                        "-c:v", "libx264", "-threads:v", os.environ.get("FACTORY_FFMPEG_THREADS", "1"),
                        "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "17",
                        "-c:a", "aac", "-b:a", "192k", "-shortest",
                        str(carved_mp4),
                    ],
                    stdin=subprocess.PIPE,
                )
                assert enc.stdin is not None
                idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    a_lvl = float(env[min(idx, len(env) - 1)])
                    out_frame = seam_engine.process_frame(frame, out_w, out_h, audio_level=a_lvl)
                    enc.stdin.write(out_frame.tobytes())
                    idx += 1
                    if progress_callback and (idx % max(1, out_fps) == 0 or idx == total_frames):
                        progress_callback(min(100.0, idx * 100.0 / max(1, total_frames)))
                enc.stdin.close()
                if enc.wait() != 0:
                    raise RuntimeError("Error codificando stream Seam Carving.")
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
                if enc is not None:
                    if enc.stdin is not None and not enc.stdin.closed:
                        try:
                            enc.stdin.close()
                        except OSError:
                            pass
                    if enc.poll() is None:
                        try:
                            enc.terminate()
                        except OSError:
                            pass
                    try:
                        enc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            enc.kill()
                        except OSError:
                            pass
                        enc.wait()

        # Efecto Shuffle Neighborhood + Audio glitch (de tu PS1 #1)
        shuffled_mp4 = tmp_dir / "shuffled.mp4"
        if shuffle_cfg.enabled and rng.random() < 0.70:
            apply_shuffle_neighborhood(carved_mp4, shuffled_mp4, shuffle_cfg, seed=seed)
        else:
            shutil.copy2(carved_mp4, shuffled_mp4)

        # Efecto DJ Boomerang (de tu PS1 #2)
        boomed_mp4 = tmp_dir / "boomed.mp4"
        if boomerang_cfg.enabled and rng.random() < boomerang_cfg.apply_probability:
            apply_boomerang_dj(shuffled_mp4, boomed_mp4, boomerang_cfg, seed=seed + 1)
        else:
            shutil.copy2(shuffled_mp4, boomed_mp4)

        # Sin banner, subtítulos editoriales ni TTS: la salida mantiene la pista
        # de audio que ya acompaña al clip transformado.
        shutil.copy2(boomed_mp4, dst_mp4)

    return dst_mp4


def concat_segments(segments: list[Path], out_mp4: Path) -> Path:
    ffmpeg, _ = require_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="concat_final_") as tmp:
        lst = Path(tmp) / "files.txt"
        lst.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in segments), encoding="utf-8")
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(lst),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "slow", "-crf", "16",
                "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                str(out_mp4),
            ],
            check=True,
        )
    return out_mp4


def run_daily_factory(
    state_path: Path,
    work_dir: Path,
    token_path: Optional[Path] = None,
    dataset_slug: Optional[str] = None,
    engine_dir: Optional[Path] = None,
    worker_dir: Optional[Path] = None,
    dry_run: bool = False,
    progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    force_horizontal: bool = False,
    publish_now: bool = False,
    module_dir: Optional[Path] = None,
    privacy_override: Optional[str] = None,
    modules_override: Optional[list[str]] = None,
    publish_at_override: Optional[datetime] = None,
    long_target_seconds: Optional[int] = None,
    short_target_seconds_override: Optional[int] = None,
    horizontal_only_sources: bool = True,
) -> dict[str, Any]:
    """
    Ejecución diaria desatendida:
      1. Verifica canal de YouTube (anti-duplicados + límite diario).
      2. Toma clips aprobados no publicados.
      3. Si hay >= long_min_seconds (480s), produce Largo 1920x1080 (8-12 min).
      4. Produce Short 1080x1920 (25-45s, tope <58s) con enlace al Largo.
      5. Genera miniaturas virales con scoring de frames.
      6. Sube respetando tiempos de YouTube y guarda checkpoints + Dataset Privado.
    """
    def report(phase: str, message: str, percent: float, **extra: Any) -> None:
        if not progress_callback:
            return
        try:
            progress_callback({"phase": phase, "message": message, "percent": round(percent, 1), **extra})
        except Exception:
            logger.debug("No se pudo actualizar el progreso del panel", exc_info=True)

    report("starting", "Preparando la ejecución", 2)
    state = load_state(state_path)
    cfg_raw = state["config"]
    seam_cfg = SeamCarvingConfig(**cfg_raw["seam_carving"])
    shuf_cfg = ShuffleConfig(**cfg_raw["shuffle"])
    boom_cfg = BoomerangConfig(**cfg_raw["boomerang"])
    out_cfg = OutputProfileConfig(**cfg_raw["output"])
    stable_mode = out_cfg.processing_mode == "stable"
    seam_cfg.temporal_alpha = 0.72 if stable_mode else 0.0
    if modules_override is not None:
        # When explicit modules are selected (e.g., seam-carving, shuffle-neighborhood, boomerang-dj),
        # normalize only in the base pass and let ModuleRunner execute the exact chosen chain.
        seam_cfg.enabled = False
        shuf_cfg.enabled = False
        boom_cfg.enabled = False
    logger.info("Modo de procesamiento: %s", "estable" if stable_mode else "rapido")
    report("starting", "Modo estable: un nucleo y suavizado temporal" if stable_mode else "Modo rapido: usando todos los nucleos disponibles", 3)
    current_stage_pct = [45.0]
    module_runner = ModuleRunner(
        module_dir, cfg_raw,
        report=lambda message: report("module", message, current_stage_pct[0]),
        modules_override=modules_override,
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = work_dir / "clips_cache"
    seg_dir = work_dir / "segments"
    out_dir = work_dir / "outputs"
    for d in (clips_dir, seg_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    youtube = None
    used_hashes: set[str] = set()
    uploads_today = 0

    if not dry_run:
        report("youtube", "Conectando con YouTube y revisando duplicados", 5)
        youtube = load_youtube_service(token_path=token_path)
        history = get_channel_history(youtube)
        expected_channel = os.environ.get("YT_EXPECTED_CHANNEL_ID", "").strip()
        if expected_channel and history["channel_id"] != expected_channel:
            raise RuntimeError(
                f"La cuenta OAuth apunta al canal {history['channel_id']}, no al canal configurado {expected_channel}; no se subió nada."
            )
        used_hashes = history["used_hashes"]
        uploads_today = count_uploads_last_24h(history["videos"])
        logger.info("Canal conectado: %s | Subidas últimas 24h: %d", history["channel_title"], uploads_today)

    # Filtrar clips aprobados y no usados
    candidates: list[dict[str, Any]] = []
    for cl in state.get("clips", []):
        if cl.get("status") != "approved" or cl.get("license_status") not in {"owned_or_cc", "granted", "operator_approved"}:
            continue
        h = cl.get("clip_hash") or clip_hash(cl["source_url"])
        cl["clip_hash"] = h
        if h in used_hashes or cl.get("used_in_publication"):
            continue
        if check_watermark_risk(cl):
            cl["status"] = "rejected_watermark"
            continue
        candidates.append(cl)

    if not candidates:
        save_state(state_path, state)
        report("empty", "No hay clips aprobados con licencia para publicar", 100)
        return {"status": "no_approved_clips"}

    report("download", f"Descargando {len(candidates)} clip(s) autorizado(s)", 10)
    seam_engine = SeamCarvingEngine(seam_cfg, device="cpu" if stable_mode else None)
    downloaded: list[tuple[dict[str, Any], Path, float]] = []

    for clip_index, cl in enumerate(candidates):
        report("download", f"Descargando clip {clip_index + 1}/{len(candidates)}: {cl.get('title', 'Video')}", 10 + 10 * clip_index / max(1, len(candidates)))
        h = cl["clip_hash"]
        local_src = clips_dir / f"{h}.mp4"
        try:
            requested_window = cl.get("source_window_seconds")
            if local_src.exists() and requested_window:
                cached_duration = float(probe_video_info(local_src)["duration"])
                # Evita reutilizar una descarga completa antigua de una hora como si fuera el tramo nuevo.
                if cached_duration > float(requested_window) + 5 or cached_duration < float(requested_window) * 0.8:
                    local_src.unlink()
            if not local_src.exists():
                download_approved_clip(
                    cl["source_url"], local_src,
                    section_start_seconds=cl.get("source_start_seconds"),
                    section_duration_seconds=cl.get("source_window_seconds"),
                )
            info = probe_video_info(local_src)
            dur = float(info["duration"])
            if dur < 2.0:
                continue
            if horizontal_only_sources and not cl.get("allow_vertical") and int(info.get("width", 0)) <= int(info.get("height", 0)):
                logger.info("Clip %s descartado por ser vertical (%sx%s); solo se aceptan fuentes horizontales.", h, info.get("width"), info.get("height"))
                cl["last_error"] = "El video fuente es vertical (Short); se omitió."
                continue
            cl["duration"] = dur
            downloaded.append((cl, local_src, dur))
            target_needed = max(10, int(long_target_seconds)) if long_target_seconds else max(10, out_cfg.long_min_seconds)
            if sum(d for _, _, d in downloaded) >= target_needed and len(candidates) > 1 and cl.get("source_window_seconds"):
                break
        except Exception as exc:
            logger.warning("Clip %s omitido por error: %s", h, exc)
            cl["last_error"] = str(exc)

    save_state(state_path, state)
    if not downloaded:
        report("error", "No se pudo descargar ningún video válido", 100)
        errors = [
            {"title": cl.get("title", "Video"), "url": cl.get("source_url", ""), "error": cl["last_error"]}
            for cl in candidates if cl.get("last_error")
        ]
        return {"status": "no_valid_downloads", "errors": errors}

    if youtube is not None:
        load_source_descriptions(youtube, [clip for clip, _, _ in downloaded])

    total_available_sec = sum(d for _, _, d in downloaded)
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    results: dict[str, Any] = {"status": "ok", "long": None, "short": None}

    # Calcular horario programado escalonado
    now_utc = datetime.now(timezone.utc)
    if publish_at_override is not None:
        base_pub = publish_at_override.astimezone(timezone.utc)
        while base_pub <= now_utc + timedelta(minutes=10):
            base_pub += timedelta(days=1)
        publish_privacy = "private"
        use_publish_at = True
    else:
        base_pub = now_utc if publish_now else now_utc.replace(hour=out_cfg.long_publish_hour_utc, minute=random.randint(5, 35), second=0, microsecond=0)
        if not publish_now and base_pub <= now_utc + timedelta(minutes=20):
            base_pub += timedelta(days=1)
        if privacy_override in {"public", "private"}:
            publish_privacy = privacy_override
        else:
            publish_privacy = "public" if publish_now else out_cfg.privacy_status
        use_publish_at = publish_privacy == "private" and not publish_now
    if long_target_seconds is not None:
        min_long_seconds = max(10, int(long_target_seconds))
        max_long_seconds = max(min_long_seconds, int(long_target_seconds))
    else:
        min_long_seconds = max(10, out_cfg.long_min_seconds)
        max_long_seconds = max(min_long_seconds, out_cfg.long_max_seconds)

    if force_horizontal and total_available_sec < min_long_seconds:
        report("error", f"Material insuficiente: se requieren {min_long_seconds // 60} min 30 s para ambas versiones", 100)
        return {"status": "insufficient_long_material", "available_seconds": total_available_sec, "required_seconds": min_long_seconds}

    long_video_id: Optional[str] = None
    long_url: Optional[str] = None
    local_original = False

    # ---------------- 1. VIDEO HORIZONTAL (largo diario; cualquier duración en Run Now) ----------------
    if total_available_sec >= min_long_seconds:
        long_segs: list[Path] = []
        used_for_long: list[dict[str, Any]] = []
        acc_dur = 0.0

        report("render_horizontal", "Procesando versión horizontal", 20)
        for i, (cl, src_p, dur) in enumerate(downloaded):
            if acc_dur >= max_long_seconds:
                break
            remaining_seconds = max_long_seconds - acc_dur
            seg_out = seg_dir / f"long_{date_tag}_{i:03d}_{cl['clip_hash']}.mp4"
            if not seg_out.exists():  # Checkpoint por segmento
                seg_src = src_p
                segment_target = min(float(long_target_seconds), remaining_seconds) if long_target_seconds is not None else None
                if segment_target is not None and dur > segment_target + 0.05:
                    trimmed_long = seg_dir / f"long_trim_{i}.mp4"
                    ffmpeg, _ = require_ffmpeg()
                    clip_start = random.uniform(0.0, max(0.0, dur - segment_target))
                    subprocess.run(
                        [ffmpeg, "-y", "-v", "error", "-ss", f"{clip_start:.3f}", "-i", str(src_p),
                         "-t", f"{segment_target:.2f}", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(trimmed_long)],
                        check=True,
                    )
                    seg_src = trimmed_long
                render_clip_with_seam_carving(
                    seg_src, seg_out,
                    out_cfg.long_width, out_cfg.long_height, out_cfg.long_fps,
                    seam_engine, shuf_cfg, boom_cfg,
                    narration_text=cl.get("narration") or f"Momento número {i+1}: {cl.get('title', 'caos viral líquido')}",
                    section_title=f"CLIP #{i+1} · {cl.get('category', 'VIRAL')}",
                    tts_voice=out_cfg.tts_voice, lang=out_cfg.language,
                    is_short=False, seed=1000 + i,
                    progress_callback=lambda p, n=i: report("render_horizontal", f"Procesando horizontal {n + 1}/{len(downloaded)}: {p:.0f}%", 20 + 25 * ((n + p / 100) / max(1, len(downloaded)))),
                )
            long_segs.append(seg_out)
            used_for_long.append(cl)
            acc_dur += probe_video_info(seg_out)["duration"]
            state["checkpoints"][f"long_{date_tag}"] = [c["clip_hash"] for c in used_for_long]
            save_state(state_path, state)

        if acc_dur >= min_long_seconds:
            long_mp4 = out_dir / f"long_{date_tag}.mp4"
            concat_segments(long_segs, long_mp4)
            current_stage_pct[0] = 46.0
            module_runner.apply(long_mp4, "horizontal")
            long_thumb = out_dir / f"long_{date_tag}.jpg"
            primary_clip = used_for_long[0] if len(used_for_long) == 1 else None
            local_original = bool(
                primary_clip
                and primary_clip.get("license_status") == "owned_or_cc"
                and Path(str(primary_clip.get("source_url", ""))).is_file()
            )
            headline = (primary_clip.get("title", "") if local_original else "") or (state.get("jobs", [{}])[0].get("headline", "SE ROMPIÓ LA REALIDAD") if state.get("jobs") else "SE ROMPIÓ LA REALIDAD")
            generate_viral_thumbnail(long_mp4, headline, long_thumb, size=(1280, 720))

            tags_markers = " ".join(f"[clip:{c['clip_hash']}]" for c in used_for_long)
            source_credits = "\n\nFuentes con licencia Creative Commons Attribution (CC BY):\n" + "\n".join(
                f"- {c.get('title', 'Video')} — {c.get('source_channel_name', 'Autor')}: {c.get('source_url', '')}"
                for c in used_for_long if c.get("source_license") == "Creative Commons Attribution (CC BY)"
            ) if any(c.get("source_license") == "Creative Commons Attribution (CC BY)" for c in used_for_long) else ""
            variant_suffix = "(3D Version)" if "comfyui" in module_runner.enabled else ""
            base_long_title = primary_clip.get("title", "") if (local_original or (primary_clip and variant_suffix)) else f"Compilación Viral Líquida #{date_tag[-4:]}"
            long_title = make_sfw_title(base_long_title, variant_suffix=variant_suffix)
            original_descriptions = "\n\n".join(
                str(clip.get("source_description") or "") for clip in used_for_long
            )
            long_desc = reorder_description_phrases(original_descriptions, seed=date_tag + tags_markers)
            long_desc = "\n\n".join(part for part in (
                long_desc,
                f"IDs de control: {tags_markers}" if tags_markers else "",
                source_credits.strip(),
            ) if part)
            if dry_run:
                results["long"] = {"file": str(long_mp4), "thumb": str(long_thumb), "duration": acc_dur, "clip_hashes": [c["clip_hash"] for c in used_for_long]}
            else:
                report("upload_horizontal", "Subiendo versión horizontal a YouTube", 50, upload_percent=0, upload_type="horizontal")
                up_long = upload_video_with_thumbnail(
                    youtube, long_mp4, long_title, long_desc,
                    tags=["humor chileno", "historia original", "animación", "mascotas"] if local_original else ["humor", "mascotas", "seam carving", "compilacion"],
                    privacy_status=publish_privacy,
                    publish_at_iso=base_pub.isoformat() if use_publish_at else None,
                    contains_synthetic_media=out_cfg.contains_synthetic_media,
                    thumbnail_file=long_thumb,
                    progress_callback=lambda p: report("upload_horizontal", f"Subiendo versión horizontal: {p:.0f}%", 50 + p * 0.15, upload_percent=round(p, 1), upload_type="horizontal"),
                )
                long_video_id = up_long["video_id"]
                long_url = up_long["url"]
                uploads_today += 1
                results["long"] = {**up_long, "file": str(long_mp4), "title": long_title}
                for c in used_for_long:
                    c["used_in_publication"] = long_video_id
                state["publications"].append({
                    "type": "long",
                    "video_id": long_video_id,
                    "title": long_title,
                    "url": long_url,
                    "studio_url": up_long["studio_url"],
                    "publish_at": "" if publish_now else base_pub.isoformat(),
                    "created_at": now_utc.isoformat(),
                })
                save_state(state_path, state)
        else:
            logger.info("Material insuficiente para Largo (%0.1fs < %ds); se omite Largo sin rellenar.", acc_dur, out_cfg.long_min_seconds)

    # ---------------- 2. SHORT VERTICAL (25-45s, tope < 58s) ----------------
    if True:
        report("render_vertical", "Procesando versión vertical", 68)
        short_segs: list[Path] = []
        short_clips: list[dict[str, Any]] = []
        short_dur = 0.0
        if short_target_seconds_override is not None:
            short_min = short_max = target_short = max(5, min(59, int(short_target_seconds_override)))
        else:
            short_min = max(5, min(58, int(getattr(out_cfg, "short_min_seconds", 30))))
            short_max = max(short_min, min(59, int(getattr(out_cfg, "short_max_seconds", 45))))
            target_short = random.randint(short_min, short_max)

        # Un solo recorte vertical aleatorio de 30-45 segundos por ejecución.
        for i, (cl, src_p, source_duration) in enumerate(downloaded[:1]):
            trimmed = seg_dir / f"short_trim_{i}.mp4"
            ffmpeg, _ = require_ffmpeg()
            clip_slice = min(float(target_short), source_duration)
            max_start = max(0.0, source_duration - clip_slice)
            clip_start = random.uniform(0.0, max_start)
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-ss", f"{clip_start:.3f}", "-i", str(src_p), "-t", f"{clip_slice:.2f}",
                 "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(trimmed)],
                check=True,
            )
            seg_out = seg_dir / f"short_{date_tag}_{i:02d}_{cl['clip_hash']}.mp4"
            render_clip_with_seam_carving(
                trimmed, seg_out,
                out_cfg.short_width, out_cfg.short_height, out_cfg.short_fps,
                seam_engine, shuf_cfg, boom_cfg,
                narration_text=cl.get("short_hook") or "Mira cómo se derrite esto antes del final...",
                section_title="¿QUÉ PASÓ AQUÍ? 😱",
                tts_voice=out_cfg.tts_voice, lang=out_cfg.language,
                is_short=True, seed=5000 + i,
                progress_callback=lambda p, n=i: report("render_vertical", f"Procesando vertical {n + 1}/{min(3, len(downloaded))}: {p:.0f}%", 68 + 14 * ((n + p / 100) / max(1, min(3, len(downloaded))))),
            )
            d_seg = probe_video_info(seg_out)["duration"]
            if short_dur + d_seg > short_max and short_segs:
                break
            short_segs.append(seg_out)
            short_clips.append(cl)
            short_dur += d_seg

        if short_segs:
            short_mp4 = out_dir / f"short_{date_tag}.mp4"
            concat_segments(short_segs, short_mp4)
            current_stage_pct[0] = 80.0
            module_runner.apply(short_mp4, "vertical")
            # Límite fijo solicitado: no publicar Shorts mayores de 45 segundos.
            if probe_video_info(short_mp4)["duration"] > short_max:
                safe_short = out_dir / f"short_{date_tag}_safe.mp4"
                ffmpeg, _ = require_ffmpeg()
                subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-i", str(short_mp4), "-t", str(short_max),
                     "-c:v", "copy", "-c:a", "copy", str(safe_short)],
                    check=True,
                )
                safe_short.replace(short_mp4)

            short_thumb = out_dir / f"short_{date_tag}.jpg"
            generate_viral_thumbnail(short_mp4, "NO PARPADES 😂", short_thumb, size=(1080, 1920))

            short_pub = base_pub + timedelta(minutes=out_cfg.short_offset_minutes)
            batch_tag = clip_hash(f"short_{date_tag}_" + "_".join(c["clip_hash"] for c in short_clips))
            variant_suffix = "(3D Version)" if "comfyui" in module_runner.enabled else ""
            base_short_title = (short_clips[0].get("short_hook") or short_clips[0].get("title", "")) if short_clips and (local_original or variant_suffix) else "Compilación viral"
            short_title = make_sfw_title(
                base_short_title,
                is_short=True,
                variant_suffix=variant_suffix,
            )
            short_desc = reorder_description_phrases(
                str(short_clips[0].get("source_description") or ""), seed=batch_tag,
            )
            cta_line = (
                f"▶ Mira el video completo en el canal: https://www.youtube.com/watch?v={long_video_id}"
                if long_video_id
                else "▶ Mira más videos completos en el canal."
            )
            short_desc = "\n\n".join(part for part in (cta_line, short_desc, f"[batch:{batch_tag}]") if part)
            short_credits = "\n\nFuente con licencia Creative Commons Attribution (CC BY):\n" + "\n".join(
                f"- {c.get('title', 'Video')} — {c.get('source_channel_name', 'Autor')}: {c.get('source_url', '')}"
                for c in short_clips if c.get("source_license") == "Creative Commons Attribution (CC BY)"
            ) if any(c.get("source_license") == "Creative Commons Attribution (CC BY)" for c in short_clips) else ""
            short_desc += short_credits

            if dry_run:
                results["short"] = {"file": str(short_mp4), "thumb": str(short_thumb), "duration": short_dur, "clip_hashes": [c["clip_hash"] for c in short_clips]}
            else:
                report("upload_vertical", "Subiendo versión vertical a YouTube", 82, upload_percent=0, upload_type="vertical")
                up_short = upload_video_with_thumbnail(
                    youtube, short_mp4, short_title, short_desc,
                    tags=["shorts", "humor chileno", "historia original", "animación", "mascotas"] if local_original else ["shorts", "humor", "mascotas", "seam carving"],
                    privacy_status=publish_privacy,
                    publish_at_iso=short_pub.isoformat() if use_publish_at else None,
                    contains_synthetic_media=out_cfg.contains_synthetic_media,
                    thumbnail_file=short_thumb,
                    progress_callback=lambda p: report("upload_vertical", f"Subiendo versión vertical: {p:.0f}%", 82 + p * 0.15, upload_percent=round(p, 1), upload_type="vertical"),
                )
                results["short"] = {**up_short, "file": str(short_mp4), "title": short_title}
                state["publications"].append({
                    "type": "short",
                    "video_id": up_short["video_id"],
                    "title": short_title,
                    "url": up_short["url"],
                    "studio_url": up_short["studio_url"],
                    "related_long_id": long_video_id or "",
                    "publish_at": "" if publish_now else short_pub.isoformat(),
                    "created_at": now_utc.isoformat(),
                })
                save_state(state_path, state)

    if dataset_slug and engine_dir and not dry_run:
        try:
            push_bundle_to_kaggle_dataset(
                dataset_slug=dataset_slug,
                state_file=state_path,
                engine_dir=engine_dir,
                staging_dir=work_dir / "kaggle_push_staging",
                message=f"Kaggle auto-sync {date_tag}",
                    worker_dir=worker_dir,
            )
        except Exception as exc:
            logger.warning("No se pudo devolver el estado al dataset de Kaggle: %s", exc)

    report("complete", "Ejecución finalizada", 100)
    return results
