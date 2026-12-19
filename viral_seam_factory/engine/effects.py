from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2

from .config import BoomerangConfig, ShuffleConfig


def require_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Falta ffmpeg o ffprobe en PATH.")
    return ffmpeg, ffprobe


def probe_video_info(video_path: Path) -> dict:
    _, ffprobe = require_ffmpeg()
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    fps = 30.0
    width, height = 1920, 1080
    has_audio = False
    for st in data.get("streams", []):
        if st.get("codec_type") == "video":
            width = int(st.get("width", 1920))
            height = int(st.get("height", 1080))
            rate = st.get("r_frame_rate", "30/1")
            if "/" in rate:
                num, den = rate.split("/", 1)
                fps = float(num) / max(1.0, float(den))
            else:
                fps = float(rate)
        elif st.get("codec_type") == "audio":
            has_audio = True
    return {
        "duration": duration,
        "fps": round(fps, 4),
        "width": width,
        "height": height,
        "has_audio": has_audio,
    }


def detect_black_borders(video_path: Path) -> tuple[int, int, int, int] | None:
    """Find stable, symmetric black bars around the picture and return an even crop."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width < 64 or height < 64 or frame_count < 1:
        cap.release()
        return None

    sample_w, sample_h = 320, 180
    column_dark: list[np.ndarray] = []
    row_dark: list[np.ndarray] = []
    for fraction in (0.12, 0.30, 0.48, 0.66, 0.84):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_count - 1, int(frame_count * fraction)))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(cv2.resize(frame, (sample_w, sample_h)), cv2.COLOR_BGR2GRAY)
        column_dark.append(np.mean(gray < 16, axis=0) >= 0.985)
        row_dark.append(np.mean(gray < 16, axis=1) >= 0.985)
    cap.release()
    if len(column_dark) < 3:
        return None

    def stable_edges(samples: list[np.ndarray]) -> tuple[int, int]:
        stable = np.mean(np.stack(samples), axis=0) >= 0.70
        left = 0
        while left < int(len(stable) * 0.45) and stable[left]:
            left += 1
        right = len(stable)
        while right > int(len(stable) * 0.55) and stable[right - 1]:
            right -= 1
        return left, len(stable) - right

    left, right = stable_edges(column_dark)
    top, bottom = stable_edges(row_dark)
    left = min(int(sample_w * 0.45), left + (1 if left else 0))
    right = min(int(sample_w * 0.45), right + (1 if right else 0))
    top = min(int(sample_h * 0.45), top + (1 if top else 0))
    bottom = min(int(sample_h * 0.45), bottom + (1 if bottom else 0))
    x, y = int(left * width / sample_w), int(top * height / sample_h)
    crop_w = width - int((left + right) * width / sample_w)
    crop_h = height - int((top + bottom) * height / sample_h)
    # Ignore small dark edges; a real bar must be substantial and symmetric.
    if left / sample_w < 0.06 or right / sample_w < 0.06 or (left + right) / sample_w < 0.20:
        x, crop_w = 0, width
    if top / sample_h < 0.06 or bottom / sample_h < 0.06 or (top + bottom) / sample_h < 0.20:
        y, crop_h = 0, height
    x &= ~1
    y &= ~1
    crop_w &= ~1
    crop_h &= ~1
    if crop_w < width * 0.30 or crop_h < height * 0.30 or (x == 0 and y == 0 and crop_w == width and crop_h == height):
        return None
    return x, y, crop_w, crop_h


def build_shuffle_frame_map(total_frames: int, fps: float, cfg: ShuffleConfig, rng: random.Random) -> list[int]:
    """
    Portado exacto del algoritmo de shuffle_frames_neighborhood_audio_sinMininterpolate.ps1:
    - Tramos normales probabilísticos [normal_min_sec, normal_max_sec]
    - Shuffle solo en frames impares dentro de ±neighborhood
    """
    frame_map = [0] * total_frames
    normal_until = -1

    for i in range(total_frames):
        if i <= normal_until:
            frame_map[i] = i
            continue

        start_normal = False
        if cfg.normal_enabled:
            chance_pct = rng.randint(0, 9999) / 100.0
            if chance_pct < cfg.normal_chance_pct:
                start_normal = True

        if start_normal:
            min_ms = int(round(cfg.normal_min_sec * 1000))
            max_ms = max(min_ms, int(round(cfg.normal_max_sec * 1000)))
            norm_ms = min_ms if max_ms == min_ms else rng.randint(min_ms, max_ms)
            norm_frames = max(1, int(round((norm_ms / 1000.0) * fps)))
            normal_until = min(total_frames - 1, i + norm_frames - 1)
            frame_map[i] = i
            continue

        if i % 2 != 0:
            lo = max(0, i - cfg.neighborhood)
            hi = min(total_frames - 1, i + cfg.neighborhood)
            frame_map[i] = rng.randint(lo, hi)
        else:
            frame_map[i] = i

    return frame_map


def _audio_frame_offset(frame_index: int, bytes_per_sec: int, fps: float) -> int:
    """Sample-aligned byte offset for a video-frame boundary in s16le audio."""
    offset = int(round(frame_index * bytes_per_sec / fps))
    return offset - (offset % 4)


def apply_shuffle_neighborhood(
    input_video: Path,
    output_video: Path,
    cfg: ShuffleConfig,
    seed: Optional[int] = None,
    *,
    _frame_count_override: Optional[int] = None,
    _count_retry: int = 0,
) -> Path:
    """
    Reordena fotogramas con una ventana deslizante, sin cargar el video completo en RAM.
    """
    if not cfg.enabled:
        shutil.copy2(input_video, output_video)
        return output_video

    ffmpeg, _ = require_ffmpeg()
    info = probe_video_info(input_video)
    fps = info["fps"]
    w, h = info["width"], info["height"]
    duration = info["duration"]
    if duration <= 0.1:
        shutil.copy2(input_video, output_video)
        return output_video

    rng = random.Random(seed)
    sample_rate = 48000
    channels = 2
    bytes_per_sec = sample_rate * channels * 2  # s16le

    with tempfile.TemporaryDirectory(prefix="shuffle_stream_") as tmp:
        tmp_dir = Path(tmp)
        raw_audio = tmp_dir / "audio.raw"
        mod_audio = tmp_dir / "audio_mod.raw"

        # 1. Extraer audio s16le (o generar silencio)
        if info["has_audio"]:
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(input_video), "-vn",
                 "-ac", str(channels), "-ar", str(sample_rate), "-f", "s16le", str(raw_audio)],
                check=True,
            )
            audio_bytes = raw_audio.read_bytes()
        else:
            est_bytes = max(4, int(duration * bytes_per_sec))
            est_bytes -= est_bytes % 4
            audio_bytes = b"\x00" * est_bytes

        # El mapa solo referencia el vecindario cercano; una ventana acotada evita OOM en Full HD.
        frame_bytes_len = w * h * 3
        if _frame_count_override is None:
            cap = cv2.VideoCapture(str(input_video))
            try:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            finally:
                cap.release()
        else:
            total_frames = _frame_count_override
        if total_frames <= 0:
            total_frames = max(1, int(round(duration * fps)))
        if total_frames < 4:
            if _frame_count_override is not None:
                raise RuntimeError(
                    f"El video solo contiene {total_frames} fotogramas decodificables; "
                    "no se puede aplicar el shuffle de forma segura."
                )
            shutil.copy2(input_video, output_video)
            return output_video
        frame_map = build_shuffle_frame_map(total_frames, fps, cfg, rng)

        # 3. Reconstruir audio exactamente alineado con frame_map
        max_len = len(audio_bytes)
        out_audio = bytearray(_audio_frame_offset(total_frames, bytes_per_sec, fps))
        for i, src_idx in enumerate(frame_map):
            src_start = _audio_frame_offset(src_idx, bytes_per_sec, fps)
            src_end = _audio_frame_offset(src_idx + 1, bytes_per_sec, fps)
            dst_start = _audio_frame_offset(i, bytes_per_sec, fps)
            dst_end = _audio_frame_offset(i + 1, bytes_per_sec, fps)
            expected_bytes = dst_end - dst_start
            audio_chunk = audio_bytes[src_start:min(src_end, max_len)]
            out_audio_chunk = audio_chunk[:expected_bytes].ljust(expected_bytes, b"\x00")
            out_audio[dst_start:dst_end] = out_audio_chunk
        mod_audio.write_bytes(out_audio)

        frame_cache: dict[int, bytes] = {}
        next_frame = 0
        frame_count_mismatch = False
        dec_proc = subprocess.Popen(
            [
                ffmpeg, "-v", "error", "-xerror", "-err_detect", "explode",
                "-i", str(input_video), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
            ],
            stdout=subprocess.PIPE,
        )
        enc_proc: Optional[subprocess.Popen] = None
        try:
            assert dec_proc.stdout is not None
            # 4. Escribir video reordenado directo a ffmpeg stdin
            enc_proc = subprocess.Popen(
                [
                    ffmpeg, "-y", "-v", "error",
                    "-f", "s16le", "-ar", str(sample_rate), "-ac", str(channels), "-i", str(mod_audio),
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k", "-shortest",
                    str(output_video),
                ],
                stdin=subprocess.PIPE,
            )
            assert enc_proc.stdin is not None
            for idx in range(total_frames):
                decode_through = min(total_frames - 1, idx + cfg.neighborhood)
                while next_frame <= decode_through:
                    chunk = dec_proc.stdout.read(frame_bytes_len)
                    if len(chunk) != frame_bytes_len:
                        frame_count_mismatch = True
                        break
                    frame_cache[next_frame] = chunk
                    next_frame += 1
                if frame_count_mismatch:
                    break
                earliest_needed = max(0, idx - cfg.neighborhood)
                for old_frame in [n for n in frame_cache if n < earliest_needed]:
                    del frame_cache[old_frame]
                source_frame = frame_map[idx]
                try:
                    enc_proc.stdin.write(frame_cache[source_frame])
                except KeyError as exc:
                    raise RuntimeError(f"El mapa de shuffle pidió un fotograma fuera de la ventana: {source_frame}.") from exc
            enc_proc.stdin.close()
            dec_proc.stdout.close()
            dec_ret = dec_proc.wait()
            ret = enc_proc.wait()
        finally:
            for stream in (enc_proc.stdin if enc_proc is not None else None, dec_proc.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        # Closing an encoder pipe after BrokenPipeError can fail again.
                        pass
            for proc in (dec_proc, enc_proc):
                if proc is None:
                    continue
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    proc.wait()
        if dec_ret != 0:
            raise RuntimeError(f"FFmpeg decode shuffle falló con código {dec_ret}")
        if ret != 0:
            raise RuntimeError(f"FFmpeg shuffle encode falló con código {ret}")
        if frame_count_mismatch:
            min_frames_for_retry = max(4, total_frames - max(3, int(total_frames * 0.01)))
            if _count_retry or next_frame < min_frames_for_retry:
                raise RuntimeError(
                    f"FFmpeg entregó muchos menos fotogramas de los esperados "
                    f"({next_frame}/{total_frames}; mínimo aceptable {min_frames_for_retry})."
                )
            output_video.unlink(missing_ok=True)
            return apply_shuffle_neighborhood(
                input_video,
                output_video,
                cfg,
                seed=seed,
                _frame_count_override=next_frame,
                _count_retry=_count_retry + 1,
            )

    return output_video


@dataclass
class TapeSegment:
    start: float
    end: float
    direction: int  # 1 | -1
    speed: float


def _build_atempo_chain(input_label: str, output_label: str, speed: float) -> list[str]:
    parts: list[str] = []
    factor = speed
    chain = input_label
    n = 0
    while factor > 2.0:
        nxt = f"{output_label}_at{n}"
        parts.append(f"{chain}atempo=2.0[{nxt}]")
        chain = f"[{nxt}]"
        factor /= 2.0
        n += 1
    while factor < 0.5:
        nxt = f"{output_label}_at{n}"
        parts.append(f"{chain}atempo=0.5[{nxt}]")
        chain = f"[{nxt}]"
        factor /= 0.5
        n += 1
    parts.append(f"{chain}atempo={factor:.6f}[{output_label}]")
    return parts


def build_boomerang_segments(duration: float, locura: float, rng: random.Random) -> list[TapeSegment]:
    """
    Portado exacto del recorrido de cinta de BOOMERANG.ps1.
    """
    L = max(0.0, min(100.0, locura)) / 100.0
    mean_seg = 1.65 - (1.05 * L)
    min_seg = max(0.14, mean_seg * 0.38)
    max_seg = max(min_seg + 0.04, mean_seg * 2.15)
    change_dir_prob = 0.015 + (0.66 * L)
    min_speed = 1.0 - (0.68 * L)
    max_speed = 1.0 + (2.70 * L)
    normal_prob = 0.55 - (0.35 * L)

    segments: list[TapeSegment] = []
    pos = 0.0
    direction = 1
    planned = 0.0
    target = duration
    max_segments = max(200, int(math.ceil(duration * 8.0)))

    while planned < (target - 0.001) and len(segments) < max_segments:
        seg_len = min_seg + rng.random() * (max_seg - min_seg)
        remaining_src = (duration - pos) if direction > 0 else pos

        if remaining_src <= 0.025:
            direction = -direction
            remaining_src = (duration - pos) if direction > 0 else pos
            if remaining_src <= 0.025:
                break

        if segments and rng.random() < change_dir_prob:
            direction = -direction
            remaining_src = (duration - pos) if direction > 0 else pos
            if remaining_src <= 0.025:
                direction = -direction
                remaining_src = (duration - pos) if direction > 0 else pos

        seg_len = min(seg_len, remaining_src)
        if seg_len < 0.025:
            continue

        if rng.random() < normal_prob or min_speed >= max_speed:
            speed = 1.0
        else:
            u = rng.random()
            speed = math.exp(math.log(min_speed) + u * (math.log(max_speed) - math.log(min_speed)))
            speed = max(min_speed, min(max_speed, speed))

        remaining_out = target - planned
        seg_len = min(seg_len, remaining_out * speed)
        if seg_len < 0.025:
            break

        if direction > 0:
            start, end = pos, pos + seg_len
            pos = end
        else:
            start, end = pos - seg_len, pos
            pos = start

        segments.append(TapeSegment(max(0.0, start), min(duration, end), direction, speed))
        planned += seg_len / speed
        if pos <= 0.0001:
            pos = 0.0
        if pos >= duration - 0.0001:
            pos = duration

    return segments


def apply_boomerang_dj(
    input_video: Path,
    output_video: Path,
    cfg: BoomerangConfig,
    seed: Optional[int] = None,
) -> Path:
    """
    Aplica el efecto DJ / Boomerang en clips por lotes seguros para evitar OOM de reverse en RAM.
    """
    if not cfg.enabled or cfg.locura <= 0.5:
        shutil.copy2(input_video, output_video)
        return output_video

    ffmpeg, _ = require_ffmpeg()
    info = probe_video_info(input_video)
    duration = info["duration"]
    has_audio = info["has_audio"]
    if duration < 0.8:
        shutil.copy2(input_video, output_video)
        return output_video

    rng = random.Random(seed)
    segments = build_boomerang_segments(duration, cfg.locura, rng)
    if not segments:
        shutil.copy2(input_video, output_video)
        return output_video

        # Procesar por bloques acotados para evitar que FFmpeg reverse consuma demasiada RAM.
    with tempfile.TemporaryDirectory(prefix="boomerang_dj_") as tmp:
        tmp_dir = Path(tmp)
        chunk_files: list[Path] = []
        batch_size = 10
        help_result = subprocess.run(
            [ffmpeg, "-hide_banner", "-h", "full"], capture_output=True,
            text=True, encoding="utf-8", errors="replace", check=False,
        )
        supports_fps_mode = "-fps_mode" in (help_result.stdout + help_result.stderr)
        filter_option = "-filter_complex" if supports_fps_mode else "-filter_complex_script"
        fps_options = ["-fps_mode", "cfr"] if supports_fps_mode else ["-vsync", "1"]

        for b_idx in range(0, len(segments), batch_size):
            batch = segments[b_idx : b_idx + batch_size]
            filters: list[str] = []
            v_labels: list[str] = []
            a_labels: list[str] = []

            for i, s in enumerate(batch):
                v_out = f"v{i}out"
                v_labels.append(f"[{v_out}]")
                if s.direction > 0:
                    filters.append(f"[0:v]trim=start={s.start:.6f}:end={s.end:.6f},setpts=(PTS-STARTPTS)/{s.speed:.6f}[{v_out}]")
                else:
                    filters.append(f"[0:v]trim=start={s.start:.6f}:end={s.end:.6f},setpts=PTS-STARTPTS,reverse,setpts=(PTS-STARTPTS)/{s.speed:.6f}[{v_out}]")

                if has_audio:
                    a_in = f"a{i}trim"
                    a_out = f"a{i}"
                    a_labels.append(f"[{a_out}]")
                    filters.append(f"[0:a]atrim=start={s.start:.6f}:end={s.end:.6f},asetpts=PTS-STARTPTS[{a_in}]")
                    if s.direction < 0:
                        a_rev = f"a{i}rev"
                        filters.append(f"[{a_in}]areverse[{a_rev}]")
                        filters.extend(_build_atempo_chain(f"[{a_rev}]", a_out, s.speed))
                    else:
                        filters.extend(_build_atempo_chain(f"[{a_in}]", a_out, s.speed))

            if has_audio:
                inter = "".join(v_labels[i] + a_labels[i] for i in range(len(batch)))
                filters.append(f"{inter}concat=n={len(batch)}:v=1:a=1[vfinal][afinal]")
            else:
                filters.append(f"{''.join(v_labels)}concat=n={len(batch)}:v=1:a=0[vfinal]")

            filter_file = tmp_dir / f"filters_{b_idx}.txt"
            filter_file.write_text(";\n".join(filters), encoding="utf-8")

            chunk_mp4 = tmp_dir / f"chunk_{b_idx:04d}.mp4"
            cmd = [
                ffmpeg, "-hide_banner", "-v", "error", "-y",
                "-i", str(input_video),
                filter_option, ";".join(filters) if supports_fps_mode else str(filter_file),
                "-map", "[vfinal]",
            ]
            if has_audio:
                cmd += ["-map", "[afinal]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
            cmd += [
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "16",
                *fps_options, "-r", str(info["fps"]),
                str(chunk_mp4),
            ]
            subprocess.run(cmd, check=True)
            chunk_files.append(chunk_mp4)

        if len(chunk_files) == 1:
            shutil.copy2(chunk_files[0], output_video)
        else:
            concat_txt = tmp_dir / "concat.txt"
            concat_txt.write_text(
                "\n".join(f"file '{c.as_posix()}'" for c in chunk_files), encoding="utf-8"
            )
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
                 "-c:a", "aac", "-b:a", "192k", str(output_video)],
                check=True,
            )

    return output_video
