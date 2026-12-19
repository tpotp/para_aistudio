import asyncio
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading

try:
    import cv2
except Exception:
    cv2 = None

try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video
except Exception:
    AdaptiveDetector = None
    ContentDetector = None
    SceneManager = None
    open_video = None

try:
    from aiohttp import web
    from server import PromptServer
except Exception:
    web = None
    PromptServer = None


_PROBE_CACHE = {}
_SCENE_CACHE = {}
_CACHE_LOCK = threading.Lock()
_DISK_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".scene_cache")


def resolve_video_path(raw_path: str) -> str:
    if not isinstance(raw_path, str):
        return ""
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        return ""

    if os.path.isfile(cleaned):
        return os.path.abspath(cleaned)

    if folder_paths is not None:
        try:
            annotated = folder_paths.get_annotated_filepath(cleaned)
            if annotated and os.path.isfile(annotated):
                return os.path.abspath(annotated)
        except Exception:
            pass

        for getter in (folder_paths.get_input_directory, folder_paths.get_output_directory):
            try:
                candidate = os.path.join(getter(), cleaned)
                if os.path.isfile(candidate):
                    return os.path.abspath(candidate)
            except Exception:
                pass

    return ""


def _find_ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    if imageio_ffmpeg is not None:
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            sibling = os.path.join(
                os.path.dirname(ffmpeg_exe),
                "ffprobe.exe" if os.name == "nt" else "ffprobe",
            )
            if os.path.isfile(sibling):
                return sibling
        except Exception:
            pass
    return ""


def _parse_rate(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except Exception:
            return 0.0
    try:
        return float(rate_str)
    except Exception:
        return 0.0


def _probe_with_ffprobe(path: str):
    ffprobe = _find_ffprobe()
    if not ffprobe:
        return 0.0, 0, 0.0
    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return 0.0, 0, 0.0
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        stream = streams[0] if streams else {}
        fmt = data.get("format") or {}

        fps = _parse_rate(stream.get("avg_frame_rate", "")) or _parse_rate(
            stream.get("r_frame_rate", "")
        )
        duration = 0.0
        for val in (stream.get("duration"), fmt.get("duration")):
            if val is not None:
                try:
                    duration = float(val)
                    if duration > 0:
                        break
                except Exception:
                    pass

        frames = 0
        if stream.get("nb_frames") is not None:
            try:
                frames = int(stream["nb_frames"])
            except Exception:
                frames = 0

        if frames <= 0 and duration > 0 and fps > 0:
            frames = int(round(duration * fps))
        if duration <= 0 and frames > 0 and fps > 0:
            duration = frames / fps
        return float(fps), int(frames), float(duration)
    except Exception:
        return 0.0, 0, 0.0


def _probe_with_cv2(path: str):
    if cv2 is None:
        return 0.0, 0, 0.0
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return 0.0, 0, 0.0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frames / fps) if (fps > 0 and frames > 0) else 0.0
        return fps, frames, duration
    except Exception:
        return 0.0, 0, 0.0
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def probe_video_file(raw_path: str) -> dict:
    resolved = resolve_video_path(raw_path)
    if not resolved:
        return {"ok": False, "error": "Video file not found"}

    try:
        st = os.stat(resolved)
        cache_key = (resolved, st.st_mtime_ns, st.st_size)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}

    with _CACHE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    fps, frames, duration = _probe_with_cv2(resolved)
    if fps <= 0 or frames <= 0 or duration <= 0:
        ff_fps, ff_frames, ff_dur = _probe_with_ffprobe(resolved)
        if fps <= 0:
            fps = ff_fps
        if frames <= 0:
            frames = ff_frames
        if duration <= 0:
            duration = ff_dur

    if frames <= 0 and duration > 0 and fps > 0:
        frames = int(round(duration * fps))
    if duration <= 0 and frames > 0 and fps > 0:
        duration = frames / fps

    if frames <= 0 or fps <= 0:
        return {
            "ok": False,
            "error": "Could not read fps/frame_count from video",
            "path": resolved,
        }

    result = {
        "ok": True,
        "path": resolved,
        "source_fps": float(fps),
        "source_frame_count": int(frames),
        "source_duration": float(duration),
    }
    with _CACHE_LOCK:
        if len(_PROBE_CACHE) > 256:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[cache_key] = dict(result)
    return result


def ltx_align_frames(frame_count: int) -> int:
    n = max(1, int(frame_count))
    return ((n - 1 + 7) // 8) * 8 + 1


def _disk_cache_path(cache_key) -> str:
    digest = hashlib.sha1(json.dumps(cache_key, sort_keys=True).encode("utf-8")).hexdigest()
    return os.path.join(_DISK_CACHE_DIR, f"scenes_{digest}.json")


def detect_scene_cuts(
    raw_path: str,
    detector: str = "Adaptive",
    adaptive_threshold: float = 3.0,
    content_threshold: float = 27.0,
    min_scene_len: int = 15,
    force_refresh: bool = False,
) -> dict:
    """Detect scene cut boundaries in a video and cache results on memory + disk."""
    probe = probe_video_file(raw_path)
    if not probe.get("ok"):
        return probe

    resolved = probe["path"]
    st = os.stat(resolved)
    det_name = "Content" if str(detector).lower() == "content" else "Adaptive"
    a_thr = round(max(0.1, float(adaptive_threshold or 3.0)), 4)
    c_thr = round(max(0.1, float(content_threshold or 27.0)), 4)
    min_len = max(1, int(min_scene_len or 1))

    cache_key = (
        resolved,
        int(st.st_mtime_ns),
        int(st.st_size),
        det_name,
        a_thr if det_name == "Adaptive" else c_thr,
        min_len,
    )

    if not force_refresh:
        with _CACHE_LOCK:
            mem_hit = _SCENE_CACHE.get(cache_key)
        if mem_hit is not None:
            return dict(mem_hit)

        disk_file = _disk_cache_path(cache_key)
        if os.path.isfile(disk_file):
            try:
                with open(disk_file, "r", encoding="utf-8") as f:
                    disk_hit = json.load(f)
                if isinstance(disk_hit, dict) and disk_hit.get("ok"):
                    with _CACHE_LOCK:
                        _SCENE_CACHE[cache_key] = dict(disk_hit)
                    return dict(disk_hit)
            except Exception:
                pass

    if open_video is None or SceneManager is None:
        return {
            "ok": False,
            "error": "scenedetect package is not installed in ComfyUI Python environment",
        }

    video = open_video(resolved)
    scene_manager = SceneManager()
    scene_manager.auto_downscale = True
    if det_name == "Content":
        scene_manager.add_detector(ContentDetector(threshold=c_thr, min_scene_len=min_len))
    else:
        scene_manager.add_detector(
            AdaptiveDetector(adaptive_threshold=a_thr, min_scene_len=min_len)
        )

    scene_manager.detect_scenes(video=video)
    scene_list = scene_manager.get_scene_list(start_in_scene=True)

    # Extract actual decoded frame count from video if available
    actual_frames = probe["source_frame_count"]
    try:
        dur_tc = getattr(video, "duration", None)
        if dur_tc is not None and dur_tc.get_frames() > 0:
            actual_frames = int(dur_tc.get_frames())
    except Exception:
        pass

    cuts = []
    for i in range(1, len(scene_list)):
        start_tc, _ = scene_list[i]
        frame_num = int(start_tc.get_frames())
        sec = float(start_tc.get_seconds())
        if 0 < frame_num < actual_frames:
            if not cuts or frame_num > cuts[-1]["frame"]:
                cuts.append({"frame": frame_num, "sec": round(sec, 6)})

    result = {
        "ok": True,
        "path": resolved,
        "source_fps": float(probe["source_fps"]),
        "source_frame_count": int(actual_frames),
        "source_duration": float(actual_frames / probe["source_fps"])
        if probe["source_fps"] > 0
        else float(probe["source_duration"]),
        "detector": det_name,
        "cuts": cuts,
    }

    with _CACHE_LOCK:
        if len(_SCENE_CACHE) > 64:
            _SCENE_CACHE.clear()
        _SCENE_CACHE[cache_key] = dict(result)

    try:
        os.makedirs(_DISK_CACHE_DIR, exist_ok=True)
        with open(_disk_cache_path(cache_key), "w", encoding="utf-8") as f:
            json.dump(result, f)
    except Exception:
        pass

    return result


def split_scenes_into_batches(
    total_frames: int,
    fps: float,
    cut_frames: list,
    max_frames_per_batch: int = 145,
    long_scene_overlap: int = 22,
    scene_overlap: int = 0,
) -> dict:
    """
    Build scene list and inference batch schedule.

    - Each detected scene is a single inference batch when frame_count <= max_frames_per_batch,
      with overlap = scene_overlap (default 0) across scene cuts.
    - When a scene exceeds max_frames_per_batch, it is split into blocks of at most
      max_frames_per_batch with overlap = long_scene_overlap (default 22) between blocks
      of that same scene, while keeping scene-boundary overlap = scene_overlap (0).
    """
    total = max(1, int(total_frames))
    eff_fps = float(fps) if fps and fps > 0 else 24.0
    max_fpb = max(1, int(max_frames_per_batch or 145))
    long_ov = max(0, min(int(long_scene_overlap if long_scene_overlap is not None else 22), max_fpb - 1))
    sc_ov = max(0, min(int(scene_overlap if scene_overlap is not None else 0), max_fpb - 1))

    clean_cuts = sorted({int(c) for c in (cut_frames or []) if 0 < int(c) < total})
    boundaries = [0] + clean_cuts + [total]

    scenes = []
    batches = []

    for s_idx in range(len(boundaries) - 1):
        s_start = boundaries[s_idx]
        s_end = boundaries[s_idx + 1]
        s_len = s_end - s_start
        if s_len <= 0:
            continue

        scene_num = len(scenes) + 1
        scene_blocks = []

        if s_len <= max_fpb:
            scene_blocks.append((s_start, s_end))
        else:
            stride = max(1, max_fpb - long_ov)
            pos = s_start
            while pos < s_end:
                b_end = min(s_end, pos + max_fpb)
                scene_blocks.append((pos, b_end))
                if b_end >= s_end:
                    break
                pos += stride

        num_blocks = len(scene_blocks)
        scenes.append(
            {
                "scene_index": scene_num,
                "start_frame": s_start,
                "end_frame": s_end,
                "frame_count": s_len,
                "start_sec": round(s_start / eff_fps, 3),
                "end_sec": round(s_end / eff_fps, 3),
                "num_blocks": num_blocks,
                "is_split": num_blocks > 1,
            }
        )

        for blk_idx, (b_start, b_end) in enumerate(scene_blocks):
            b_len = b_end - b_start
            batches.append(
                {
                    "batch_index": len(batches) + 1,
                    "scene_index": scene_num,
                    "block_index": blk_idx + 1,
                    "blocks_in_scene": num_blocks,
                    "start_frame": b_start,
                    "end_frame": b_end,
                    "frame_count": b_len,
                    "ltx_frames": ltx_align_frames(b_len),
                    "start_sec": round(b_start / eff_fps, 3),
                    "end_sec": round(b_end / eff_fps, 3),
                    "prev_overlap": 0,
                    "next_overlap": 0,
                }
            )

    # Wire transition overlaps between adjacent batches
    for i in range(len(batches) - 1):
        curr_b = batches[i]
        next_b = batches[i + 1]
        if curr_b["scene_index"] == next_b["scene_index"]:
            ov = min(long_ov, curr_b["frame_count"] - 1, next_b["frame_count"] - 1)
            ov = max(0, ov)
            curr_b["next_overlap"] = ov
            next_b["prev_overlap"] = ov
        else:
            if sc_ov > 0:
                eff_sc_ov = min(sc_ov, curr_b["frame_count"] - 1, max_fpb - next_b["frame_count"])
                eff_sc_ov = max(0, eff_sc_ov)
                if eff_sc_ov > 0:
                    next_b["start_frame"] -= eff_sc_ov
                    next_b["frame_count"] += eff_sc_ov
                    next_b["ltx_frames"] = ltx_align_frames(next_b["frame_count"])
                    next_b["start_sec"] = round(next_b["start_frame"] / eff_fps, 3)
                    curr_b["next_overlap"] = eff_sc_ov
                    next_b["prev_overlap"] = eff_sc_ov

    return {
        "total_frames": total,
        "fps": round(eff_fps, 4),
        "duration": round(total / eff_fps, 4),
        "max_frames_per_batch": max_fpb,
        "long_scene_overlap": long_ov,
        "scene_overlap": sc_ov,
        "total_scenes": len(scenes),
        "total_batches": len(batches),
        "scenes": scenes,
        "batches": batches,
    }


def build_scene_schedule(
    raw_path: str,
    max_frames_per_batch: int = 145,
    long_scene_overlap: int = 22,
    scene_overlap: int = 0,
    detector: str = "Adaptive",
    adaptive_threshold: float = 3.0,
    content_threshold: float = 27.0,
    min_scene_len: int = 15,
    force_rate: float = 0.0,
    frame_load_cap: int = 0,
    start_time: float = 0.0,
    force_refresh: bool = False,
) -> dict:
    """Detect scenes for raw_path and compute the loaded-timeline batch schedule."""
    det = detect_scene_cuts(
        raw_path=raw_path,
        detector=detector,
        adaptive_threshold=adaptive_threshold,
        content_threshold=content_threshold,
        min_scene_len=min_scene_len,
        force_refresh=force_refresh,
    )
    if not det.get("ok"):
        return det

    s_fps = float(det["source_fps"])
    s_frames = int(det["source_frame_count"])
    s_dur = float(det["source_duration"])
    f_rate = max(0.0, float(force_rate or 0.0))
    t_start = max(0.0, float(start_time or 0.0))
    cap = max(0, int(frame_load_cap or 0))

    if f_rate > 0:
        loaded_fps = f_rate
        loaded_frames = max(1, int(math.floor(max(0.0, s_dur - t_start) * f_rate)))
    else:
        loaded_fps = s_fps
        if t_start > 0:
            loaded_frames = max(1, int(math.floor(max(0.0, s_dur - t_start) * s_fps)))
        else:
            loaded_frames = s_frames

    if cap > 0:
        loaded_frames = min(loaded_frames, cap)

    cut_frames = []
    for c in det.get("cuts", []):
        if f_rate == 0.0 and t_start == 0.0:
            f_idx = int(c["frame"])
        else:
            f_idx = int(round((float(c["sec"]) - t_start) * loaded_fps))
        if 0 < f_idx < loaded_frames:
            cut_frames.append(f_idx)

    plan = split_scenes_into_batches(
        total_frames=loaded_frames,
        fps=loaded_fps,
        cut_frames=cut_frames,
        max_frames_per_batch=max_frames_per_batch,
        long_scene_overlap=long_scene_overlap,
        scene_overlap=scene_overlap,
    )
    return {
        "ok": True,
        "path": det["path"],
        "source_fps": round(s_fps, 4),
        "source_frame_count": s_frames,
        "source_duration": round(s_dur, 4),
        "loaded_fps": plan["fps"],
        "loaded_frame_count": plan["total_frames"],
        "loaded_duration": plan["duration"],
        "detector": det["detector"],
        "max_frames_per_batch": plan["max_frames_per_batch"],
        "long_scene_overlap": plan["long_scene_overlap"],
        "scene_overlap": plan["scene_overlap"],
        "total_scenes": plan["total_scenes"],
        "total_batches": plan["total_batches"],
        "scenes": plan["scenes"],
        "batches": plan["batches"],
    }


if getattr(PromptServer, "instance", None) is not None and web is not None:
    @PromptServer.instance.routes.post("/vhs_scene_batch/detect")
    async def vhs_scene_batch_detect(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

        video = body.get("video", "")
        result = await asyncio.to_thread(
            build_scene_schedule,
            video,
            max_frames_per_batch=body.get("max_frames_per_batch", 145),
            long_scene_overlap=body.get("long_scene_overlap", 22),
            scene_overlap=body.get("scene_overlap", 0),
            detector=body.get("detector", "Adaptive"),
            adaptive_threshold=body.get("adaptive_threshold", 3.0),
            content_threshold=body.get("content_threshold", 27.0),
            min_scene_len=body.get("min_scene_len", 15),
            force_rate=body.get("force_rate", 0.0),
            frame_load_cap=body.get("frame_load_cap", 0),
            start_time=body.get("start_time", 0.0),
            force_refresh=bool(body.get("force_refresh", False)),
        )
        return web.json_response(result)
