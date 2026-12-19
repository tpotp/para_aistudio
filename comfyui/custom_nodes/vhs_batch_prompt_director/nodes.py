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
    from aiohttp import web
    from server import PromptServer
except Exception:
    web = None
    PromptServer = None


_PROBE_CACHE = {}
_PROBE_LOCK = threading.Lock()


def _resolve_video_path(raw_path: str) -> str:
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

        try:
            in_dir = folder_paths.get_input_directory()
            candidate = os.path.join(in_dir, cleaned)
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
        except Exception:
            pass

        try:
            out_dir = folder_paths.get_output_directory()
            candidate = os.path.join(out_dir, cleaned)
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
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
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
    resolved = _resolve_video_path(raw_path)
    if not resolved:
        return {"ok": False, "error": "Video file not found"}

    try:
        st = os.stat(resolved)
        cache_key = (resolved, st.st_mtime_ns, st.st_size)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}

    with _PROBE_LOCK:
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
        "source_fps": round(fps, 4),
        "source_frame_count": int(frames),
        "source_duration": round(duration, 4),
    }
    with _PROBE_LOCK:
        if len(_PROBE_CACHE) > 256:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[cache_key] = dict(result)
    return result


def compute_loaded_video_stats(
    source_fps: float,
    source_frame_count: int,
    source_duration: float,
    force_rate: float = 0.0,
    skip_first_frames: int = 0,
    select_every_nth: int = 1,
    frame_load_cap: int = 0,
) -> dict:
    s_fps = max(0.0, float(source_fps or 0.0))
    s_frames = max(0, int(source_frame_count or 0))
    s_dur = max(0.0, float(source_duration or 0.0))
    if s_dur <= 0 and s_fps > 0 and s_frames > 0:
        s_dur = s_frames / s_fps

    f_rate = max(0.0, float(force_rate or 0.0))
    skip = max(0, int(skip_first_frames or 0))
    nth = max(1, int(select_every_nth or 1))
    cap = max(0, int(frame_load_cap or 0))

    if f_rate > 0 and s_dur > 0:
        loaded_fps = f_rate
        effective_frames = max(1, int(math.floor(s_dur * f_rate)))
    else:
        loaded_fps = s_fps
        effective_frames = s_frames

    effective_frames = max(0, effective_frames - skip)
    if nth > 1:
        effective_frames = int(math.ceil(effective_frames / nth))
        loaded_fps = loaded_fps / nth

    if cap > 0:
        effective_frames = min(effective_frames, cap)

    loaded_duration = (effective_frames / loaded_fps) if loaded_fps > 0 else 0.0
    return {
        "loaded_fps": round(loaded_fps, 4),
        "loaded_frame_count": int(effective_frames),
        "loaded_duration": round(loaded_duration, 4),
    }


if PromptServer is not None and web is not None:
    @PromptServer.instance.routes.post("/vhs_batch_prompts/probe")
    async def vhs_batch_prompts_probe(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

        video = body.get("video", "")
        probe = probe_video_file(video)
        if not probe.get("ok"):
            return web.json_response(probe)

        loaded = compute_loaded_video_stats(
            source_fps=probe["source_fps"],
            source_frame_count=probe["source_frame_count"],
            source_duration=probe["source_duration"],
            force_rate=body.get("force_rate", 0.0),
            skip_first_frames=body.get("skip_first_frames", 0),
            select_every_nth=body.get("select_every_nth", 1),
            frame_load_cap=body.get("frame_load_cap", 0),
        )
        return web.json_response({**probe, **loaded})


def _parse_prompts_json(raw: str):
    if not isinstance(raw, str):
        return [""]
    text = raw.strip()
    if not text:
        return [""]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            prompts = [str(x) if x is not None else "" for x in parsed]
            return prompts if prompts else [""]
        if isinstance(parsed, dict) and isinstance(parsed.get("prompts"), list):
            prompts = [str(x) if x is not None else "" for x in parsed["prompts"]]
            active_count = parsed.get("active_count", len(prompts))
            try:
                active_count = max(1, int(active_count))
            except Exception:
                active_count = max(1, len(prompts))
            if len(prompts) < active_count:
                prompts.extend([""] * (active_count - len(prompts)))
            return prompts[:active_count] if active_count > 0 else [""]
    except Exception:
        pass

    if "\n---\n" in raw:
        parts = [p.strip() for p in raw.split("\n---\n")]
        return parts if parts else [""]
    if "#" in raw:
        parts = [p.strip() for p in raw.split("#")]
        return parts if parts else [""]
    return [raw]


def _resolve_empty_prompts(prompts: list, mode: str) -> list:
    if mode != "reuse_previous":
        return prompts
    resolved = []
    last_non_empty = ""
    for p in prompts:
        if isinstance(p, str) and p.strip():
            last_non_empty = p
            resolved.append(p)
        else:
            resolved.append(last_non_empty)
    return resolved


class VHSBatchPromptDirector:
    """
    Calcula la cantidad de batches de un video para VHS_BatchManager,
    expone un prompt positivo por batch en el canvas de forma dinámica,
    y entrega el prompt correspondiente en cada requeue durante la ejecución.
    """

    CATEGORY = "VHS/prompt"
    FUNCTION = "get_batch_prompt"
    RETURN_TYPES = ("STRING", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "batch_index", "total_batches", "status")

    _STATE_LOCK = threading.Lock()
    _RUN_STATES = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames_per_batch": (
                    "INT",
                    {"default": 121, "min": 1, "max": 100000, "step": 1},
                ),
                "overlap": (
                    "INT",
                    {"default": 22, "min": 0, "max": 100000, "step": 1},
                ),
                "fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01},
                ),
                "duration_sec": (
                    "FLOAT",
                    {"default": 10.0, "min": 0.0, "max": 86400.0, "step": 0.01},
                ),
                "total_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 10000000,
                        "step": 1,
                        "tooltip": "Si es > 0, tiene prioridad sobre duration_sec * fps.",
                    },
                ),
                "auto_sync_from_vhs": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Sincroniza automáticamente frames_per_batch, overlap, fps, duración y frames desde VHS_BatchManager / VHS_LoadVideo.",
                    },
                ),
                "on_overflow": (["hold_last", "loop"], {"default": "hold_last"}),
                "on_empty_prompt": (
                    ["reuse_previous", "allow_empty"],
                    {"default": "reuse_previous"},
                ),
                "prompts_json": (
                    "STRING",
                    {
                        "default": '{"prompts":[""],"active_count":1}',
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "meta_batch": ("VHS_BatchManager",),
                "video_info": ("VHS_VIDEOINFO",),
                "reset": ("BOOLEAN", {"default": False}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Fuerza la re-evaluación en cada requeue de VHS_BatchManager
        return float("nan")

    def get_batch_prompt(
        self,
        frames_per_batch,
        overlap,
        fps,
        duration_sec,
        total_frames,
        auto_sync_from_vhs,
        on_overflow,
        on_empty_prompt,
        prompts_json,
        meta_batch=None,
        video_info=None,
        reset=False,
        unique_id=None,
    ):
        if on_overflow not in ("hold_last", "loop"):
            on_overflow = "hold_last"
        if on_empty_prompt not in ("reuse_previous", "allow_empty"):
            on_empty_prompt = "reuse_previous"

        fpb = max(1, int(frames_per_batch or 1))
        ov = max(0, min(int(overlap or 0), fpb - 1))

        if meta_batch is not None:
            if hasattr(meta_batch, "frames_per_batch") and meta_batch.frames_per_batch > 0:
                fpb = int(meta_batch.frames_per_batch)
            if hasattr(meta_batch, "overlap"):
                ov = max(0, min(int(meta_batch.overlap), fpb - 1))

        raw_prompts = _parse_prompts_json(prompts_json)
        prompts = _resolve_empty_prompts(raw_prompts, on_empty_prompt)
        if not prompts:
            prompts = [""]

        # Estimar frames totales para información en status
        eff_frames = int(total_frames or 0)
        if meta_batch is not None and getattr(meta_batch, "total_frames", float("inf")) != float("inf"):
            eff_frames = int(round(meta_batch.total_frames))
        elif isinstance(video_info, dict):
            s_frames = int(video_info.get("loaded_frame_count") or video_info.get("source_frame_count") or 0)
            if s_frames > 0:
                eff_frames = s_frames
        if eff_frames <= 0 and duration_sec > 0 and fps > 0:
            eff_frames = int(round(float(duration_sec) * float(fps)))

        stride = max(1, fpb - ov)
        if meta_batch is not None and hasattr(meta_batch, "calculate_total_batches"):
            calc_b = meta_batch.calculate_total_batches()
            estimated_batches = calc_b if calc_b is not None else max(1, math.ceil((eff_frames - ov) / stride) if eff_frames > fpb else 1)
        else:
            estimated_batches = max(1, math.ceil((eff_frames - ov) / stride) if eff_frames > fpb else 1) if eff_frames > 0 else len(prompts)

        total_batches = len(prompts)
        node_key = str(unique_id or "default")

        with VHSBatchPromptDirector._STATE_LOCK:
            state = VHSBatchPromptDirector._RUN_STATES.get(node_key)

            if meta_batch is not None:
                requeue = getattr(meta_batch, "current_requeue", None)
                inputs_obj = getattr(meta_batch, "inputs", None)
                outputs_obj = getattr(meta_batch, "outputs", None)

                # Si requeue es 0, es garantizado un nuevo Run
                is_first_batch = (requeue == 0)

                same_run = (
                    not is_first_batch
                    and state is not None
                    and not reset
                    and state.get("mode") == "meta_batch"
                    and (state.get("meta_ref") is meta_batch or state.get("inputs_ref") is inputs_obj or state.get("outputs_ref") is outputs_obj)
                )

                if not same_run:
                    batch_idx_0 = 0
                    state = {
                        "mode": "meta_batch",
                        "meta_ref": meta_batch,
                        "inputs_ref": inputs_obj,
                        "outputs_ref": outputs_obj,
                        "batch_idx": 0,
                    }
                else:
                    batch_idx_0 = state["batch_idx"] + 1
                    state["batch_idx"] = batch_idx_0
                VHSBatchPromptDirector._RUN_STATES[node_key] = state
            else:
                if state is None or reset or state.get("mode") != "standalone":
                    batch_idx_0 = 0
                    state = {"mode": "standalone", "batch_idx": 0}
                else:
                    batch_idx_0 = state["batch_idx"] + 1
                    state["batch_idx"] = batch_idx_0
                VHSBatchPromptDirector._RUN_STATES[node_key] = state

        if on_overflow == "loop":
            prompt_idx = batch_idx_0 % total_batches
        else:
            prompt_idx = min(batch_idx_0, total_batches - 1)

        selected_prompt = prompts[prompt_idx]

        start_f = batch_idx_0 * stride
        end_f = min(eff_frames - 1, start_f + fpb - 1) if eff_frames > 0 else (start_f + fpb - 1)
        status = (
            f"Batch {batch_idx_0 + 1}/{estimated_batches} | "
            f"Prompt #{prompt_idx + 1}/{total_batches} | "
            f"Frames {start_f}-{end_f}"
        )

        return (selected_prompt, batch_idx_0 + 1, total_batches, status)


NODE_CLASS_MAPPINGS = {
    "VHSBatchPromptDirector": VHSBatchPromptDirector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VHSBatchPromptDirector": "VHS Batch Prompt Director 🎬",
}
