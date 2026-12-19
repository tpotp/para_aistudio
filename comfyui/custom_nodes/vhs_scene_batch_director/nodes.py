import importlib
import itertools
import json
import os
import sys
import threading

import numpy as np
import torch

from .scene_planner import (
    build_scene_schedule,
    ltx_align_frames,
    resolve_video_path,
)

try:
    from comfy.utils import ProgressBar
except Exception:
    ProgressBar = None

try:
    import psutil
except Exception:
    psutil = None


def _find_vhs_submodule(suffix: str):
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and (mod_name == suffix or mod_name.endswith("." + suffix)):
            return mod
    return importlib.import_module(f"comfyui-videohelpersuite.{suffix}")


def _get_vhs():
    nodes_mod = _find_vhs_submodule("videohelpersuite.nodes")
    load_mod = _find_vhs_submodule("videohelpersuite.load_video_nodes")
    state_mod = _find_vhs_submodule("videohelpersuite.batch_state")
    patch_mod = _find_vhs_submodule("videohelpersuite.ltx_batch_patch")
    utils_mod = _find_vhs_submodule("videohelpersuite.utils")
    return nodes_mod, load_mod, state_mod, patch_mod, utils_mod


def _load_vhs_constants():
    try:
        _, load_mod, _, _, utils_mod = _get_vhs()
        return (
            load_mod.video_extensions,
            load_mod.get_load_formats(),
            utils_mod.BIGMAX,
            utils_mod.DIMMAX,
            utils_mod.floatOrInt,
            utils_mod.imageOrLatent,
        )
    except Exception:
        return (
            ["webm", "mp4", "mkv", "gif", "mov"],
            (["None", "AnimateDiff", "LTXV"], {"default": "AnimateDiff"}),
            2**31 - 1,
            8192,
            "FLOAT",
            "IMAGE",
        )


_VIDEO_EXTS, _LOAD_FORMATS, _BIGMAX, _DIMMAX, _FLOAT_OR_INT, _IMAGE_OR_LATENT = _load_vhs_constants()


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


class VHSSceneLoadVideoFFmpegPath:
    """
    Scene-aware FFmpeg video loader for VHS Meta Batch + LTX-2.

    - Detects scene cuts and runs each scene as its own inference batch with overlap=0.
    - If a single scene exceeds max_frames_per_batch (e.g. 145), splits that scene into
      blocks of <= max_frames_per_batch with long_scene_overlap (e.g. 22) inside the scene,
      while keeping overlap=0 across scene boundaries.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "STRING",
                    {
                        "placeholder": "X://insert/path/here.mp4",
                        "vhs_path_extensions": _VIDEO_EXTS,
                    },
                ),
                "max_frames_per_batch": (
                    "INT",
                    {
                        "default": 145,
                        "min": 9,
                        "max": _BIGMAX,
                        "step": 1,
                        "tooltip": "Máximo de frames por inferencia/batch (ej. 145). Si una escena supera este límite, se divide en bloques con long_scene_overlap.",
                    },
                ),
                "long_scene_overlap": (
                    "INT",
                    {
                        "default": 22,
                        "min": 0,
                        "max": _BIGMAX,
                        "step": 1,
                        "tooltip": "Overlap en frames usado SOLO cuando una misma escena supera max_frames_per_batch.",
                    },
                ),
                "scene_overlap": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": _BIGMAX,
                        "step": 1,
                        "tooltip": "Overlap entre escenas distintas (0 = corte limpio y nueva inferencia por escena).",
                    },
                ),
                "detector": (["Adaptive", "Content"], {"default": "Adaptive"}),
                "adaptive_threshold": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 0.1,
                        "max": 50.0,
                        "step": 0.1,
                        "tooltip": "Sensibilidad para detector Adaptive (default 3.0; menor = más cortes detectados).",
                    },
                ),
                "content_threshold": (
                    "FLOAT",
                    {
                        "default": 27.0,
                        "min": 1.0,
                        "max": 255.0,
                        "step": 0.5,
                        "tooltip": "Sensibilidad para detector Content (default 27.0; menor = más cortes detectados).",
                    },
                ),
                "min_scene_len": (
                    "INT",
                    {
                        "default": 15,
                        "min": 1,
                        "max": 10000,
                        "step": 1,
                        "tooltip": "Duración mínima de escena en frames.",
                    },
                ),
                "force_rate": (
                    _FLOAT_OR_INT,
                    {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0},
                ),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": _DIMMAX, "disable": 0}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": _DIMMAX, "disable": 0}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": _BIGMAX, "step": 1, "disable": 0}),
                "start_time": (
                    "FLOAT",
                    {"default": 0, "min": 0, "max": _BIGMAX, "step": 0.001, "widgetType": "VHSTIMESTAMP"},
                ),
            },
            "optional": {
                "meta_batch": ("VHS_BatchManager",),
                "vae": ("VAE",),
                "format": _LOAD_FORMATS,
            },
            "hidden": {
                "force_size": "STRING",
                "unique_id": "UNIQUE_ID",
            },
        }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/Scene"
    RETURN_TYPES = (_IMAGE_OR_LATENT, "MASK", "AUDIO", "VHS_VIDEOINFO", "INT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "IMAGE",
        "mask",
        "audio",
        "video_info",
        "frame_offset",
        "batch_frames",
        "ltx_frames",
        "scene_index",
        "total_batches",
        "scene_status",
    )
    FUNCTION = "load_video_scene"

    def load_video_scene(
        self,
        video,
        max_frames_per_batch=145,
        long_scene_overlap=22,
        scene_overlap=0,
        detector="Adaptive",
        adaptive_threshold=3.0,
        content_threshold=27.0,
        min_scene_len=15,
        force_rate=0,
        custom_width=0,
        custom_height=0,
        frame_load_cap=0,
        start_time=0.0,
        meta_batch=None,
        vae=None,
        format="None",
        unique_id=None,
        **kwargs,
    ):
        vhs_nodes, load_mod, state_mod, patch_mod, utils_mod = _get_vhs()
        BatchManager = vhs_nodes.BatchManager
        patch_mod.install_ltx_batch_patch()

        video = utils_mod.strip_path(video)
        if video is None or utils_mod.validate_path(video) != True:
            raise Exception("video is not a valid path: " + str(video))
        if utils_mod.is_url(video):
            video = utils_mod.try_download_video(video) or video

        fmt_dict = load_mod.get_format(format)
        downscale_ratio = getattr(vae, "downscale_ratio", 8) if vae is not None else fmt_dict.get("dim", (1,))[0]

        max_fpb = max(1, int(max_frames_per_batch or 145))
        long_ov = max(0, min(int(long_scene_overlap or 0), max_fpb - 1))
        sc_ov = max(0, min(int(scene_overlap or 0), max_fpb - 1))

        uid = (getattr(meta_batch, "unique_id", None) or "default") if meta_batch is not None else "default"
        current_req = int(getattr(meta_batch, "current_requeue", 0) or 0) if meta_batch is not None else 0

        if meta_batch is not None:
            reg = getattr(BatchManager, "_registry", {}).get(uid, {})
            if reg.get("has_closed_inputs", False):
                meta_batch.has_closed_inputs = True
            if unique_id not in meta_batch.inputs and reg.get("inputs") and unique_id in reg["inputs"]:
                meta_batch.inputs[unique_id] = reg["inputs"][unique_id]
            if getattr(meta_batch, "scene_schedule", None) is None and reg.get("scene_schedule") is not None:
                meta_batch.scene_schedule = reg["scene_schedule"]

            batch_cache = getattr(meta_batch, "materialized_batch_cache", {}).get(unique_id)
            if not batch_cache and reg.get("materialized_batch_cache"):
                batch_cache = reg["materialized_batch_cache"].get(unique_id)
            if batch_cache is not None and batch_cache[0] == current_req:
                state_mod.set_current_batch(meta_batch, batch_cache[2])
                return batch_cache[1]

        # Build or retrieve deterministic scene schedule
        schedule = getattr(meta_batch, "scene_schedule", None) if (meta_batch is not None and current_req > 0) else None
        if schedule is None:
            schedule = build_scene_schedule(
                raw_path=video,
                max_frames_per_batch=max_fpb,
                long_scene_overlap=long_ov,
                scene_overlap=sc_ov,
                detector=detector,
                adaptive_threshold=adaptive_threshold,
                content_threshold=content_threshold,
                min_scene_len=min_scene_len,
                force_rate=force_rate,
                frame_load_cap=frame_load_cap,
                start_time=start_time,
                force_refresh=False,
            )
            if not schedule.get("ok"):
                raise RuntimeError(schedule.get("error", "Scene detection failed"))
            if meta_batch is not None:
                meta_batch.scene_schedule = schedule

        batches = schedule["batches"]
        total_batches = len(batches)
        if current_req >= total_batches:
            batch_idx = total_batches - 1
        else:
            batch_idx = current_req
        item = batches[batch_idx]

        # Open or retrieve FFmpeg generator
        if meta_batch is None or unique_id not in meta_batch.inputs:
            gen = load_mod.ffmpeg_frame_generator(
                video=video,
                force_rate=force_rate,
                frame_load_cap=frame_load_cap,
                start_time=start_time,
                custom_width=custom_width,
                custom_height=custom_height,
                downscale_ratio=downscale_ratio,
                meta_batch=meta_batch,
                unique_id=unique_id,
            )
            (
                width,
                height,
                fps,
                duration,
                total_frames,
                target_frame_time,
                yieldable_frames,
                new_width,
                new_height,
                alpha,
            ) = next(gen)

            history_size = max(long_ov, sc_ov)
            gen = load_mod.RewindableGenerator(gen, history_size=history_size)

            if meta_batch is not None:
                meta_batch.inputs[unique_id] = (
                    gen,
                    width,
                    height,
                    fps,
                    duration,
                    total_frames,
                    target_frame_time,
                    yieldable_frames,
                    new_width,
                    new_height,
                    alpha,
                )
                if yieldable_frames:
                    meta_batch.total_frames = min(meta_batch.total_frames, yieldable_frames)
        else:
            (
                gen,
                width,
                height,
                fps,
                duration,
                total_frames,
                target_frame_time,
                yieldable_frames,
                new_width,
                new_height,
                alpha,
            ) = meta_batch.inputs[unique_id]

        # Memory preflight
        try:
            memory_limit = psutil.virtual_memory().available - 2**27 if psutil is not None else _BIGMAX
        except Exception:
            memory_limit = _BIGMAX
        channels = 4 if alpha else 3
        max_loadable_frames = max(1, int(memory_limit // max(1, new_width * new_height * channels * 4)))
        requested_frames = int(item["frame_count"])
        if requested_frames > max_loadable_frames:
            raise RuntimeError(
                f"Scene batch requires {requested_frames} frames but only {max_loadable_frames} fit in available RAM"
            )

        # Rewind overlap frames ONLY if this batch continues the previous block (or scene_overlap > 0)
        prev_overlap = int(item.get("prev_overlap", 0))
        if meta_batch is not None and prev_overlap > 0 and len(gen.buffer) > 0:
            gen.rewind(prev_overlap)

        gen_slice = itertools.islice(gen, requested_frames)
        if vae is not None:
            enc_fpb = (1920 * 1080 * 16) // max(1, width * height) or 1
            gen_slice = load_mod.batched_vae_encode(gen_slice, vae, enc_fpb)
            vw, vh = new_width // downscale_ratio, new_height // downscale_ratio
            lat_c = getattr(vae, "latent_channels", 4)
            images = torch.from_numpy(np.fromiter(gen_slice, np.dtype((np.float32, (lat_c, vh, vw)))))
        else:
            images = torch.from_numpy(
                np.fromiter(gen_slice, np.dtype((np.float32, (new_height, new_width, 4 if alpha else 3))))
            )

        images = torch.nan_to_num(images, nan=0.0, posinf=1.0, neginf=0.0)
        actual_frames = len(images)
        if actual_frames == 0:
            raise RuntimeError("No frames generated for scene batch")

        ltx_frames = ltx_align_frames(actual_frames)

        is_final_batch = (batch_idx + 1 >= total_batches) or (actual_frames < requested_frames)
        next_overlap = 0 if is_final_batch else int(item.get("next_overlap", 0))

        if meta_batch is not None:
            meta_batch.scene_total_batches = total_batches
            meta_batch.current_prev_overlap = prev_overlap
            meta_batch.current_next_overlap = next_overlap
            if is_final_batch:
                meta_batch.has_closed_inputs = True
                if uid in BatchManager._registry:
                    BatchManager._registry[uid]["has_closed_inputs"] = True
            state_mod.set_current_batch(meta_batch, ltx_frames)
            BatchManager.sync_registry(meta_batch)

        audio = utils_mod.lazy_get_audio(video, start_time, frame_load_cap * target_frame_time)
        sequence_frame_count = int(schedule["loaded_frame_count"])
        video_info = {
            "source_path": os.path.abspath(video) if isinstance(video, str) else video,
            "source_start_frame": 0,
            "source_fps": fps,
            "source_frame_count": total_frames,
            "source_duration": duration,
            "source_width": width,
            "source_height": height,
            "loaded_fps": 1.0 / target_frame_time,
            "loaded_frame_count": sequence_frame_count,
            "loaded_duration": sequence_frame_count * target_frame_time,
            "loaded_width": new_width,
            "loaded_height": new_height,
        }

        if isinstance(images, dict) or vae is not None:
            out_img = {"samples": images} if not isinstance(images, dict) else images
            out_mask = None
        elif images.size(3) == 4:
            out_img = images[:, :, :, :3]
            out_mask = 1.0 - images[:, :, :, 3]
        else:
            out_img = images
            out_mask = torch.zeros(images.size(0), 64, 64, device="cpu")

        status = (
            f"Batch {batch_idx + 1}/{total_batches} | "
            f"Escena {item['scene_index']}/{schedule['total_scenes']} "
            f"({item['block_index']}/{item['blocks_in_scene']}) | "
            f"Frames {item['start_frame']}-{item['start_frame'] + actual_frames - 1} ({actual_frames}f, LTX:{ltx_frames}f) | "
            f"ov_prev={prev_overlap} ov_next={next_overlap}"
        )
        print(f"[VHSSceneLoader] {status}")

        ret = (
            out_img,
            out_mask,
            audio,
            video_info,
            int(item["start_frame"]),
            int(actual_frames),
            int(ltx_frames),
            int(item["scene_index"]),
            int(total_batches),
            status,
        )

        if meta_batch is not None:
            if not hasattr(meta_batch, "materialized_batch_cache"):
                meta_batch.materialized_batch_cache = {}
            meta_batch.materialized_batch_cache[unique_id] = (current_req, ret, ltx_frames)
            if uid in BatchManager._registry:
                BatchManager._registry[uid].setdefault("materialized_batch_cache", {})[unique_id] = (
                    current_req,
                    ret,
                    ltx_frames,
                )

        return ret

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        try:
            _, _, _, _, utils_mod = _get_vhs()
            return utils_mod.hash_path(video)
        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        try:
            _, _, _, _, utils_mod = _get_vhs()
            return utils_mod.validate_path(video, allow_none=True)
        except Exception:
            return True


class VHSScenePadToLTX:
    """Pads an IMAGE batch up to target_frames (8n+1) by repeating the last frame if needed."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "target_frames": ("INT", {"default": 1, "min": 1, "max": 100000, "step": 1}),
            }
        }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/Scene"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "pad"

    def pad(self, images, target_frames):
        target = max(1, int(target_frames))
        cur = images.shape[0]
        if cur >= target:
            return (images[:target],) if cur > target else (images,)
        pad_count = target - cur
        tail = images[-1:].repeat(pad_count, 1, 1, 1)
        return (torch.cat([images, tail], dim=0),)


class VHSSceneTrimFromLTX:
    """Trims decoded LTX IMAGE batch back down to the exact scene/block frame count."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "target_frames": ("INT", {"default": 1, "min": 1, "max": 100000, "step": 1}),
            }
        }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/Scene"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "trim"

    def trim(self, images, target_frames):
        target = max(1, int(target_frames))
        if images.shape[0] > target:
            return (images[:target],)
        return (images,)


class VHSScenePromptDirector:
    """
    Dynamic prompt director for scene-detected batches.
    Supports per_scene (1 prompt per detected scene, shared across blocks of long scenes)
    and per_batch (1 prompt per inference batch).
    """

    CATEGORY = "VHS/prompt"
    FUNCTION = "get_scene_prompt"
    RETURN_TYPES = ("STRING", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "batch_index", "scene_index", "total_batches", "total_scenes", "status")

    _STATE_LOCK = threading.Lock()
    _RUN_STATES = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "max_frames_per_batch": ("INT", {"default": 145, "min": 9, "max": 100000, "step": 1}),
                "long_scene_overlap": ("INT", {"default": 22, "min": 0, "max": 100000, "step": 1}),
                "scene_overlap": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
                "detector": (["Adaptive", "Content"], {"default": "Adaptive"}),
                "adaptive_threshold": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 50.0, "step": 0.1}),
                "content_threshold": ("FLOAT", {"default": 27.0, "min": 1.0, "max": 255.0, "step": 0.5}),
                "min_scene_len": ("INT", {"default": 15, "min": 1, "max": 10000, "step": 1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01}),
                "total_frames": ("INT", {"default": 0, "min": 0, "max": 10000000, "step": 1}),
            },
            "optional": {
                # Keep prompt_mode optional so older saved workflows that omit
                # this newer widget still run with the per-scene default.
                "prompt_mode": (["per_scene", "per_batch"], {"default": "per_scene"}),
                "auto_sync_from_vhs": ("BOOLEAN", {"default": True}),
                "on_overflow": (["hold_last", "loop"], {"default": "hold_last"}),
                "on_empty_prompt": (["reuse_previous", "allow_empty"], {"default": "reuse_previous"}),
                "prompts_json": ("STRING", {"default": '{"prompts":[""],"active_count":1}', "multiline": False}),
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
        return float("nan")

    def get_scene_prompt(
        self,
        max_frames_per_batch,
        long_scene_overlap,
        scene_overlap,
        detector,
        adaptive_threshold,
        content_threshold,
        min_scene_len,
        fps,
        total_frames,
        auto_sync_from_vhs,
        on_overflow,
        on_empty_prompt,
        prompts_json,
        meta_batch=None,
        video_info=None,
        reset=False,
        unique_id=None,
        prompt_mode="per_scene",
    ):
        if on_overflow not in ("hold_last", "loop"):
            on_overflow = "hold_last"
        if on_empty_prompt not in ("reuse_previous", "allow_empty"):
            on_empty_prompt = "reuse_previous"
        if prompt_mode not in ("per_scene", "per_batch"):
            prompt_mode = "per_scene"

        raw_prompts = _parse_prompts_json(prompts_json)
        prompts = _resolve_empty_prompts(raw_prompts, on_empty_prompt)
        if not prompts:
            prompts = [""]

        schedule = getattr(meta_batch, "scene_schedule", None) if meta_batch is not None else None
        if schedule is None and isinstance(video_info, dict) and video_info.get("source_path"):
            det = build_scene_schedule(
                raw_path=video_info["source_path"],
                max_frames_per_batch=max_frames_per_batch,
                long_scene_overlap=long_scene_overlap,
                scene_overlap=scene_overlap,
                detector=detector,
                adaptive_threshold=adaptive_threshold,
                content_threshold=content_threshold,
                min_scene_len=min_scene_len,
                force_rate=0.0,
            )
            if det.get("ok"):
                schedule = det

        node_key = str(unique_id or "default")
        with VHSScenePromptDirector._STATE_LOCK:
            if meta_batch is not None and getattr(meta_batch, "current_requeue", None) is not None:
                batch_idx_0 = max(0, int(meta_batch.current_requeue))
            else:
                state = VHSScenePromptDirector._RUN_STATES.get(node_key)
                if state is None or reset:
                    batch_idx_0 = 0
                    state = {"batch_idx": 0}
                else:
                    batch_idx_0 = state["batch_idx"] + 1
                    state["batch_idx"] = batch_idx_0
                VHSScenePromptDirector._RUN_STATES[node_key] = state

        if schedule and schedule.get("batches"):
            batches = schedule["batches"]
            total_batches = len(batches)
            total_scenes = int(schedule["total_scenes"])
            item = batches[min(batch_idx_0, total_batches - 1)]
            scene_idx_1 = int(item["scene_index"])
            target_idx = (scene_idx_1 - 1) if prompt_mode == "per_scene" else batch_idx_0
            start_f = int(item["start_frame"])
            end_f = int(item["end_frame"]) - 1
            blk_txt = f" ({item['block_index']}/{item['blocks_in_scene']})" if item["blocks_in_scene"] > 1 else ""
        else:
            total_batches = len(prompts)
            total_scenes = len(prompts)
            scene_idx_1 = min(batch_idx_0 + 1, total_scenes)
            target_idx = batch_idx_0
            start_f = 0
            end_f = 0
            blk_txt = ""

        if on_overflow == "loop":
            prompt_idx = target_idx % len(prompts)
        else:
            prompt_idx = min(target_idx, len(prompts) - 1)

        selected_prompt = prompts[prompt_idx]
        status = (
            f"Batch {batch_idx_0 + 1}/{total_batches} | "
            f"Escena {scene_idx_1}/{total_scenes}{blk_txt} | "
            f"Prompt #{prompt_idx + 1}/{len(prompts)} | "
            f"Frames {start_f}-{end_f}"
        )
        return (selected_prompt, batch_idx_0 + 1, scene_idx_1, total_batches, total_scenes, status)


NODE_CLASS_MAPPINGS = {
    "VHSSceneLoadVideoFFmpegPath": VHSSceneLoadVideoFFmpegPath,
    "VHSScenePromptDirector": VHSScenePromptDirector,
    "VHSScenePadToLTX": VHSScenePadToLTX,
    "VHSSceneTrimFromLTX": VHSSceneTrimFromLTX,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VHSSceneLoadVideoFFmpegPath": "Load Video Scene-Aware FFmpeg (Path) 🎬✂️",
    "VHSScenePromptDirector": "VHS Scene Prompt Director 🎬✂️",
    "VHSScenePadToLTX": "VHS Scene Pad To LTX (8n+1) 🎬",
    "VHSSceneTrimFromLTX": "VHS Scene Trim From LTX 🎬",
}
