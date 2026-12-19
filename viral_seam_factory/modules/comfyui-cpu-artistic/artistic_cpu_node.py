"""ComfyUI custom node: real-time neural artistic style transfer on CPU using ONNX Runtime."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

MODELS_DIR = Path(os.environ.get("COMFY_ARTISTIC_MODELS", "/tmp/comfy_models/artistic_onnx"))

STYLE_CATALOG: dict[str, tuple[str, str]] = {
    "anime_shinkai": (
        "animeganv2",
        "https://huggingface.co/vumichien/AnimeGANv2_Shinkai/resolve/main/AnimeGANv2_Shinkai.onnx",
    ),
    "anime_hayao": (
        "animeganv2",
        "https://huggingface.co/vumichien/AnimeGANv2_Hayao/resolve/main/AnimeGANv2_Hayao.onnx",
    ),
    "anime_paprika": (
        "animeganv2",
        "https://huggingface.co/vumichien/AnimeGANv2_Paprika/resolve/main/AnimeGANv2_Paprika.onnx",
    ),
    "rain_princess": (
        "fns",
        "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/rain-princess-9.onnx",
    ),
    "mosaic": (
        "fns",
        "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/mosaic-9.onnx",
    ),
    "candy": (
        "fns",
        "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/candy-9.onnx",
    ),
    "udnie": (
        "fns",
        "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/udnie-9.onnx",
    ),
    "pointilism": (
        "fns",
        "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/pointilism-9.onnx",
    ),
}

_SESSION_CACHE: dict[str, tuple[Any, str, str]] = {}


def _ensure_model(style: str) -> tuple[Path, str]:
    import time

    if style not in STYLE_CATALOG:
        raise ValueError(f"Estilo no soportado: {style}. Opciones: {list(STYLE_CATALOG)}")
    kind, url = STYLE_CATALOG[style]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{style}.onnx"
    if not path.is_file() or path.stat().st_size < 100_000:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                tmp = path.with_suffix(".tmp")
                with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
                    while True:
                        chunk = r.read(1024 * 256)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp.replace(path)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        if last_exc is not None:
            raise RuntimeError(f"No se pudo descargar el modelo '{style}' tras 3 intentos: {last_exc}") from last_exc
    return path, kind


def _get_session(style: str):
    import onnxruntime as ort

    if style in _SESSION_CACHE:
        return _SESSION_CACHE[style]
    model_path, kind = _ensure_model(style)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, os.cpu_count() or 2)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    inp_name = sess.get_inputs()[0].name
    _SESSION_CACHE[style] = (sess, inp_name, kind)
    return _SESSION_CACHE[style]


def _run_animegan_frame(sess, inp_name: str, rgb_u8: np.ndarray, work_h: int, work_w: int) -> np.ndarray:
    resized = cv2.resize(rgb_u8, (work_w, work_h), interpolation=cv2.INTER_AREA)
    # AnimeGANv2 ONNX expects NHWC float32 in [-1, 1]
    inp = (resized.astype(np.float32) / 127.5 - 1.0)[None, ...]
    out = sess.run(None, {inp_name: inp})[0][0]
    out = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
    if out.shape[0] != rgb_u8.shape[0] or out.shape[1] != rgb_u8.shape[1]:
        out = cv2.resize(out, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_CUBIC)
    return out


def _run_fns_frame(sess, inp_name: str, rgb_u8: np.ndarray, work_h: int, work_w: int) -> np.ndarray:
    resized = cv2.resize(rgb_u8, (work_w, work_h), interpolation=cv2.INTER_AREA)
    # Fast Neural Style ONNX expects NCHW float32 in [0, 255]
    inp = np.transpose(resized.astype(np.float32), (2, 0, 1))[None, ...]
    out = sess.run(None, {inp_name: inp})[0][0]
    out = np.transpose(out, (1, 2, 0))
    out = np.clip(out, 0, 255).astype(np.uint8)
    if out.shape[0] != rgb_u8.shape[0] or out.shape[1] != rgb_u8.shape[1]:
        out = cv2.resize(out, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_CUBIC)
    return out


def _round32(val: int, minimum: int = 256) -> int:
    return max(minimum, (int(val) // 32) * 32)


def _enhance(rgb_f32: np.ndarray, saturation: float, contrast: float) -> np.ndarray:
    out = np.clip((rgb_f32 - 127.5) * contrast + 127.5, 0, 255).astype(np.uint8)
    if abs(saturation - 1.0) > 0.01:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out


class ArtisticStyleCPU:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "style": (list(STYLE_CATALOG.keys()), {"default": "anime_shinkai"}),
                "blend": ("FLOAT", {"default": 0.95, "min": 0.1, "max": 1.0, "step": 0.05}),
                "temporal_smooth": ("FLOAT", {"default": 0.28, "min": 0.0, "max": 0.8, "step": 0.02}),
                "max_side": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 32}),
                "saturation": ("FLOAT", {"default": 1.18, "min": 0.5, "max": 2.0, "step": 0.05}),
                "contrast": ("FLOAT", {"default": 1.06, "min": 0.7, "max": 1.6, "step": 0.02}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply_style"
    CATEGORY = "Video/Artistic CPU"

    def apply_style(
        self,
        images: torch.Tensor,
        style: str = "anime_shinkai",
        blend: float = 0.95,
        temporal_smooth: float = 0.28,
        max_side: int = 512,
        saturation: float = 1.18,
        contrast: float = 1.06,
    ):
        sess, inp_name, kind = _get_session(style)
        inp_shape = sess.get_inputs()[0].shape

        frames_np = (images.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        n, orig_h, orig_w, _ = frames_np.shape

        # Compute fast inference resolution preserving aspect ratio
        if kind == "fns":
            # Fixed 224x224 in onnx/models zoo FNS checkpoints
            work_h = int(inp_shape[2]) if isinstance(inp_shape[2], int) else 224
            work_w = int(inp_shape[3]) if isinstance(inp_shape[3], int) else 224
            infer = _run_fns_frame
        else:
            scale = min(1.0, float(max_side) / float(max(orig_h, orig_w)))
            work_h = _round32(int(round(orig_h * scale)), 256)
            work_w = _round32(int(round(orig_w * scale)), 256)
            infer = _run_animegan_frame

        out_frames = np.empty_like(frames_np, dtype=np.uint8)
        prev_f32: np.ndarray | None = None
        alpha = float(max(0.0, min(0.85, temporal_smooth)))
        b = float(max(0.0, min(1.0, blend)))

        for i in range(n):
            raw = frames_np[i]
            styled = infer(sess, inp_name, raw, work_h, work_w).astype(np.float32)
            mixed = styled * b + raw.astype(np.float32) * (1.0 - b)
            if prev_f32 is not None and alpha > 0.0:
                mixed = mixed * (1.0 - alpha) + prev_f32 * alpha
            prev_f32 = mixed
            out_frames[i] = _enhance(mixed, saturation, contrast)

        tensor = torch.from_numpy(out_frames.astype(np.float32) / 255.0)
        return (tensor,)


NODE_CLASS_MAPPINGS = {"ArtisticStyleCPU": ArtisticStyleCPU}
NODE_DISPLAY_NAME_MAPPINGS = {"ArtisticStyleCPU": "Artistic Neural Style (CPU ONNX)"}
