import torch
import torch.nn.functional as F
import nvvfx
import math
import gc
import os
import re
import shutil
import subprocess
import numpy as np


def _get_ffmpeg_bin() -> str:
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


def _probe_native_video(ffmpeg_bin: str, path: str):
    """Return (width, height, fps, has_rotation) for the decoded video stream."""
    res = subprocess.run(
        [ffmpeg_bin, "-i", path, "-c", "copy", "-frames:v", "1", "-f", "null", "-"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    stderr = res.stderr.decode("utf-8", errors="replace")
    w = h = 0
    fps = 0.0
    for line in stderr.splitlines():
        m = re.search(r"^\s*Stream .* Video.*, ([1-9]|\d{2,})x(\d+)", line)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            fm = re.search(r", ([\d.]+) fps", line)
            if fm:
                fps = float(fm.group(1))
            break
    # Check displaymatrix rotation: ffmpeg auto-rotates decoded frames by default
    rot_m = re.search(r"displaymatrix: rotation of (-?[\d.]+) degrees", stderr)
    if rot_m and w > 0 and h > 0:
        ang = abs(float(rot_m.group(1))) % 180.0
        if 45.0 < ang < 135.0:
            w, h = h, w
    return w, h, fps


def _downscale_thumb(frames_bhwc: torch.Tensor) -> torch.Tensor:
    """Downscale (N, H, W, 3) float32 tensor to (N, 72, 128, 3) for fast frame-lock checks."""
    t = frames_bhwc.permute(0, 3, 1, 2).float()
    t = F.interpolate(t, size=(72, 128), mode="area")
    return t.permute(0, 2, 3, 1).contiguous()


def _probe_thumb_window(ffmpeg_bin: str, path: str, seek_sec: float, max_frames: int,
                        target_fps: float = 0.0, source_fps: float = 0.0) -> torch.Tensor:
    cmd = [ffmpeg_bin, "-v", "error", "-an"]
    if seek_sec > 0.0:
        cmd += ["-ss", f"{seek_sec:.6f}"]
    cmd += ["-i", path]
    vfilters = []
    if target_fps > 0 and source_fps > 0 and abs(target_fps - source_fps) > 1e-3:
        vfilters.append(f"fps=fps={target_fps}")
    vfilters.append("scale=128:72")
    cmd += ["-vf", ",".join(vfilters), "-frames:v", str(int(max_frames)), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    bpi = 128 * 72 * 3
    n = len(res.stdout) // bpi
    if n <= 0:
        return torch.empty((0, 72, 128, 3), dtype=torch.float32)
    arr = np.frombuffer(res.stdout[: n * bpi], dtype=np.uint8).reshape(n, 72, 128, 3).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def _find_aligned_seek_and_offset(ffmpeg_bin: str, path: str, raw_video: torch.Tensor,
                                  expected_start: int, eff_fps: float,
                                  target_fps: float = 0.0, source_fps: float = 0.0):
    """Mathematically lock native FFmpeg stream start to raw_video[0..raw_B-1] via multi-frame MSE."""
    raw_B = int(raw_video.shape[0])
    ref_idxs = sorted(set([0, min(10, raw_B - 1), min(25, raw_B - 1)]))
    ref_thumbs = _downscale_thumb(raw_video[ref_idxs].cpu())
    max_ref = ref_idxs[-1]

    def _search(seek_s: float, win_frames: int):
        thumbs = _probe_thumb_window(ffmpeg_bin, path, seek_s, win_frames, target_fps, source_fps)
        M = int(thumbs.shape[0])
        if M <= max_ref:
            return None, float("inf")
        best_k = None
        best_mse = float("inf")
        for k in range(M - max_ref):
            cand = thumbs[[k + d for d in ref_idxs]]
            mse = float(((cand - ref_thumbs) ** 2).mean().item())
            if mse < best_mse:
                best_mse = mse
                best_k = k
        return best_k, best_mse

    if expected_start <= 90:
        seek_sec = 0.0
        k_best, mse_best = _search(seek_sec, expected_start + max_ref + 60)
    else:
        seek_sec = max(0.0, (expected_start - 45) / max(1.0, eff_fps))
        k_best, mse_best = _search(seek_sec, 135 + max_ref)

    if k_best is not None and mse_best <= 0.012:
        return seek_sec, k_best, mse_best

    # Wider fallback window (+-300 frames around expected_start) in case of upstream offset drift
    wide_seek = max(0.0, (expected_start - 300) / max(1.0, eff_fps))
    k_wide, mse_wide = _search(wide_seek, 650 + max_ref)
    if k_wide is not None and mse_wide <= 0.012:
        return wide_seek, k_wide, mse_wide

    return None


class _NativeFFmpegStream:
    """Chunked 16-bit RGB FFmpeg decoder for lossless, RAM-safe foreground overlay."""

    def __init__(self, ffmpeg_bin: str, path: str, width: int, height: int,
                 seek_sec: float = 0.0, skip_frames: int = 0, max_frames: int = 0,
                 target_fps: float = 0.0, source_fps: float = 0.0):
        self.width = int(width)
        self.height = int(height)
        self.bpi = self.width * self.height * 6  # rgb48le = 3 * uint16
        self._buf = bytearray(self.bpi)
        self._last_frame = None
        self._exhausted = False

        cmd = [ffmpeg_bin, "-v", "error", "-an"]
        if seek_sec > 0.0:
            cmd += ["-ss", f"{seek_sec:.6f}"]
        cmd += ["-i", path]
        vfilters = []
        if target_fps > 0 and source_fps > 0 and abs(target_fps - source_fps) > 1e-3:
            vfilters.append(f"fps=fps={target_fps}")
        if vfilters:
            cmd += ["-vf", ",".join(vfilters)]
        if max_frames > 0:
            cmd += ["-frames:v", str(int(skip_frames) + int(max_frames))]
        cmd += ["-pix_fmt", "rgb48le", "-f", "rawvideo", "-"]

        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for _ in range(max(0, int(skip_frames))):
            if not self._discard_one():
                break

    def _discard_one(self) -> bool:
        if self._exhausted or self.proc is None or self.proc.stdout is None:
            return False
        offset = 0
        while offset < self.bpi:
            chunk = self.proc.stdout.read(self.bpi - offset)
            if not chunk:
                self._exhausted = True
                return False
            offset += len(chunk)
        return True

    def read_chunk(self, count: int) -> torch.Tensor:
        frames = []
        for _ in range(count):
            frame = self._read_one()
            if frame is None:
                if self._last_frame is None:
                    raise RuntimeError("Native FFmpeg stream returned 0 frames")
                frame = self._last_frame
            frames.append(frame)
        arr = np.stack(frames, axis=0)  # (N, H, W, 3) float32
        return torch.from_numpy(arr)

    def _read_one(self):
        if self._exhausted or self.proc is None or self.proc.stdout is None:
            return None
        offset = 0
        while offset < self.bpi:
            chunk = self.proc.stdout.read(self.bpi - offset)
            if not chunk:
                self._exhausted = True
                return None
            self._buf[offset:offset + len(chunk)] = chunk
            offset += len(chunk)
        arr = (
            np.frombuffer(self._buf, dtype="<u2")
            .reshape(self.height, self.width, 3)
            .astype(np.float32)
            / 65535.0
        )
        self._last_frame = arr
        return arr

    def close(self):
        proc = getattr(self, "proc", None)
        self.proc = None
        if proc is not None:
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class _MappedFrameStore:
    """Disk-backed float32 frames: exact pixels without a 15 GiB RAM spike."""

    def __init__(self, shape):
        self.path = os.path.join(
            r"D:\temp", f"comfy_rtx4k_{os.getpid()}_{id(self)}.bin"
        )
        elements = math.prod(shape)
        with open(self.path, "wb") as handle:
            handle.truncate(elements * torch.tensor([], dtype=torch.float32).element_size())
        self.tensor = torch.from_file(
            self.path, shared=True, size=elements, dtype=torch.float32
        ).reshape(shape)

    def close(self):
        tensor = getattr(self, "tensor", None)
        self.tensor = None
        if tensor is not None:
            del tensor
            gc.collect()
        path = getattr(self, "path", None)
        self.path = None
        if path:
            try:
                os.remove(path)
            except OSError:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RTX4KStream:
    """Replayable VHS stream; VideoCombine encodes one 4K frame at a time."""

    def __init__(self, store, frame_count, width, height):
        self._store = store
        self.frame_count = int(frame_count)
        self.width = int(width)
        self.height = int(height)

    def iter_frames(self):
        store = self._store
        try:
            for index in range(self.frame_count):
                yield store.tensor[index]
        finally:
            pass

    def close(self):
        store = self._store
        self._store = None
        if store is not None:
            store.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def compute_dynamic_entertaining_curve(t: torch.Tensor, frequency: float = 1.0):
    device = t.device
    if frequency != 1.0 and frequency > 0:
        t = (t * frequency) % 1.0
    else:
        t = torch.clamp(t, 0.0, 1.0)
    z = torch.zeros_like(t)
    r = torch.zeros_like(t)
    m1 = (t < 0.24)
    m2 = (t >= 0.24) & (t < 0.48)
    m3 = (t >= 0.48) & (t < 0.70)
    m4 = (t >= 0.70) & (t < 0.88)
    m5 = (t >= 0.88)
    if m1.any():
        tau1 = t[m1] / 0.24
        z[m1] = 0.15 + 0.60 * 0.5 * (1.0 - torch.cos(2.0 * math.pi * tau1))
        r[m1] = 0.40 * torch.sin(2.0 * math.pi * tau1)
    if m2.any():
        tau2 = (t[m2] - 0.24) / 0.24
        amp2 = 0.60 + 0.25 * tau2
        z[m2] = 0.15 + amp2 * 0.5 * (1.0 - torch.cos(4.0 * math.pi * tau2))
        r[m2] = -0.75 * torch.sin(4.0 * math.pi * tau2)
    if m3.any():
        tau3 = (t[m3] - 0.48) / 0.22
        tri = 1.0 - 2.0 * torch.abs(tau3 - 0.5)
        smooth_tri = tri * tri * (3.0 - 2.0 * tri)
        z[m3] = 0.15 + 0.80 * (0.80 * tri + 0.20 * smooth_tri)
        r[m3] = 0.60 * torch.sin(2.0 * math.pi * tau3)
    if m4.any():
        tau4 = (t[m4] - 0.70) / 0.18
        p = (tau4 * 2.0) % 1.0
        p_peak = 0.35
        rise = torch.clamp(p / p_peak, 0.0, 1.0)
        v_rise = 0.5 * (1.0 - torch.cos(math.pi * rise))
        fall = torch.clamp((p - p_peak) / (1.0 - p_peak), 0.0, 1.0)
        v_fall = torch.cos(fall * (math.pi / 2.0)) ** 1.8
        pulse = torch.where(p <= p_peak, v_rise, v_fall)
        c_idx = torch.floor(tau4 * 2.0).clamp(0.0, 1.0)
        z[m4] = 0.15 + (0.65 + 0.20 * c_idx) * pulse
        r[m4] = 0.80 * torch.sin(4.0 * math.pi * tau4)
    if m5.any():
        tau5 = (t[m5] - 0.88) / 0.12
        arch = torch.sin(math.pi * tau5)
        z[m5] = 0.15 + 0.40 * arch - 0.05 * tau5
        r[m5] = -0.50 * torch.sin(2.0 * math.pi * tau5) * (1.0 - tau5)
    return torch.clamp(z, 0.0, 1.0), torch.clamp(r, -1.0, 1.0)


def compute_curve(t: torch.Tensor, mode: str, ease: bool) -> torch.Tensor:
    if mode == "dynamic_entertaining":
        z, _ = compute_dynamic_entertaining_curve(t, 1.0)
        v = z
    elif mode == "sinusoidal":
        v = 0.5 * (1.0 - torch.cos(2.0 * math.pi * t))
    elif mode == "quadratic":
        v = t * t
    elif mode == "log":
        v = torch.log1p(9.0 * t) / math.log(10.0)
    elif mode == "infinite":
        v = 1.0 - torch.exp(-5.0 * t)
    elif mode in ["quick_return", "fast_return"]:
        p = t - torch.floor(t)
        p_peak = 0.65
        t_rise = torch.clamp(p / p_peak, 0.0, 1.0)
        v_rise = 0.5 * (1.0 - torch.cos(math.pi * t_rise))
        u = torch.clamp((p - p_peak) / (1.0 - p_peak), 0.0, 1.0)
        v_fall = torch.cos(u * (math.pi / 2.0)) ** 1.5
        v = torch.where(p <= p_peak, v_rise, v_fall)
    elif mode == "organic":
        v = (0.5 * (1.0 - torch.cos(2.0 * math.pi * t))
             + 0.12 * torch.sin(6.0 * math.pi * t + 0.9)
             + 0.06 * torch.sin(11.0 * math.pi * t + 2.1))
        v = torch.clamp(v, 0.0, 1.0)
    else:
        v = t.clone()
    if ease:
        v = v * v * (3.0 - 2.0 * v)
    return v


class RTX4KStreamedComposite:
    """
    Unified 4K RTX Super Resolution + Native Center Video PadZoom + Rigid Rotation + Feather Mask + Composite.
    Processes frame-by-frame or chunk-by-chunk on GPU so peak CPU RAM never explodes.
    Only ONE output tensor is allocated on CPU, allowing 161+ frames in 4K on 32GB RAM systems!
    Supports exact rigid transform synchronization (zoom scale, rotation angle, curve) from ImagePadZoomAnimKJrigid.
    """

    MAX_ZOOM_SAFETY = 5.0  # Hard cap: no zoom factor > 5x

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ai_background": ("IMAGE",),
                "raw_video": ("IMAGE",),
                "native_video_path": ("STRING", {"default": ""}),
                "target_width": ("INT", {"default": 3840, "min": 64, "max": 8192, "step": 8}),
                "target_height": ("INT", {"default": 2160, "min": 64, "max": 8192, "step": 8}),
                "zoom_curve": (["sinusoidal", "dynamic_entertaining", "human_natural", "human_aggressive", "human_subtle", "cinematic", "quadratic", "log", "infinite", "organic", "quick_return", "fast_return"], {"default": "sinusoidal"}),
                "frequency": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 20.0, "step": 0.01}),
                "min_zoom": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 10.0, "step": 0.01}),
                "max_zoom": ("FLOAT", {"default": 2.0, "min": 0.01, "max": 10.0, "step": 0.01}),
                "ease_in_out": ("BOOLEAN", {"default": False}),
                "erode_px": ("INT", {"default": 10, "min": 0, "max": 5000}),
                "feather_px": ("INT", {"default": 16, "min": 0, "max": 5000}),
                "quality": (["ULTRA", "HIGH", "MEDIUM", "LOW"], {"default": "ULTRA"}),
                "gpu_chunk_size": ("INT", {"default": 4, "min": 1, "max": 32, "step": 1}),
            },
            "optional": {
                "frame_offset": ("INT", {"default": 0}),
                "total_frames": ("INT", {"default": 0}),
                "fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.01}),
                "randomness": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "mask": ("MASK",),
                "rigid_params": ("RIGID_PARAMS",),
                "native_video_info": ("VHS_VIDEOINFO",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("composited_4k",)
    FUNCTION = "process"
    CATEGORY = "image/4K_composite"

    def process(
        self,
        ai_background: torch.Tensor,
        raw_video: torch.Tensor,
        native_video_path: str = "",
        target_width: int = 3840,
        target_height: int = 2160,
        zoom_curve: str = "sinusoidal",
        frequency: float = 1.0,
        min_zoom: float = 0.5,
        max_zoom: float = 2.0,
        ease_in_out: bool = False,
        erode_px: int = 10,
        feather_px: int = 16,
        quality: str = "ULTRA",
        gpu_chunk_size: int = 4,
        frame_offset: int = 0,
        total_frames: int = 0,
        fps: float = 0.0,
        randomness: float = 0.0,
        mask: torch.Tensor = None,
        rigid_params: dict = None,
        native_video_info: dict = None,
        **kwargs,
    ):
        # ── 0. Free heavy models from VRAM ──
        try:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.soft_empty_cache(False)
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

        # ── SAFETY: Clamp zoom values to sane range ──
        cap = self.MAX_ZOOM_SAFETY
        if min_zoom > cap:
            print(f"[RTX4KStreamedComposite] WARNING: min_zoom={min_zoom} exceeds safety cap {cap}, clamped!")
            min_zoom = cap
        if max_zoom > cap:
            print(f"[RTX4KStreamedComposite] WARNING: max_zoom={max_zoom} exceeds safety cap {cap}, clamped!")
            max_zoom = cap
        min_zoom = max(0.01, min_zoom)
        max_zoom = max(0.01, max_zoom)

        B = ai_background.shape[0]
        raw_B = raw_video.shape[0]
        
        # Ensure dimensions are multiples of 8
        target_width = max(8, round(target_width / 8) * 8)
        target_height = max(8, round(target_height / 8) * 8)

        print(f"[RTX4KStreamedComposite] Starting 4K Streamed Processing: {B} frames at {target_width}x{target_height}")
        print(f"[RTX4KStreamedComposite] Raw video: {raw_B} frames at {raw_video.shape[2]}x{raw_video.shape[1]}")

        quality_mapping = {
            "LOW": nvvfx.effects.QualityLevel.LOW,
            "MEDIUM": nvvfx.effects.QualityLevel.MEDIUM,
            "HIGH": nvvfx.effects.QualityLevel.HIGH,
            "ULTRA": nvvfx.effects.QualityLevel.ULTRA,
        }
        selected_quality = quality_mapping.get(quality, nvvfx.effects.QualityLevel.ULTRA)

        # Disk-backed mapped output for peak RAM safety
        mapped_output = _MappedFrameStore((B, target_height, target_width, 3))
        out_composite = mapped_output.tensor

        # Extract transforms from rigid_params (if provided by ImagePadZoomAnimKJrigid)
        rotation_enable = False
        rotation_degrees = 0.0
        rp_curve = None
        rot_curve = None
        zoom_scale = None

        def _fit_curve_len(t_data):
            t = t_data.clone().detach().to(dtype=torch.float32).flatten()
            if len(t) == 0:
                return None
            if len(t) >= B:
                return t[:B]
            pad = t[-1:].repeat(B - len(t))
            return torch.cat([t, pad], dim=0)

        if rigid_params is not None and isinstance(rigid_params, dict):
            rotation_enable = bool(rigid_params.get("rotation_enable", False))
            rotation_degrees = float(rigid_params.get("rotation_degrees", 0.0))
            if "curve" in rigid_params and hasattr(rigid_params["curve"], "__len__"):
                rp_curve = _fit_curve_len(rigid_params["curve"])
            if "rot_curve" in rigid_params and hasattr(rigid_params["rot_curve"], "__len__"):
                rot_curve = _fit_curve_len(rigid_params["rot_curve"])
            if "zoom_scale" in rigid_params and hasattr(rigid_params["zoom_scale"], "__len__"):
                zoom_scale = _fit_curve_len(rigid_params["zoom_scale"])

        if zoom_scale is None:
            indices = torch.arange(B, dtype=torch.float32) + frame_offset
            if zoom_curve == "dynamic_entertaining":
                N = float(total_frames) if (total_frames is not None and total_frames > 0) else float(B)
                t = indices.float() / max(1.0, N - 1.0)
                rp_curve, rot_curve = compute_dynamic_entertaining_curve(t, frequency)
                if ease_in_out:
                    rp_curve = rp_curve * rp_curve * (3.0 - 2.0 * rp_curve)
            else:
                fps_val = float(fps) if fps is not None and fps > 0 else 0.0
                if fps_val <= 0 and native_video_info and isinstance(native_video_info, dict):
                    fps_val = float(native_video_info.get("loaded_fps", native_video_info.get("source_fps", 0.0)))
                if fps_val <= 0 and total_frames > 0 and total_frames <= 120:
                    fps_val = float(total_frames)
                if fps_val <= 0:
                    fps_val = 30.0
                phase = (indices / fps_val) * frequency
                rp_curve = compute_curve(phase % 1.0, zoom_curve, ease_in_out)
            zoom_scale = min_zoom + (max_zoom - min_zoom) * rp_curve

        zoom_scale = torch.clamp(zoom_scale, 0.01, cap)

        # Precompute per-frame rotation angles in radians
        angles_rad = [0.0] * B
        effective_rot = rotation_enable or (rotation_degrees != 0.0)
        if effective_rot and rotation_degrees != 0.0:
            if rot_curve is not None:
                for i in range(B):
                    angles_rad[i] = math.radians(rotation_degrees * float(rot_curve[i]))
            elif rp_curve is not None:
                for i in range(B):
                    angles_rad[i] = math.radians(rotation_degrees * (float(rp_curve[i]) * 2.0 - 1.0))

        # Resolve lossless native video stream when available and higher-res than raw_video
        _, raw_H, raw_W, _ = raw_video.shape
        _, ai_H, ai_W, _ = ai_background.shape

        src_path = (native_video_path or "").strip().strip('"').strip("'")
        if not src_path or not os.path.isfile(src_path):
            info_path = ""
            if native_video_info and isinstance(native_video_info, dict):
                info_path = str(native_video_info.get("source_path") or "").strip().strip('"').strip("'")
            src_path = info_path if (info_path and os.path.isfile(info_path)) else ""

        ffmpeg_bin = _get_ffmpeg_bin() if src_path else ""
        native_stream = None
        src_W, src_H = raw_W, raw_H
        if src_path:
            probe_w, probe_h, probe_fps = _probe_native_video(ffmpeg_bin, src_path)
            if probe_w > 0 and probe_h > 0 and (probe_w > raw_W or probe_h > raw_H):
                src_W, src_H = probe_w, probe_h
                src_start = int((native_video_info or {}).get("source_start_frame", 0) or 0) + int(frame_offset or 0)
                src_fps = float((native_video_info or {}).get("source_fps", 0.0) or probe_fps or 0.0)
                loaded_fps = float((native_video_info or {}).get("loaded_fps", 0.0) or 0.0)
                eff_fps = loaded_fps if (loaded_fps > 0 and src_fps > 0 and abs(loaded_fps - src_fps) > 1e-3) else (src_fps or probe_fps or 30.0)
                aligned = _find_aligned_seek_and_offset(
                    ffmpeg_bin, src_path, raw_video,
                    expected_start=src_start, eff_fps=eff_fps,
                    target_fps=loaded_fps, source_fps=src_fps,
                )
                if aligned is None:
                    print(f"[RTX4KStreamedComposite] WARNING: Frame-lock alignment failed near start_frame={src_start}; falling back to exact raw_video!")
                    src_W, src_H = raw_W, raw_H
                else:
                    seek_sec, skip_k, align_mse = aligned
                    try:
                        native_stream = _NativeFFmpegStream(
                            ffmpeg_bin, src_path, src_W, src_H,
                            seek_sec=seek_sec, skip_frames=skip_k, max_frames=raw_B,
                            target_fps=loaded_fps, source_fps=src_fps,
                        )
                        print(f"[RTX4KStreamedComposite] Streaming lossless native foreground {src_W}x{src_H} from '{os.path.basename(src_path)}' (expected_start={src_start}, seek={seek_sec:.3f}s, skip={skip_k}, align_MSE={align_mse:.6f})")
                    except Exception as e:
                        print(f"[RTX4KStreamedComposite] Native stream fallback to raw_video ({e})")
                        native_stream = None
                        src_W, src_H = raw_W, raw_H

        # Scale in the exact AI-guide geometry.
        if rigid_params is not None and isinstance(rigid_params, dict) and "base_w" in rigid_params and "base_h" in rigid_params:
            base_w_ai = float(rigid_params["base_w"])
            base_h_ai = float(rigid_params["base_h"])
        else:
            guide_w = 720
            guide_h = max(2, round(src_H * guide_w / src_W))
            guide_h -= guide_h % 2
            scale_to_fit_ai = min(ai_W / guide_w, ai_H / guide_h)
            base_w_ai = guide_w * scale_to_fit_ai
            base_h_ai = guide_h * scale_to_fit_ai

        # When upscaling ai_background -> (target_width, target_height),
        # match the exact axis scaling factors sx and sy
        sx = target_width / ai_W
        sy = target_height / ai_H
        base_w = base_w_ai * sx
        base_h = base_h_ai * sy

        new_w_t = torch.clamp((base_w * zoom_scale).round(), min=1.0).int()
        new_h_t = torch.clamp((base_h * zoom_scale).round(), min=1.0).int()

        max_dim = max(target_width, target_height) * 3
        new_w_t = torch.clamp(new_w_t, max=max_dim)
        new_h_t = torch.clamp(new_h_t, max=max_dim)

        x_t = (target_width - new_w_t) // 2
        y_t = (target_height - new_h_t) // 2

        use_rtx_sr = not (target_width == ai_W and target_height == ai_H)
        sr_ctx = None
        sr = None
        if use_rtx_sr:
            try:
                sr_ctx = nvvfx.VideoSuperRes(selected_quality)
                sr = sr_ctx.__enter__()
                sr.output_width = target_width
                sr.output_height = target_height
                sr.load()
            except Exception as e:
                print(f"[RTX4KStreamedComposite] RTX VSR unavailable for {ai_W}x{ai_H}->{target_width}x{target_height} ({e}); falling back to bicubic")
                if sr_ctx is not None:
                    try:
                        sr_ctx.__exit__(None, None, None)
                    except Exception:
                        pass
                sr_ctx = None
                sr = None

        try:
            for chunk_start in range(0, B, gpu_chunk_size):
                chunk_end = min(chunk_start + gpu_chunk_size, B)
                curr_chunk_len = chunk_end - chunk_start

                # 1. GPU RTX Super Resolution (or identity / bicubic fallback) for AI Background
                bg_batch = ai_background[chunk_start:chunk_end].cuda().permute(0, 3, 1, 2).float().contiguous()
                if not use_rtx_sr:
                    upscaled_bg = bg_batch
                elif sr is not None:
                    upscaled_bg_list = []
                    for f_idx in range(curr_chunk_len):
                        dlpack_out = sr.run(bg_batch[f_idx]).image
                        frame_4k = torch.from_dlpack(dlpack_out).clone() # (3, H, W) on cuda
                        upscaled_bg_list.append(frame_4k.unsqueeze(0))
                    upscaled_bg = torch.cat(upscaled_bg_list, dim=0) # (curr_chunk_len, 3, H, W) on cuda
                    del bg_batch, upscaled_bg_list
                else:
                    upscaled_bg = F.interpolate(
                        bg_batch, size=(target_height, target_width),
                        mode="bicubic", align_corners=False, antialias=True
                    ).clamp(0.0, 1.0)
                    del bg_batch

                # 2. Render Native Video Chunk at full output res on GPU with exact rigid scale + rotation
                if native_stream is not None:
                    raw_cpu = native_stream.read_chunk(curr_chunk_len)
                    if chunk_start == 0:
                        f0_mse = float(((_downscale_thumb(raw_cpu[:1]) - _downscale_thumb(raw_video[:1].cpu())) ** 2).mean().item())
                        if f0_mse > 0.02:
                            print(f"[RTX4KStreamedComposite] CRITICAL DESYNC DETECTED on frame 0 (MSE={f0_mse:.5f} > 0.02); reverting to exact raw_video!")
                            native_stream.close()
                            native_stream = None
                            src_W, src_H = raw_W, raw_H
                            del raw_cpu
                            raw_chunk_idx = [min(i, raw_B - 1) for i in range(chunk_start, chunk_end)]
                            raw_batch = raw_video[raw_chunk_idx].cuda().permute(0, 3, 1, 2).float().contiguous()
                        else:
                            print(f"[RTX4KStreamedComposite] Frame 0 runtime lock verified (MSE={f0_mse:.6f})")
                            raw_batch = raw_cpu.cuda().permute(0, 3, 1, 2).float().contiguous()
                            del raw_cpu
                    else:
                        raw_batch = raw_cpu.cuda().permute(0, 3, 1, 2).float().contiguous()
                        del raw_cpu
                else:
                    raw_chunk_idx = [min(i, raw_B - 1) for i in range(chunk_start, chunk_end)]
                    raw_batch = raw_video[raw_chunk_idx].cuda().permute(0, 3, 1, 2).float().contiguous()

                canvas_chunk = torch.zeros((curr_chunk_len, 3, target_height, target_width), device="cuda", dtype=torch.float32)
                valid_chunk = torch.zeros((curr_chunk_len, 1, target_height, target_width), device="cuda", dtype=torch.float32)

                for f_idx in range(curr_chunk_len):
                    global_idx = chunk_start + f_idx
                    nw = new_w_t[global_idx].item()
                    nh = new_h_t[global_idx].item()

                    fg_slice = raw_batch[f_idx:f_idx+1]
                    if nw == src_W and nh == src_H:
                        resized_fg = fg_slice
                    else:
                        resized_fg = F.interpolate(
                            fg_slice,
                            size=(nh, nw),
                            mode="bicubic",
                            align_corners=False,
                            antialias=True,
                        ).clamp(0.0, 1.0) # (1, 3, nh, nw)

                    xp = x_t[global_idx].item()
                    yp = y_t[global_idx].item()

                    y0 = max(0, yp); y1 = min(target_height, yp + nh)
                    x0 = max(0, xp); x1 = min(target_width, xp + nw)
                    fy0 = max(0, -yp); fy1 = fy0 + (y1 - y0)
                    fx0 = max(0, -xp); fx1 = fx0 + (x1 - x0)

                    canvas_chunk[f_idx:f_idx+1, :, y0:y1, x0:x1] = resized_fg[:, :, fy0:fy1, fx0:fx1]
                    valid_chunk[f_idx:f_idx+1, :, y0:y1, x0:x1] = 1.0
                    del resized_fg

                    # Apply exact rigid rotation via affine grid
                    angle = angles_rad[global_idx]
                    if angle != 0.0:
                        c, s_rot = math.cos(angle), math.sin(angle)
                        theta = torch.tensor([
                            [c, -s_rot * target_height / target_width, 0.0],
                            [s_rot * target_width / target_height, c, 0.0],
                        ], device="cuda", dtype=torch.float32).unsqueeze(0)
                        grid = F.affine_grid(theta, (1, 3, target_height, target_width), align_corners=False)
                        canvas_chunk[f_idx:f_idx+1] = F.grid_sample(
                            canvas_chunk[f_idx:f_idx+1], grid, mode="bicubic", padding_mode="zeros", align_corners=False
                        ).clamp(0.0, 1.0)
                        valid_chunk[f_idx:f_idx+1] = F.grid_sample(
                            valid_chunk[f_idx:f_idx+1], grid, mode="bilinear", padding_mode="zeros", align_corners=False
                        )

                del raw_batch

                # 3. Compute GPU morphological erosion and smoothstep feathering on the exact rotated quad
                mask_chunk = valid_chunk.clamp(0.0, 1.0)
                # Adaptive clamp so extreme erosion values never destroy zoomed-out frames
                min_dim = float(min(new_w_t[chunk_start:chunk_end].min().item(), new_h_t[chunk_start:chunk_end].min().item()))
                actual_erode = min(erode_px, max(1, int(min_dim * 0.08))) if erode_px > 0 else 0
                actual_feather = min(feather_px, max(1, int(min_dim * 0.08))) if feather_px > 0 else 0

                if actual_erode > 0:
                    k_erode = 2 * actual_erode + 1
                    # Morphological erosion on GPU: -max_pool2d(-mask)
                    mask_chunk = -F.max_pool2d(-mask_chunk, kernel_size=k_erode, stride=1, padding=actual_erode)

                if actual_feather > 0:
                    k_feather = 2 * actual_feather + 1
                    mask_chunk = F.avg_pool2d(mask_chunk, kernel_size=k_feather, stride=1, padding=actual_feather)
                    mask_chunk = mask_chunk * mask_chunk * (3.0 - 2.0 * mask_chunk) # smoothstep
                del valid_chunk

                # 4. Composite on GPU
                comp_chunk = mask_chunk * canvas_chunk + (1.0 - mask_chunk) * upscaled_bg
                del upscaled_bg, canvas_chunk, mask_chunk

                # 5. Direct copy to output mapped buffer
                out_composite[chunk_start:chunk_end] = comp_chunk.permute(0, 2, 3, 1).cpu()
                del comp_chunk
                gc.collect()
                torch.cuda.empty_cache()

                if (chunk_end % 32 == 0) or chunk_end == B:
                    print(f"[RTX4KStreamedComposite] Processed {chunk_end}/{B} frames...")
        finally:
            if native_stream is not None:
                native_stream.close()
            if sr_ctx is not None:
                try:
                    sr_ctx.__exit__(None, None, None)
                except Exception:
                    pass

        print(f"[RTX4KStreamedComposite] Finished 4K composite successfully! Shape: {out_composite.shape}")
        return (RTX4KStream(mapped_output, B, target_width, target_height),)


NODE_CLASS_MAPPINGS = {
    "RTX4KStreamedComposite": RTX4KStreamedComposite,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RTX4KStreamedComposite": "RTX 4K Streamed Composite (RAM-Safe 161+ frames)",
}
