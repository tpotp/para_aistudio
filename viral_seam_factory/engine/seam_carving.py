from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import SeamCarvingConfig

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def wrapper(fn):
            return fn
        return wrapper


@njit(cache=True)
def _dp_vertical_seam_numba(energy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Avidan-Shamir DP exacto en CPU compilada con Numba."""
    h, w = energy.shape
    dp = energy.copy()
    backtrack = np.zeros((h, w), dtype=np.int32)

    for y in range(1, h):
        for x in range(w):
            best_x = x
            best_val = dp[y - 1, x]
            if x > 0 and dp[y - 1, x - 1] < best_val:
                best_val = dp[y - 1, x - 1]
                best_x = x - 1
            if x + 1 < w and dp[y - 1, x + 1] < best_val:
                best_val = dp[y - 1, x + 1]
                best_x = x + 1
            dp[y, x] += best_val
            backtrack[y, x] = best_x

    seam = np.zeros(h, dtype=np.int32)
    seam[h - 1] = np.argmin(dp[h - 1])
    for y in range(h - 2, -1, -1):
        seam[y] = backtrack[y + 1, seam[y + 1]]
    return seam, dp


def compute_sobel_energy(gray: np.ndarray) -> np.ndarray:
    """Energía de gradiente de luminancia Sobel: |dI/dx| + |dI/dy|."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gx) + np.abs(gy)


def _remove_vertical_seam_rgb(img: np.ndarray, seam: np.ndarray) -> np.ndarray:
    h, w, c = img.shape
    mask = np.ones((h, w), dtype=bool)
    rows = np.arange(h)
    mask[rows, seam] = False
    return img[mask].reshape((h, w - 1, c))


def carve_seams_discrete(
    frame_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    face_cascade: Optional[cv2.CascadeClassifier] = None,
    face_weight: float = 4.0,
) -> np.ndarray:
    """
    Modo discreto fiel al algoritmo Avidan-Shamir (usado también para pruebas de paridad).
    Para reducciones grandes conviene correrlo en proxy y reescalar o usar seam_carving_gpu.
    """
    img = frame_bgr.copy()
    # Primero ajusta altura rotando si hace falta
    while img.shape[1] > target_w:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        energy = compute_sobel_energy(gray)
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(
                (gray * 255).astype(np.uint8), scaleFactor=1.15, minNeighbors=4, minSize=(24, 24)
            )
            for (fx, fy, fw, fh) in faces:
                energy[fy : fy + fh, fx : fx + fw] *= (1.0 + face_weight)
        seam, _ = _dp_vertical_seam_numba(energy)
        img = _remove_vertical_seam_rgb(img, seam)

    if img.shape[0] > target_h:
        rot = np.rot90(img, 1)
        while rot.shape[1] > target_h:
            gray = cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            energy = compute_sobel_energy(gray)
            seam, _ = _dp_vertical_seam_numba(energy)
            rot = _remove_vertical_seam_rgb(rot, seam)
        img = np.rot90(rot, 3)

    if img.shape[1] != target_w or img.shape[0] != target_h:
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return img


def extract_audio_envelope(audio_pcm_s16: np.ndarray, sample_rate: int, total_frames: int, fps: float) -> np.ndarray:
    """
    Extrae envolvente audio-reactiva normalizada [0..1] por frame usando energía RMS + graves FFT.
    """
    if audio_pcm_s16.size == 0 or total_frames <= 0:
        return np.zeros(max(1, total_frames), dtype=np.float32)

    if audio_pcm_s16.ndim == 2:
        mono = audio_pcm_s16.mean(axis=1).astype(np.float32) / 32768.0
    else:
        mono = audio_pcm_s16.astype(np.float32) / 32768.0

    samples_per_frame = max(1, int(sample_rate / max(1.0, fps)))
    env = np.zeros(total_frames, dtype=np.float32)

    for i in range(total_frames):
        s0 = i * samples_per_frame
        s1 = min(len(mono), s0 + samples_per_frame * 2)
        if s0 >= len(mono):
            break
        chunk = mono[s0:s1]
        if chunk.size < 16:
            continue
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        low_bins = max(2, len(spec) // 8)
        bass = float(np.mean(spec[:low_bins])) / max(1.0, float(len(chunk)) * 0.25)
        env[i] = 0.55 * rms * 3.5 + 0.45 * bass

    p95 = float(np.percentile(env, 95)) if env.size else 1.0
    norm = max(1e-4, p95)
    env = np.clip(env / norm, 0.0, 1.35)
    return env


class SeamCarvingEngine:
    """
    Motor Seam Carving acelerado en GPU (PyTorch CUDA en T4 x2) con respaldo CPU.
    Implementa:
      - Energía Sobel + acoplamiento temporal |I_t - I_{t-1}| + protección facial Haar.
      - Malla conformal híbrida (Scale-and-Stretch) modulada por envolvente FFT.
      - Modos: axis ('both'|'vert'|'horiz'), polarity ('beats'|'silence'),
        response ('liquid'|'strobe'), strength (default 1.65).
    """

    def __init__(self, cfg: Optional[SeamCarvingConfig] = None, device: Optional[str] = None) -> None:
        self.cfg = cfg or SeamCarvingConfig()
        if device:
            self.device = device
        elif TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda:0"
        else:
            self.device = "cpu"

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            self.face_cascade = None

        self._prev_gray_proxy: Optional[np.ndarray] = None
        self._prev_grid_x: Optional[np.ndarray] = None
        self._prev_grid_y: Optional[np.ndarray] = None
        self._frame_idx: int = 0
        logger.info("SeamCarvingEngine iniciado en device=%s", self.device)

    def reset_temporal_state(self) -> None:
        self._prev_gray_proxy = None
        self._prev_grid_x = None
        self._prev_grid_y = None
        self._frame_idx = 0

    def _compute_energy_proxy(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, int, int]:
        h, w = frame_bgr.shape[:2]
        pw = min(self.cfg.proxy_width, w)
        ph = max(64, int(round(h * (pw / float(w)))))
        small = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        energy = compute_sobel_energy(gray)

        # Acoplamiento temporal |I_t - I_{t-1}|
        if self._prev_gray_proxy is not None and self._prev_gray_proxy.shape == gray.shape:
            motion = np.abs(gray - self._prev_gray_proxy)
            energy = energy + 0.65 * motion
        self._prev_gray_proxy = gray

        # Protección explícita de rostros (cada 3 frames para ahorrar CPU)
        if self.face_cascade is not None and (self._frame_idx % 3 == 0):
            faces = self.face_cascade.detectMultiScale(
                (gray * 255).astype(np.uint8), scaleFactor=1.18, minNeighbors=4, minSize=(18, 18)
            )
            for (fx, fy, fw, fh) in faces:
                energy[fy : fy + fh, fx : fx + fw] += self.cfg.face_protect_weight

        # Suavizado espacial del mapa de importancia (evita costuras abruptas)
        energy = cv2.GaussianBlur(energy, (9, 9), 2.2) + 1e-3
        return energy, pw, ph

    def _build_conformal_warp(
        self,
        energy: np.ndarray,
        audio_level: float,
        out_w: int,
        out_h: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convierte la densidad de energía en una malla conformal 2D suave.
        Las zonas de baja energía (cielo/paredes) absorben la compresión 16:9->9:16
        y la deformación líquida audio-reactiva; sujetos/rostros mantienen proporción.
        """
        ph, pw = energy.shape
        norm_e = energy / (np.mean(energy) + 1e-6)
        inv_e = 1.0 / (0.35 + norm_e)  # Mayor compresión donde la energía es baja

        if self.cfg.polarity == "silence":
            drive = max(0.05, 1.15 - audio_level)
        else:
            drive = max(0.05, audio_level)

        if self.cfg.response == "strobe":
            pulse = 1.0 if drive > 0.62 else 0.18
            drive = drive * pulse
        else:
            # Líquido ondulante suave
            wave = 0.5 + 0.5 * np.sin(self._frame_idx * 0.22)
            drive = drive * (0.7 + 0.45 * wave)

        strength = max(0.1, float(self.cfg.strength))
        # Keep the full UI range useful; the former cap made high slider values
        # indistinguishable once the gain reached 1.35.
        warp_gain = np.clip((strength - 0.3) * 0.55 * drive, 0.0, 2.0)

        # Perfiles de importancia por columna y fila
        col_importance = np.mean(norm_e, axis=0)
        row_importance = np.mean(norm_e, axis=1)

        # Cuánta compresión conformal se requiere según cambio de aspect ratio
        # (ej. 16:9 -> 9:16 comprime horizontalmente; mantenemos sujetos centrados en baja compresión)
        col_weight = 1.0 + warp_gain * (1.0 / (0.4 + col_importance))
        row_weight = 1.0 + warp_gain * 0.65 * (1.0 / (0.4 + row_importance))

        if self.cfg.axis == "horiz":
            row_weight = np.ones_like(row_weight)
        elif self.cfg.axis == "vert":
            col_weight = np.ones_like(col_weight)

        # Mapeo acumulado inverso (de coordenada de salida [-1, 1] a coordenada fuente [-1, 1])
        # Donde col_weight es alto (baja energía), avanza más rápido en el espacio fuente (se comprime).
        # Donde col_importance es alto (alta energía), avanza más lento (preserva sujeto).
        cdf_x = np.cumsum(col_weight)
        cdf_x = (cdf_x - cdf_x[0]) / max(1e-6, cdf_x[-1] - cdf_x[0])

        cdf_y = np.cumsum(row_weight)
        cdf_y = (cdf_y - cdf_y[0]) / max(1e-6, cdf_y[-1] - cdf_y[0])

        # Invertimos CDF para obtener sample grid monotónico en [0, 1]
        u_out = np.linspace(0.0, 1.0, pw, dtype=np.float32)
        v_out = np.linspace(0.0, 1.0, ph, dtype=np.float32)
        src_x_1d = np.interp(u_out, cdf_x, u_out).astype(np.float32)
        src_y_1d = np.interp(v_out, cdf_y, v_out).astype(np.float32)

        grid_x = np.tile(src_x_1d[None, :], (ph, 1))
        grid_y = np.tile(src_y_1d[:, None], (1, pw))

        # Ondulación orgánica 2D guiada por inv_e (suavizada para evitar artefactos)
        phase = self._frame_idx * 0.18
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        ripple_x = np.sin((yy / max(1, ph)) * 6.283 + phase) * inv_e * 0.018 * warp_gain
        ripple_y = np.cos((xx / max(1, pw)) * 6.283 - phase * 0.8) * inv_e * 0.014 * warp_gain

        if self.cfg.axis in ("both", "horiz"):
            grid_x = grid_x + ripple_x
        if self.cfg.axis in ("both", "vert"):
            grid_y = grid_y + ripple_y

        # Estabilización temporal EMA
        alpha = float(np.clip(self.cfg.temporal_alpha, 0.0, 0.95))
        if self._prev_grid_x is not None and self._prev_grid_x.shape == grid_x.shape:
            grid_x = alpha * self._prev_grid_x + (1.0 - alpha) * grid_x
            grid_y = alpha * self._prev_grid_y + (1.0 - alpha) * grid_y

        self._prev_grid_x = grid_x
        self._prev_grid_y = grid_y

        # Convertir [0, 1] -> [-1, 1] para torch grid_sample / escala de salida
        gx_norm = np.clip(grid_x * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
        gy_norm = np.clip(grid_y * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
        return gx_norm, gy_norm

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        out_w: int,
        out_h: int,
        audio_level: float = 0.5,
    ) -> np.ndarray:
        if self.cfg.mode == "discrete_dp":
            out = carve_seams_discrete(
                frame_bgr, out_w, out_h, self.face_cascade, self.cfg.face_protect_weight
            )
            self._frame_idx += 1
            return out

        energy, _, _ = self._compute_energy_proxy(frame_bgr)
        gx_norm, gy_norm = self._build_conformal_warp(energy, audio_level, out_w, out_h)
        self._frame_idx += 1

        if TORCH_AVAILABLE:
            src_t = torch.from_numpy(frame_bgr).to(self.device, non_blocking=True)
            src_t = src_t.permute(2, 0, 1).unsqueeze(0).float()  # (1, 3, H, W)

            grid_np = np.stack([gx_norm, gy_norm], axis=-1)[None, ...]  # (1, ph, pw, 2)
            grid_t = torch.from_numpy(grid_np).to(self.device, non_blocking=True)
            grid_t = F.interpolate(
                grid_t.permute(0, 3, 1, 2),
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=True,
            ).permute(0, 2, 3, 1)

            warped = F.grid_sample(src_t, grid_t, mode="bilinear", padding_mode="border", align_corners=True)
            out = warped.squeeze(0).permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
            return out

        # Fallback puro OpenCV remap en CPU
        h, w = frame_bgr.shape[:2]
        map_x = cv2.resize(((gx_norm + 1.0) * 0.5 * (w - 1)), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        map_y = cv2.resize(((gy_norm + 1.0) * 0.5 * (h - 1)), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return cv2.remap(frame_bgr, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
