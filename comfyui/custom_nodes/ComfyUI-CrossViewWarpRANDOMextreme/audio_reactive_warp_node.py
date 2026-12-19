import gc
import importlib
import json
import math
import os
import sys
from collections.abc import Mapping

import numpy as np
import scipy.ndimage
import scipy.signal
import torch
import torch.nn.functional as F

# Attempt to locate and import CrossViewWarp from standard locations
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

candidate_paths = [
    os.path.join(parent_dir, "ComfyUI-CrossViewWarp"),
    os.path.join(parent_dir, "ComfyUI-CrossViewWrap"),
    os.path.join(current_dir, "..", "ComfyUI-CrossViewWarp"),
]

for p in candidate_paths:
    norm_p = os.path.abspath(p)
    if os.path.exists(norm_p) and norm_p not in sys.path:
        sys.path.insert(0, norm_p)

try:
    from crossview_warp_node import CrossViewWarp, _parse_keyframes, _prepare_path, _sample_path
except ImportError:
    class CrossViewWarp:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}, "optional": {}}

        def build(self, *args, **kwargs):
            raise ImportError(
                "Could not import CrossViewWarp. Please ensure ComfyUI-CrossViewWarp is installed in custom_nodes."
            )

    _parse_keyframes = None
    _prepare_path = None
    _sample_path = None

try:
    from .holophonic_dsp import spatialize_holophonic_audio
except ImportError:
    try:
        from holophonic_dsp import spatialize_holophonic_audio
    except ImportError:
        spatialize_holophonic_audio = None

_SYNC_FILE = os.path.join(current_dir, "audio_trajectory_sync.json")
_GLOBAL_TRAJ_CACHE = {}


def _clear_sync_file():
    """Reset audio_trajectory_sync.json at the start of a new render or non-Meta-Batch run."""
    try:
        with open(_SYNC_FILE, "w", encoding="utf-8") as f:
            json.dump({"batches": []}, f)
    except Exception:
        pass


def _write_sync_entry(preset_name: str, kf_list: list):
    """Write trajectory info to sync file for CrossViewHolophonicSpatializer."""
    try:
        data = {"batches": []}
        if os.path.exists(_SYNC_FILE):
            with open(_SYNC_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        if not isinstance(data, dict) or "batches" not in data:
            data = {"batches": []}
        data["batches"].append({"name": f"audio_sync_{preset_name}", "keyframes": kf_list})
        with open(_SYNC_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def _get_vhs_metabatch_info():
    """
    Detect active VHS Meta-Batch via batch_state._active_manager_ref in sys.modules
    (handles ComfyUI custom_node package names like ComfyUI-VideoHelperSuite.videohelpersuite.batch_state).
    Returns dict with batch_idx, frames_per_batch, overlap, total_batches, is_last, uid, or None.
    """
    try:
        bs = None
        for mod_name, mod in list(sys.modules.items()):
            if mod is not None and mod_name.endswith("batch_state") and hasattr(mod, "_active_manager_ref"):
                bs = mod
                break
        if bs is None:
            import videohelpersuite.batch_state as bs
        ref = getattr(bs, "_active_manager_ref", None)
        if ref is None:
            return None
        mgr = ref() if callable(ref) else ref
        if mgr is None:
            return None
        batch_idx = int(getattr(mgr, "current_requeue", 0))
        frames_per_batch = int(getattr(mgr, "frames_per_batch", 0))
        overlap = int(getattr(mgr, "overlap", 0))
        if frames_per_batch <= 0:
            return None
        total_b = None
        try:
            total_b = mgr.calculate_total_batches()
        except Exception:
            total_b = None
        has_closed = bool(getattr(mgr, "has_closed_inputs", False))
        is_last = has_closed or (total_b is not None and (batch_idx + 1) >= int(total_b))
        uid = str(getattr(mgr, "unique_id", None) or "default")
        tf = getattr(mgr, "total_frames", None)
        total_frames = int(tf) if tf is not None and tf != float("inf") and tf > 0 else None
        return {
            "batch_idx": max(0, batch_idx),
            "frames_per_batch": frames_per_batch,
            "overlap": max(0, overlap),
            "total_batches": int(total_b) if total_b is not None else None,
            "total_frames": total_frames,
            "is_last": is_last,
            "uid": uid,
        }
    except Exception:
        return None


def _slice_audio_for_batch(audio, start_frame: int, num_frames: int, fps: float):
    """
    Slice normalized AUDIO Mapping/dict to [start_frame, start_frame + num_frames) at fps
    when the input audio spans more than a single batch.
    """
    if audio is None or not isinstance(audio, Mapping):
        return audio
    wav = audio.get("waveform")
    sr = int(audio.get("sample_rate", 44100))
    if wav is None:
        return audio

    fps = max(1.0, float(fps))
    batch_samples = max(1, int(round(float(num_frames) / fps * sr)))
    start_sample = max(0, int(round(float(start_frame) / fps * sr)))

    if torch.is_tensor(wav):
        total_samples = int(wav.shape[-1])
        # Only slice if audio is clearly longer than a single batch (i.e. full-clip audio)
        if total_samples <= batch_samples + int(0.05 * sr):
            return audio
        if start_sample >= total_samples:
            return audio
        end_sample = min(total_samples, start_sample + batch_samples)
        sliced = wav[..., start_sample:end_sample].contiguous()
        return {"waveform": sliced, "sample_rate": sr}

    arr = np.asarray(wav)
    total_samples = int(arr.shape[-1]) if arr.ndim > 0 else 0
    if total_samples <= batch_samples + int(0.05 * sr) or start_sample >= total_samples:
        return audio
    end_sample = min(total_samples, start_sample + batch_samples)
    sliced = arr[..., start_sample:end_sample]
    return {"waveform": torch.from_numpy(np.ascontiguousarray(sliced)), "sample_rate": sr}


def _fit_audio_to_frames(audio, num_frames: int, fps: float):
    """Make the audio window exactly match the frames analyzed by this node."""
    if audio is None or not isinstance(audio, Mapping):
        return audio
    wav = audio.get("waveform")
    if wav is None:
        return audio
    sr = int(audio.get("sample_rate", 44100))
    target = max(1, int(round(float(num_frames) / max(1.0, float(fps)) * sr)))
    if torch.is_tensor(wav):
        current = int(wav.shape[-1])
        if current > target:
            wav = wav[..., :target]
        elif current < target:
            wav = F.pad(wav, (0, target - current))
        result = dict(audio)
        result["waveform"] = wav.contiguous()
        return result
    arr = np.asarray(wav)
    current = int(arr.shape[-1]) if arr.ndim else 0
    if current > target:
        arr = arr[..., :target]
    elif current < target:
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, target - current)])
    result = dict(audio)
    result["waveform"] = torch.from_numpy(np.ascontiguousarray(arr))
    return result


# ==============================================================================
# Music Video Style Presets
# ==============================================================================

STYLE_PRESETS = {
    "vocal_intimate_dolly": {
        "dolly_vocal_bias": 1.25,
        "dolly_bass_bias": 0.35,
        "orbit_speed_bias": 0.45,
        "pan_freq_hz": 0.22,
        "tilt_freq_hz": 0.16,
        "roll_beat_bias": 0.40,
        "smooth_mult": 1.15,
        "attack_ms": 45.0,
        "release_ms": 320.0,
    },
    "bass_punch_dynamic": {
        "dolly_vocal_bias": 0.45,
        "dolly_bass_bias": 1.35,
        "orbit_speed_bias": 0.85,
        "pan_freq_hz": 0.38,
        "tilt_freq_hz": 0.28,
        "roll_beat_bias": 1.15,
        "smooth_mult": 0.80,
        "attack_ms": 20.0,
        "release_ms": 180.0,
    },
    "cinematic_orbit_flow": {
        "dolly_vocal_bias": 0.80,
        "dolly_bass_bias": 0.60,
        "orbit_speed_bias": 1.35,
        "pan_freq_hz": 0.18,
        "tilt_freq_hz": 0.14,
        "roll_beat_bias": 0.35,
        "smooth_mult": 1.30,
        "attack_ms": 60.0,
        "release_ms": 380.0,
    },
    "energetic_music_video": {
        "dolly_vocal_bias": 0.95,
        "dolly_bass_bias": 1.05,
        "orbit_speed_bias": 1.10,
        "pan_freq_hz": 0.34,
        "tilt_freq_hz": 0.26,
        "roll_beat_bias": 1.00,
        "smooth_mult": 0.90,
        "attack_ms": 25.0,
        "release_ms": 220.0,
    },
    "dreamy_float_ballad": {
        "dolly_vocal_bias": 1.10,
        "dolly_bass_bias": 0.25,
        "orbit_speed_bias": 0.55,
        "pan_freq_hz": 0.12,
        "tilt_freq_hz": 0.10,
        "roll_beat_bias": 0.20,
        "smooth_mult": 1.50,
        "attack_ms": 90.0,
        "release_ms": 480.0,
    },
    "aggressive_fpv_beat": {
        "dolly_vocal_bias": 0.55,
        "dolly_bass_bias": 1.45,
        "orbit_speed_bias": 1.45,
        "pan_freq_hz": 0.48,
        "tilt_freq_hz": 0.36,
        "roll_beat_bias": 1.45,
        "smooth_mult": 0.65,
        "attack_ms": 15.0,
        "release_ms": 140.0,
    },
    "drone_hummingbird_flutter": {
        "dolly_vocal_bias": 1.85,
        "dolly_bass_bias": 0.65,
        "orbit_speed_bias": 1.65,
        "pan_freq_hz": 0.48,
        "tilt_freq_hz": 0.36,
        "roll_beat_bias": 1.25,
        "smooth_mult": 0.50,
        "attack_ms": 12.0,
        "release_ms": 145.0,
        "hummingbird_mode": True,
        "wide_pullout_min": 2.8,
        "wide_pullout_max": 4.2,
        "macro_dive_min": 0.14,
        "macro_dive_max": 0.28,
    },
    "bumblebee_fly_cinema": {
        "dolly_vocal_bias": 2.00,
        "dolly_bass_bias": 0.75,
        "orbit_speed_bias": 1.90,
        "pan_freq_hz": 0.62,
        "tilt_freq_hz": 0.46,
        "roll_beat_bias": 1.45,
        "smooth_mult": 0.42,
        "attack_ms": 9.0,
        "release_ms": 125.0,
        "hummingbird_mode": True,
        "wide_pullout_min": 3.0,
        "wide_pullout_max": 4.2,
        "macro_dive_min": 0.14,
        "macro_dive_max": 0.26,
    },
    "bullet_time_spiral_cinema": {
        "dolly_vocal_bias": 0.85,
        "dolly_bass_bias": 0.80,
        "orbit_speed_bias": 1.00,
        "pan_freq_hz": 0.15,
        "tilt_freq_hz": 0.12,
        "roll_beat_bias": 0.35,
        "smooth_mult": 1.35,
        "attack_ms": 28.0,
        "release_ms": 340.0,
        "bullet_time_mode": True,
    },
}

PRESET_NAMES = list(STYLE_PRESETS.keys())


# ==============================================================================
# Audio Normalization & Analysis Helpers (Frame-by-Frame at Video FPS)
# ==============================================================================

def _normalize_audio_waveform(
    wav_np: np.ndarray,
    target_peak: float = 0.95,
    target_rms: float = 0.20,
) -> np.ndarray:
    """
    Normalize audio waveform in-place-safe float32:
      1) Remove DC offset per channel (along last axis).
      2) Balance RMS loudness (active-region aware) so quiet & loud voices
         drive consistent reactivity without amplifying pure silence.
      3) Soft-limit extreme transients if needed, then peak-normalize to 0.95.
    """
    arr = np.asarray(wav_np, dtype=np.float32)
    if arr.size == 0:
        return arr

    arr = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)

    # 1. Remove DC offset along time axis (-1)
    dc = np.mean(arr, axis=-1, keepdims=True)
    arr = arr - dc

    max_abs = float(np.max(np.abs(arr)))
    if max_abs < 1e-7:
        return np.zeros_like(arr, dtype=np.float32)

    # 2. RMS loudness balancing (measure active samples to avoid silence bias)
    abs_arr = np.abs(arr)
    active_thresh = max(1e-5, max_abs * 0.03)
    active_mask = abs_arr >= active_thresh
    if np.any(active_mask):
        rms = float(np.sqrt(np.mean(arr[active_mask] ** 2) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))

    if rms > 1e-7:
        rms_gain = float(np.clip(target_rms / rms, 0.20, 20.0))
        arr = arr * rms_gain

    # 3. Gentle soft-knee limiting if RMS boost pushed transients above target_peak,
    #    followed by exact peak normalization to target_peak (0.95).
    post_peak = float(np.max(np.abs(arr)))
    if post_peak > target_peak:
        # Soft-clip only the portion exceeding 0.85 * target_peak to preserve RMS balance
        knee = 0.85 * target_peak
        over = np.maximum(np.abs(arr) - knee, 0.0)
        headroom = max(target_peak - knee, 1e-4)
        compressed = knee + headroom * np.tanh(over / headroom)
        arr = np.where(np.abs(arr) > knee, np.sign(arr) * compressed, arr)
        post_peak = float(np.max(np.abs(arr)))

    if post_peak > 1e-7:
        arr = arr * (target_peak / post_peak)

    return np.clip(arr, -target_peak, target_peak).astype(np.float32)


def _normalize_audio_dict(audio, target_peak: float = 0.95, target_rms: float = 0.20):
    """
    Return a normalized copy of a ComfyUI AUDIO dict or Mapping/LazyAudioMap
    (DC offset removed, RMS balanced, peak normalized to 0.95) preserving shape,
    device, and sample_rate.
    """
    if audio is None or not isinstance(audio, Mapping):
        return audio

    wav = audio.get("waveform")
    sr = int(audio.get("sample_rate", 44100))
    if wav is None:
        return audio

    if torch.is_tensor(wav):
        if wav.numel() == 0:
            return audio
        orig_device = wav.device
        orig_dtype = wav.dtype
        wav_np = wav.detach().cpu().numpy().astype(np.float32)
        norm_np = _normalize_audio_waveform(wav_np, target_peak=target_peak, target_rms=target_rms)
        norm_t = torch.from_numpy(norm_np).to(device=orig_device, dtype=orig_dtype if orig_dtype.is_floating_point else torch.float32)
        return {"waveform": norm_t, "sample_rate": sr}

    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return audio
    norm_np = _normalize_audio_waveform(arr, target_peak=target_peak, target_rms=target_rms)
    return {"waveform": torch.from_numpy(norm_np), "sample_rate": sr}


def _extract_mono_audio(audio):
    """Extract normalized 1D float32 mono numpy array and sample rate from ComfyUI AUDIO dict/Mapping."""
    if audio is None or not isinstance(audio, Mapping):
        return None, 44100
    wav = audio.get("waveform")
    sr = int(audio.get("sample_rate", 44100))
    if wav is None:
        return None, sr

    if torch.is_tensor(wav):
        if wav.numel() == 0:
            return None, sr
        if wav.dim() == 3:
            mono = wav.squeeze(0).mean(dim=0).detach().cpu().numpy().astype(np.float32)
        elif wav.dim() == 2 and wav.shape[0] > 1:
            mono = wav.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        elif wav.dim() == 2:
            mono = wav[0].detach().cpu().numpy().astype(np.float32)
        else:
            mono = wav.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(wav, dtype=np.float32)
        if arr.size == 0:
            return None, sr
        if arr.ndim == 3:
            mono = arr[0].mean(axis=0)
        elif arr.ndim == 2 and arr.shape[0] > 1:
            mono = arr.mean(axis=0)
        else:
            mono = arr.ravel()

    mono = np.where(np.isfinite(mono), mono, 0.0).astype(np.float32)
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-8:
        return None, sr

    # Ensure mono signal is DC-free, RMS-balanced, and peak-normalized to 0.95
    mono = _normalize_audio_waveform(mono, target_peak=0.95, target_rms=0.20)
    if float(np.max(np.abs(mono))) < 1e-8:
        return None, sr
    return mono, max(8000, sr)


def _robust_norm(x: np.ndarray, p_high: float = 95.0, valid_len: int = None) -> np.ndarray:
    """Normalize non-negative array to [0, 1] using robust percentile scaling."""
    if x.size == 0:
        return x
    ref = x[:valid_len] if (valid_len is not None and 0 < valid_len < x.size) else x
    lo = float(np.percentile(ref, 5.0))
    hi = float(np.percentile(ref, p_high))
    span = max(hi - lo, 1e-9)
    return np.clip((x - lo) / span, 0.0, 1.0).astype(np.float32)


def _attack_release_envelope(x: np.ndarray, fps: float, attack_ms: float, release_ms: float) -> np.ndarray:
    """Asymmetric attack/release envelope follower at video frame rate."""
    if x.size == 0:
        return x
    dt = 1.0 / max(1.0, fps)
    a_att = 1.0 - math.exp(-dt / max(attack_ms / 1000.0, 1e-4))
    a_rel = 1.0 - math.exp(-dt / max(release_ms / 1000.0, 1e-4))

    out = np.empty_like(x, dtype=np.float32)
    cur = float(x[0])
    for i in range(len(x)):
        val = float(x[i])
        alpha = a_att if val > cur else a_rel
        cur = cur + alpha * (val - cur)
        out[i] = cur
    return out


def _analyze_audio_per_frame(
    mono: np.ndarray,
    sample_rate: int,
    num_frames: int,
    fps: float,
    attack_ms: float,
    release_ms: float,
    onset_threshold: float,
    valid_frames: int = None,
) -> dict:
    """
    Analyze audio frame-by-frame aligned to video FPS:
      - RMS energy
      - Dynamic envelope (attack/release)
      - Bass band (20 - 160 Hz)
      - Vocal-Mid band (300 - 3400 Hz)
      - High band (4000 - 16000 Hz)
      - Spectral flux & onset/beat pulse
      - Vocal syllabic attack & vocal envelope derivative (for cadence-driven acceleration)
    """
    win_len = max(1024, int(round(sample_rate / max(fps, 1.0) * 2.0)))
    # Round up to next power of 2 for fast FFT
    n_fft = 1 << (win_len - 1).bit_length()
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    bass_mask = (freqs >= 20.0) & (freqs <= 160.0)
    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    high_mask = (freqs >= 4000.0) & (freqs <= min(16000.0, sample_rate * 0.48))

    rms_raw = np.zeros(num_frames, dtype=np.float32)
    bass_raw = np.zeros(num_frames, dtype=np.float32)
    vocal_raw = np.zeros(num_frames, dtype=np.float32)
    high_raw = np.zeros(num_frames, dtype=np.float32)
    flux_raw = np.zeros(num_frames, dtype=np.float32)
    vocal_flux_raw = np.zeros(num_frames, dtype=np.float32)

    prev_log_spec = None
    prev_vocal_log_spec = None
    half = n_fft // 2
    n_samples = len(mono)

    for k in range(num_frames):
        center = int(round((k + 0.5) / fps * sample_rate))
        s0 = center - half
        s1 = s0 + n_fft

        seg = np.zeros(n_fft, dtype=np.float32)
        src_0 = max(0, s0)
        src_1 = min(n_samples, s1)
        if src_1 > src_0:
            dst_0 = src_0 - s0
            dst_1 = dst_0 + (src_1 - src_0)
            seg[dst_0:dst_1] = mono[src_0:src_1]

        rms_raw[k] = math.sqrt(float(np.mean(seg * seg)) + 1e-12)

        spec = np.abs(np.fft.rfft(seg * window))
        power = spec * spec

        if bass_mask.any():
            bass_raw[k] = math.sqrt(float(np.mean(power[bass_mask])) + 1e-12)
        if vocal_mask.any():
            vocal_raw[k] = math.sqrt(float(np.mean(power[vocal_mask])) + 1e-12)
        if high_mask.any():
            high_raw[k] = math.sqrt(float(np.mean(power[high_mask])) + 1e-12)

        log_spec = np.log1p(spec)
        if prev_log_spec is not None:
            diff = log_spec - prev_log_spec
            flux_raw[k] = float(np.sum(np.maximum(diff, 0.0)))
        prev_log_spec = log_spec

        if vocal_mask.any():
            v_log_spec = log_spec[vocal_mask]
            if prev_vocal_log_spec is not None:
                v_diff = v_log_spec - prev_vocal_log_spec
                vocal_flux_raw[k] = float(np.sum(np.maximum(v_diff, 0.0)))
            prev_vocal_log_spec = v_log_spec

    rms_norm = _robust_norm(rms_raw, valid_len=valid_frames)
    bass_norm = _robust_norm(bass_raw, valid_len=valid_frames)
    vocal_norm = _robust_norm(vocal_raw, valid_len=valid_frames)
    high_norm = _robust_norm(high_raw, valid_len=valid_frames)
    flux_norm = _robust_norm(flux_raw, p_high=97.0, valid_len=valid_frames)
    vocal_flux_norm = _robust_norm(vocal_flux_raw, p_high=97.0, valid_len=valid_frames)

    # Dynamic envelopes
    env = _attack_release_envelope(rms_norm, fps, attack_ms, release_ms)
    bass_env = _attack_release_envelope(bass_norm, fps, max(12.0, attack_ms * 0.6), release_ms * 0.85)
    vocal_env = _attack_release_envelope(vocal_norm, fps, attack_ms * 1.2, release_ms * 1.25)
    vocal_fast_env = _attack_release_envelope(vocal_norm, fps, max(8.0, attack_ms * 0.45), max(60.0, release_ms * 0.45))
    high_env = _attack_release_envelope(high_norm, fps, max(10.0, attack_ms * 0.5), release_ms * 0.7)

    # Vocal envelope derivative (positive rise = syllabic onset/cadence acceleration)
    if num_frames >= 2:
        vocal_deriv = np.maximum(np.gradient(vocal_fast_env), 0.0).astype(np.float32)
    else:
        vocal_deriv = np.zeros(num_frames, dtype=np.float32)
    vocal_deriv_norm = _robust_norm(vocal_deriv, p_high=96.0, valid_len=valid_frames)

    # Onset / Beat detection via adaptive local moving average of spectral flux
    win_frames = max(3, int(round(fps * 0.35)))
    local_mean = scipy.ndimage.uniform_filter1d(flux_norm, size=win_frames, mode="nearest")
    local_std = np.maximum(
        scipy.ndimage.uniform_filter1d(np.abs(flux_norm - local_mean), size=win_frames, mode="nearest"),
        0.04,
    )
    thresh = local_mean + onset_threshold * local_std
    onset_peaks = np.clip((flux_norm - thresh) / np.maximum(1.0 - thresh, 0.15), 0.0, 1.0).astype(np.float32)

    # Smooth onset pulse with fast attack and musical decay
    onset_env = _attack_release_envelope(onset_peaks, fps, attack_ms=8.0, release_ms=max(140.0, release_ms * 0.75))

    # Syllabic attack envelope (combines vocal spectral flux + positive vocal envelope derivative)
    v_win = max(3, int(round(fps * 0.25)))
    v_local_mean = scipy.ndimage.uniform_filter1d(vocal_flux_norm, size=v_win, mode="nearest")
    v_local_std = np.maximum(
        scipy.ndimage.uniform_filter1d(np.abs(vocal_flux_norm - v_local_mean), size=v_win, mode="nearest"),
        0.035,
    )
    v_thresh = v_local_mean + max(0.6, onset_threshold * 0.75) * v_local_std
    v_syllable_peaks = np.clip((vocal_flux_norm - v_thresh) / np.maximum(1.0 - v_thresh, 0.15), 0.0, 1.0).astype(np.float32)
    syllabic_raw = np.clip(0.55 * v_syllable_peaks + 0.45 * vocal_deriv_norm, 0.0, 1.0).astype(np.float32)
    vocal_syllable_env = _attack_release_envelope(syllabic_raw, fps, attack_ms=6.0, release_ms=110.0)

    return {
        "rms": rms_norm,
        "env": env,
        "bass": bass_env,
        "vocal": vocal_env,
        "vocal_fast": vocal_fast_env,
        "vocal_syllable": vocal_syllable_env,
        "high": high_env,
        "flux": flux_norm,
        "onset": onset_env,
    }


def _smooth_curve(arr: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase Gaussian temporal smoothing."""
    if sigma_frames <= 0.1 or arr.size < 3:
        return arr.astype(np.float32)
    return scipy.ndimage.gaussian_filter1d(arr.astype(np.float64), sigma=sigma_frames, mode="nearest").astype(np.float32)


def _apply_micro_roll(images: torch.Tensor, roll_deg: np.ndarray) -> torch.Tensor:
    """
    Apply smooth, edge-safe micro-roll (Dutch tilt) to [B, H, W, C] frames
    with zoom-compensation so no black corners appear.
    """
    if float(np.max(np.abs(roll_deg))) < 0.05:
        return images

    B, H, W, C = images.shape
    device = images.device
    dtype = images.dtype

    # Work in float32 [B, C, H, W]
    img_bchw = images.permute(0, 3, 1, 2).float()
    aspect = float(W) / max(float(H), 1.0)

    thetas = []
    for k in range(B):
        rad = math.radians(float(roll_deg[k]))
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        # Zoom compensation to keep rotated rectangle inside frame
        scale = 1.0 / (abs(cos_a) + abs(sin_a) * max(aspect, 1.0 / aspect) * 0.55)
        scale = min(scale, 1.0)
        # In normalized [-1, 1] grid coordinates, account for aspect ratio
        theta = torch.tensor(
            [
                [scale * cos_a, scale * (-sin_a) / aspect, 0.0],
                [scale * sin_a * aspect, scale * cos_a, 0.0],
            ],
            dtype=torch.float32,
            device=device,
        )
        thetas.append(theta)

    theta_batch = torch.stack(thetas, dim=0)  # [B, 2, 3]
    grid = F.affine_grid(theta_batch, size=img_bchw.size(), align_corners=False)
    # Use border padding to avoid any black edge artifacts
    rolled = F.grid_sample(img_bchw, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return rolled.permute(0, 2, 3, 1).to(dtype).clamp(0.0, 1.0)


# ==============================================================================
# ComfyUI Node: CrossViewAudioSyncWarp
# ==============================================================================

class CrossViewAudioSyncWarp:
    """
    Audio-reactive 3D cinematic depth-warp camera node for music videos & speech.

    Normalizes incoming audio (DC offset removal, RMS loudness balancing, peak
    normalization to 0.95), analyzes it frame-by-frame (RMS, dynamic envelope,
    spectral flux / onsets, vocal syllabic attacks, bass 20-160Hz, vocal-mid
    300-3400Hz, high 4-16kHz), and synthesizes smooth cinematic 3D camera
    trajectories using the CrossViewWarp 3D depth engine.
    Includes 'drone_hummingbird_flutter' for dramatic wide-range (3.0+)
    cadence-accelerated aerial swoops around speaking subjects.
    Emits camera_trajectory_json compatible with CrossViewHolophonicSpatializer.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "Input video frames [B, H, W, C]."
                }),
                "depth_maps": ("IMAGE", {
                    "tooltip": "Depth maps matching video frames (e.g. from DepthAnythingV2Preprocessor)."
                }),
                "fps": ("FLOAT", {
                    "default": 30.0, "min": 1.0, "max": 120.0, "step": 0.01,
                    "tooltip": "Video frame rate for exact audio-to-frame synchronization."
                }),
                "style_preset": (PRESET_NAMES, {
                    "default": "vocal_intimate_dolly",
                    "tooltip": "Cinematic camera choreography preset (use 'drone_hummingbird_flutter' for dramatic cadence-accelerated aerial swoops)."
                }),
                "sensitivity": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "Global audio-reactivity multiplier."
                }),
                "temporal_smoothing": ("FLOAT", {
                    "default": 0.75, "min": 0.0, "max": 0.98, "step": 0.02,
                    "tooltip": "Temporal smoothing (0 = snappy/raw, 0.95 = ultra-smooth steadicam)."
                }),
                "bass_weight": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "Weight of 20-160 Hz bass energy (kick/sub-bass punch)."
                }),
                "vocal_mid_weight": ("FLOAT", {
                    "default": 1.4, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "Weight of 300-3400 Hz vocal-mid phrasing (drives protagonist push-in/pull-out & cadence acceleration)."
                }),
                "high_weight": ("FLOAT", {
                    "default": 0.6, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "Weight of 4-16 kHz high-frequency shimmer/hi-hats."
                }),
                "dolly_amp": ("FLOAT", {
                    "default": 0.70, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Dolly/zoom amplitude toward and away from protagonist."
                }),
                "pan_truck_amp": ("FLOAT", {
                    "default": 22.0, "min": 0.0, "max": 90.0, "step": 1.0,
                    "tooltip": "Horizontal pan/truck sway amplitude (degrees)."
                }),
                "tilt_amp": ("FLOAT", {
                    "default": 12.0, "min": 0.0, "max": 60.0, "step": 1.0,
                    "tooltip": "Vertical tilt/pedestal amplitude (degrees)."
                }),
                "roll_amp": ("FLOAT", {
                    "default": 3.5, "min": 0.0, "max": 20.0, "step": 0.25,
                    "tooltip": "Micro-roll (Dutch tilt) amplitude on beats/accents (degrees)."
                }),
                "orbit_amp": ("FLOAT", {
                    "default": 35.0, "min": -360.0, "max": 360.0, "step": 1.0,
                    "tooltip": "Continuous 3D orbital sweep across the batch (degrees)."
                }),
                "onset_strength": ("FLOAT", {
                    "default": 0.60, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Strength of beat/onset & syllabic accents on dolly & micro-roll."
                }),
                "onset_threshold": ("FLOAT", {
                    "default": 1.35, "min": 0.5, "max": 4.0, "step": 0.05,
                    "tooltip": "Spectral flux threshold multiplier for beat/onset detection."
                }),
            },
            "optional": {
                "audio": ("AUDIO", {
                    "tooltip": "Optional audio (from original video or external guide track). Automatically normalized (DC-free, RMS-balanced, 0.95 peak)."
                }),
                "base_distance": ("FLOAT", {
                    "default": 1.15, "min": 0.3, "max": 3.5, "step": 0.05,
                    "tooltip": "Neutral camera distance before audio dolly modulation."
                }),
                "min_distance": ("FLOAT", {
                    "default": 0.40, "min": 0.12, "max": 1.5, "step": 0.05,
                    "tooltip": "Closest push-in distance to protagonist (supports 0.14 macro close-ups)."
                }),
                "max_distance": ("FLOAT", {
                    "default": 2.20, "min": 0.6, "max": 4.5, "step": 0.05,
                    "tooltip": "Furthest pull-out distance from protagonist (supports 3.0+ wide aerial pull-outs)."
                }),
                "hfov": ("FLOAT", {
                    "default": 75.0, "min": 20.0, "max": 140.0, "step": 1.0,
                    "tooltip": "Horizontal field of view (degrees)."
                }),
                "depth_ratio": ("FLOAT", {
                    "default": 10.0, "min": 0.5, "max": 30.0, "step": 0.5,
                    "tooltip": "3D depth parallax intensity passed to CrossViewWarp."
                }),
                "pivot_z": ("FLOAT", {
                    "default": 0.90, "min": 0.1, "max": 3.0, "step": 0.05,
                    "tooltip": "3D pivot depth centered on the protagonist."
                }),
                "smooth_depth": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable depth map smoothing in CrossViewWarp."
                }),
                "invert_depth": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Invert depth map polarity."
                }),
                "interp_motion": (["ease_in_out", "linear", "ease_in", "ease_out"], {
                    "default": "ease_in_out",
                    "tooltip": "Keyframe easing curve."
                }),
                "interpolation": (["smooth", "linear"], {
                    "default": "smooth",
                    "tooltip": "Catmull-Rom spline (smooth) or linear interpolation."
                }),
                "proximity_boost_db": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 12.0, "step": 0.5,
                    "tooltip": "Zuccarelli near-field bass proximity boost (dB) for holophonic_audio."
                }),
                "holophonic_coherence": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 0.5, "step": 0.01,
                    "tooltip": "Zuccarelli holophonic reference-wave coherence."
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("warp", "orbit_view", "holophonic_audio", "camera_trajectory_json")
    FUNCTION = "execute"
    CATEGORY = "CrossView/AudioSync"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def _synthesize_bullet_time_spiral(
        self,
        total_frames: int,
        valid_audio_frames: int,
        fps: float,
        audio,
        preset: dict,
        sensitivity: float,
        temporal_smoothing: float,
        bass_weight: float,
        vocal_mid_weight: float,
        high_weight: float,
        dolly_amp: float,
        tilt_amp: float,
        roll_amp: float,
        orbit_amp: float,
        onset_strength: float,
        onset_threshold: float,
        base_distance: float,
        min_distance: float,
        max_distance: float,
    ):
        """
        Synthesize a continuous global Matrix Bullet-Time circular & helical spiral
        trajectory around the subject, smoothly speed-ramped by input audio.
        Always synthesized over the full timeline so VHS Meta-Batch slices and
        overlap frames match bit-for-bit across batches.
        """
        N = max(2, int(total_frames))
        fps_f = max(1.0, float(fps))
        t = np.arange(N, dtype=np.float32) / fps_f
        ramp_in = np.minimum(1.0, np.arange(N, dtype=np.float32) / max(1.0, min(12.0, N * 0.15)))

        mono, sr = _extract_mono_audio(audio)
        sigma = (0.75 + temporal_smoothing * 5.5) * preset["smooth_mult"] * (fps_f / 30.0)
        vel_sigma = max(1.4, (1.0 + temporal_smoothing * 5.0) * (fps_f / 30.0))

        lo_dist = max(0.35, min(min_distance, max_distance))
        hi_dist = max(lo_dist, max(min_distance, max_distance))

        direction = 1.0 if orbit_amp >= 0.0 else -1.0
        ref_cycle_sec = 177.0 / 24.0
        base_deg_per_sec = (abs(float(orbit_amp)) / ref_cycle_sec) * max(float(sensitivity), 0.1)

        if mono is not None:
            v_frames = valid_audio_frames if (valid_audio_frames and valid_audio_frames > 0) else N
            feat = _analyze_audio_per_frame(
                mono=mono,
                sample_rate=sr,
                num_frames=N,
                fps=fps_f,
                attack_ms=preset["attack_ms"],
                release_ms=preset["release_ms"],
                onset_threshold=onset_threshold,
                valid_frames=min(N, int(v_frames)),
            )

            w_sum = max(bass_weight + vocal_mid_weight + high_weight, 1e-6)
            weighted_energy = (
                bass_weight * feat["bass"]
                + vocal_mid_weight * feat["vocal_fast"]
                + high_weight * feat["high"]
            ) / w_sum
            accent = np.clip(0.55 * feat["onset"] + 0.45 * feat["vocal_syllable"], 0.0, 1.0)

            energy_vel = _smooth_curve(weighted_energy, vel_sigma)
            accent_env = _attack_release_envelope(accent, fps_f, attack_ms=32.0, release_ms=340.0)
            accent_vel = _smooth_curve(accent_env, max(1.0, vel_sigma * 0.55))
            bass_s = _smooth_curve(feat["bass"], max(1.2, sigma * 0.85))
            high_s = _smooth_curve(feat["high"], max(1.2, sigma * 0.85))

            raw_drive = np.clip(0.65 * energy_vel + 0.35 * accent_vel * max(onset_strength, 0.0), 0.0, 1.4)
            speed_mod = 0.24 + (2.35 - 0.24) * (raw_drive ** 1.25)
            speed_mod = speed_mod / max(0.45, 0.55 + 0.45 * float(np.mean(speed_mod)))
            used_audio = True
        else:
            energy_vel = np.full(N, 0.45, dtype=np.float32)
            accent_vel = np.zeros(N, dtype=np.float32)
            bass_s = np.full(N, 0.45, dtype=np.float32)
            high_s = np.full(N, 0.45, dtype=np.float32)
            # Gentle cinematic speed breathing even without audio
            speed_mod = (0.75 + 0.45 * np.sin(2.0 * math.pi * 0.14 * t)).astype(np.float32)
            used_audio = False

        # 1. Monotonic Bullet-Time Circular Orbit (az starts at 0.0, never reverses)
        omega_deg_per_sec = np.clip(base_deg_per_sec * speed_mod, 0.0, 135.0)
        omega_per_frame = omega_deg_per_sec / fps_f
        az_curve = np.zeros(N, dtype=np.float32)
        if N > 1:
            az_curve[1:] = direction * np.cumsum(omega_per_frame[:-1])
        az_curve = _smooth_curve(az_curve, max(0.8, vel_sigma * 0.45))
        az_curve = (az_curve - az_curve[0]).astype(np.float32)

        # 2. Helical Vertical Spiral: floor (-30 deg) <-> eye-level (0 deg) <-> overhead (+54 deg)
        tilt_scale = float(np.clip(tilt_amp / 45.0, 0.0, 1.6))
        orbit_rad = np.radians(np.abs(az_curve))
        spiral_phase = orbit_rad * 0.72 + (2.0 * math.pi * 0.08 * t)
        el_mid = 12.0 * tilt_scale
        el_span = 42.0 * tilt_scale
        el_raw = el_mid + el_span * np.sin(spiral_phase - 0.29)
        el_audio = (high_s - bass_s) * 6.0 * tilt_scale * np.clip(sensitivity, 0.3, 1.5) * ramp_in
        el_curve = _smooth_curve(el_raw + el_audio, max(1.2, vel_sigma * 0.85))
        el_curve = (el_curve * ramp_in).astype(np.float32)
        el_curve = np.clip(el_curve, -36.0, 65.0)

        # 3. Cinematic Radial Distance Breathing (keeps subject cleanly framed)
        el_norm = np.clip(el_curve / 50.0, -0.7, 1.0)
        dolly_audio = (energy_vel - 0.45) * 0.55 + (accent_vel - 0.20) * 0.45 * onset_strength
        dist_raw = base_distance + dolly_amp * (0.28 * el_norm - 0.32 * dolly_audio * sensitivity) * ramp_in
        dist_curve = _smooth_curve(dist_raw, max(1.5, vel_sigma * 0.90))
        dist_curve = np.clip(dist_curve, lo_dist, hi_dist).astype(np.float32)

        # 4. Subtle Steadicam Horizon Banking
        if float(roll_amp) > 0.0 and N >= 2:
            az_vel = np.gradient(az_curve)
            vel_scale = max(float(np.percentile(np.abs(az_vel), 95.0)), 0.5)
            az_vel_norm = np.clip(az_vel / vel_scale, -1.0, 1.0)
            roll_raw = az_vel_norm * float(roll_amp) * 0.65 * ramp_in
            roll_curve = np.clip(_smooth_curve(roll_raw, max(1.2, vel_sigma * 0.70)), -12.0, 12.0).astype(np.float32)
        else:
            roll_curve = np.zeros(N, dtype=np.float32)

        return az_curve, el_curve, dist_curve, roll_curve, used_audio

    def _synthesize_trajectory(
        self,
        B: int,
        fps: float,
        audio,
        style_preset: str,
        sensitivity: float,
        temporal_smoothing: float,
        bass_weight: float,
        vocal_mid_weight: float,
        high_weight: float,
        dolly_amp: float,
        pan_truck_amp: float,
        tilt_amp: float,
        roll_amp: float,
        orbit_amp: float,
        onset_strength: float,
        onset_threshold: float,
        base_distance: float,
        min_distance: float,
        max_distance: float,
    ):
        preset = STYLE_PRESETS.get(style_preset, STYLE_PRESETS["vocal_intimate_dolly"])
        is_hummingbird = bool(preset.get("hummingbird_mode", False))
        t = np.arange(B, dtype=np.float32) / max(1.0, float(fps))
        t_rel = np.linspace(0.0, 1.0, B, dtype=np.float32)

        mono, sr = _extract_mono_audio(audio)
        sigma = (0.5 + temporal_smoothing * 5.5) * preset["smooth_mult"] * (fps / 30.0)

        # Effective distance bounds (allow wide 2.8-4.2 pull-out & 0.14-0.28 macro dive in hummingbird/bumblebee mode)
        lo_dist = min(min_distance, max_distance)
        hi_dist = max(min_distance, max_distance)
        if is_hummingbird:
            lo_dist = min(lo_dist, float(preset.get("macro_dive_min", 0.14)))
            hi_dist = max(hi_dist, float(preset.get("wide_pullout_max", 4.2)))

        if mono is not None:
            feat = _analyze_audio_per_frame(
                mono=mono,
                sample_rate=sr,
                num_frames=B,
                fps=fps,
                attack_ms=preset["attack_ms"],
                release_ms=preset["release_ms"],
                onset_threshold=onset_threshold,
            )

            w_sum = max(bass_weight + vocal_mid_weight + high_weight, 1e-6)
            weighted_energy = (
                bass_weight * feat["bass"]
                + vocal_mid_weight * feat["vocal"]
                + high_weight * feat["high"]
            ) / w_sum

            # Smooth feature curves for cinematic camera feel
            env_s = _smooth_curve(feat["env"], sigma)
            bass_s = _smooth_curve(feat["bass"], sigma * 0.75)
            vocal_s = _smooth_curve(feat["vocal"], sigma * (0.60 if is_hummingbird else 1.15))
            vocal_fast_s = _smooth_curve(feat["vocal_fast"], max(0.35, sigma * 0.35))
            syllable_s = _smooth_curve(feat["vocal_syllable"], max(0.35, sigma * 0.30))
            high_s = _smooth_curve(feat["high"], sigma * 0.85)
            energy_s = _smooth_curve(weighted_energy, sigma)
            onset_s = _smooth_curve(feat["onset"], max(0.6, sigma * 0.40))

            if is_hummingbird:
                # --------------------------------------------------------------
                # DRONE / HUMMINGBIRD / BUMBLEBEE CINEMA MODE:
                # When speaking, camera pulls far up & out viewing the room from
                # varied 3D angles (dist 2.8-4.2, el +35..+68, az +-65..+-180/360)
                # and then dives macro to eyes/nose (dist 0.14-0.28, el -15..+12),
                # hovering/fluttering & accelerating/decelerating dramatically
                # with syllabic cadence and vocal energy.
                # --------------------------------------------------------------
                vocal_factor = vocal_mid_weight / max(w_sum * 0.33, 0.5)
                speech_drive = np.clip(
                    0.55 * vocal_fast_s + 0.30 * vocal_s + 0.15 * env_s,
                    0.0,
                    1.0,
                )

                # Cadence-driven phase acceleration:
                # Syllabic bursts & vocal energy accelerate the swoop; pauses hover.
                cadence_rate = (
                    0.18
                    + 1.45 * speech_drive * vocal_factor
                    + 2.35 * syllable_s * (0.6 + 0.6 * onset_strength)
                ) * max(sensitivity, 0.05)
                dolly_phase = np.cumsum(cadence_rate) / max(fps, 1.0) * 2.0 * math.pi * 0.58

                # Coupled swoop state: 1.0 = high-room aerial, 0.0 = macro eyes/nose dive
                raw_swoop = 0.5 + 0.5 * np.sin(dolly_phase - 0.35 * math.pi)
                # Sharpen dwell near extremes (hover at aerial or macro, snap between them)
                swoop_u = np.clip(0.5 - 0.5 * np.cos(math.pi * raw_swoop), 0.0, 1.0)
                # Syllabic flutter modulation
                flutter_phase = np.cumsum(1.2 + 2.8 * syllable_s + 1.4 * speech_drive) / max(fps, 1.0) * 2.0 * math.pi
                flutter_mod = 0.5 + 0.5 * np.sin(flutter_phase)

                # 1. Distance curve: high room (2.8..4.2) <-> macro face (0.14..0.28)
                macro_lo = float(preset.get("macro_dive_min", 0.14))
                macro_hi = float(preset.get("macro_dive_max", 0.28))
                aerial_lo = float(preset.get("wide_pullout_min", 2.8))
                aerial_hi = float(preset.get("wide_pullout_max", 4.2))
                macro_lo = max(lo_dist, macro_lo)
                aerial_hi = min(hi_dist, aerial_hi)
                aerial_lo = min(aerial_lo, aerial_hi)

                dist_macro = macro_lo + (macro_hi - macro_lo) * (0.35 + 0.65 * flutter_mod * (1.0 - 0.5 * syllable_s))
                dist_aerial = aerial_lo + (aerial_hi - aerial_lo) * np.clip(0.25 + 0.75 * speech_drive, 0.0, 1.0)

                # Scale swoop depth by speech activity & sensitivity/dolly_amp
                drive_scale = np.clip((0.45 + 0.65 * speech_drive + 0.25 * syllable_s) * max(dolly_amp / 0.70, 0.5) * sensitivity, 0.35, 1.0)
                dist_target = dist_macro + (dist_aerial - dist_macro) * swoop_u
                dist_curve = base_distance + (dist_target - base_distance) * drive_scale
                # Syllabic attack micro-dart along radial axis
                dist_curve = dist_curve - syllable_s * onset_strength * 0.18 * np.cos(flutter_phase) * (0.25 + 0.75 * swoop_u)
                dist_curve = _smooth_curve(dist_curve, max(0.45, sigma * 0.45))
                dist_curve = np.clip(dist_curve, lo_dist, hi_dist)

                # 2. Multi-angle 3D Drone Orbit + Pan / Truck (Azimuth)
                # Wide room angles (+-65..+-180/360) when high; tight darting angles when macro
                orbit_vel = (0.35 + 1.55 * speech_drive + 1.35 * syllable_s) * preset["orbit_speed_bias"]
                orbit_vel_norm = orbit_vel / max(float(np.mean(orbit_vel)), 1e-6)
                orbit_cum = np.cumsum(orbit_vel_norm)
                if orbit_cum[-1] > 1e-6:
                    orbit_cum = (orbit_cum - orbit_cum[0]) / max(orbit_cum[-1] - orbit_cum[0], 1e-6)
                else:
                    orbit_cum = t_rel

                pan_rate = preset["pan_freq_hz"] * (0.50 + 1.30 * speech_drive + 1.15 * syllable_s)
                pan_phase = np.cumsum(pan_rate) / max(fps, 1.0) * 2.0 * math.pi
                # Wide multi-angle sweep in aerial (+-65..+-180/360), agile darting in macro (+-14..+-38)
                aerial_az_span = max(abs(orbit_amp), 180.0) * (0.65 + 0.35 * speech_drive)
                aerial_az = (orbit_cum - 0.5) * aerial_az_span * 1.4 * sensitivity + np.sin(pan_phase) * 95.0 * (0.7 + 0.5 * speech_drive)
                macro_az = np.sin(pan_phase * 1.35 + 0.4) * (16.0 + 20.0 * syllable_s) * sensitivity
                az_curve = macro_az + (aerial_az - macro_az) * (swoop_u ** 0.75)
                az_curve = _smooth_curve(az_curve, max(0.45, sigma * 0.50))

                # 3. Coupled Elevation / Tilt Arcs:
                # High aerial: +35..+68 looking down at the room; Macro dive: -15..+12 at eyes/nose
                tilt_rate = preset["tilt_freq_hz"] * (0.50 + 1.25 * speech_drive + 1.05 * syllable_s)
                tilt_phase = np.cumsum(tilt_rate) / max(fps, 1.0) * 2.0 * math.pi + 0.4 * math.pi
                el_aerial = 35.0 + 33.0 * (0.5 + 0.5 * np.sin(tilt_phase))
                el_macro = -15.0 + 27.0 * (0.5 + 0.5 * np.sin(tilt_phase * 1.4 + 0.8))
                el_flutter = (high_s - bass_s) * 4.5 + (syllable_s - 0.3) * 6.0 * np.sin(flutter_phase)
                el_curve = el_macro + (el_aerial - el_macro) * (swoop_u ** 0.85) + el_flutter * sensitivity
                el_curve = _smooth_curve(el_curve, max(0.45, sigma * 0.50))
                el_curve = np.clip(el_curve, -75.0, 75.0)

                # 4. Drone Banking Micro-Roll (leans into lateral swoops & syllabic bursts)
                az_vel = np.gradient(az_curve) if B >= 2 else np.zeros(B, dtype=np.float32)
                az_vel_norm = np.clip(az_vel / max(float(np.percentile(np.abs(az_vel), 95.0)), 1.0), -1.0, 1.0)
                roll_beat = (0.65 * syllable_s + 0.35 * onset_s) * onset_strength * preset["roll_beat_bias"]
                roll_curve = (0.65 * az_vel_norm * (0.4 + 0.8 * speech_drive) + 0.45 * roll_beat * np.sin(pan_phase)) * roll_amp * sensitivity
                roll_curve = _smooth_curve(roll_curve, max(0.45, sigma * 0.40))
                roll_curve = np.clip(roll_curve, -22.0, 22.0)

            else:
                # 1. Dolly / Push-in & Pull-out around protagonist
                # Strong vocal phrasing + energy pulls camera closer (smaller dist); quiet passages pull out
                vocal_drive = (vocal_s - 0.45) * preset["dolly_vocal_bias"] * (vocal_mid_weight / max(w_sum * 0.33, 0.5))
                bass_drive = (bass_s - 0.40) * preset["dolly_bass_bias"] * (bass_weight / max(w_sum * 0.33, 0.5))
                onset_push = onset_s * onset_strength * 0.45

                dolly_delta = sensitivity * dolly_amp * (0.55 * vocal_drive + 0.30 * bass_drive + 0.35 * (env_s - 0.45) + onset_push)
                dist_curve = base_distance - dolly_delta
                dist_curve = _smooth_curve(dist_curve, max(0.8, sigma * 0.7))
                dist_curve = np.clip(dist_curve, lo_dist, hi_dist)

                # 2. Orbit + Pan / Truck (Azimuth)
                # Energy-modulated orbital speed + smooth phrased horizontal sway
                orbit_vel = (0.35 + 1.15 * energy_s) * preset["orbit_speed_bias"]
                orbit_vel_norm = orbit_vel / max(float(np.mean(orbit_vel)), 1e-6)
                orbit_cum = np.cumsum(orbit_vel_norm)
                if orbit_cum[-1] > 1e-6:
                    orbit_cum = (orbit_cum - orbit_cum[0]) / max(orbit_cum[-1] - orbit_cum[0], 1e-6)
                else:
                    orbit_cum = t_rel

                pan_phase = 2.0 * math.pi * preset["pan_freq_hz"] * t + 0.8 * np.cumsum(vocal_s - 0.5) / max(fps, 1.0)
                pan_sway = np.sin(pan_phase) * (0.45 + 0.75 * energy_s) * pan_truck_amp * sensitivity
                az_curve = (orbit_cum - 0.5) * orbit_amp * sensitivity + pan_sway
                az_curve = _smooth_curve(az_curve, max(0.8, sigma * 0.8))

                # 3. Tilt / Pedestal (Elevation)
                tilt_phase = 2.0 * math.pi * preset["tilt_freq_hz"] * t + 0.6 * math.pi
                tilt_wave = np.sin(tilt_phase) * (0.4 + 0.7 * (0.6 * vocal_s + 0.4 * high_s))
                tilt_lift = (high_s - bass_s) * 0.45
                el_curve = (tilt_wave + tilt_lift) * tilt_amp * sensitivity
                el_curve = _smooth_curve(el_curve, max(0.8, sigma * 0.9))
                el_curve = np.clip(el_curve, -75.0, 75.0)

                # 4. Micro-Roll (Dutch tilt on beats & energy)
                roll_osc = np.sin(2.0 * math.pi * (preset["pan_freq_hz"] * 1.35) * t + 1.2)
                roll_beat = onset_s * onset_strength * preset["roll_beat_bias"] * np.sign(np.cos(2.0 * math.pi * 0.5 * t) + 1e-3)
                roll_curve = (0.45 * roll_osc * energy_s + 0.75 * roll_beat) * roll_amp * sensitivity
                roll_curve = _smooth_curve(roll_curve, max(0.6, sigma * 0.5))
                roll_curve = np.clip(roll_curve, -22.0, 22.0)

        else:
            # Gentle cinematic fallback when no audio is connected
            dist_curve = base_distance - 0.18 * dolly_amp * np.sin(2.0 * math.pi * 0.25 * t)
            dist_curve = np.clip(dist_curve, lo_dist, hi_dist)
            az_curve = (t_rel - 0.5) * orbit_amp * 0.5 + pan_truck_amp * 0.35 * np.sin(2.0 * math.pi * 0.20 * t)
            el_curve = tilt_amp * 0.30 * np.sin(2.0 * math.pi * 0.15 * t + 0.7)
            roll_curve = np.zeros(B, dtype=np.float32)

        # Sample smooth keyframes (1-based frame indices) compatible with CrossViewWarp & CrossViewHolophonicSpatializer
        # Use denser keyframe sampling for drone_hummingbird_flutter / bumblebee_fly_cinema so syllabic cadence is preserved
        max_kf = 96 if is_hummingbird else 24
        step = max(1, B // max_kf) if B > max_kf else 1
        kf_indices = list(range(0, B, step))
        if kf_indices[-1] != B - 1:
            kf_indices.append(B - 1)

        kf_list = []
        for idx in kf_indices:
            kf_list.append({
                "f": int(idx + 1),
                "az": round(float(az_curve[idx]), 2),
                "el": round(float(el_curve[idx]), 2),
                "dist": round(float(np.clip(dist_curve[idx], 0.12, 4.5)), 3),
            })

        return kf_list, roll_curve, mono is not None

    def execute(
        self,
        images,
        depth_maps,
        fps=30.0,
        style_preset="vocal_intimate_dolly",
        sensitivity=1.0,
        temporal_smoothing=0.75,
        bass_weight=1.0,
        vocal_mid_weight=1.4,
        high_weight=0.6,
        dolly_amp=0.70,
        pan_truck_amp=22.0,
        tilt_amp=12.0,
        roll_amp=3.5,
        orbit_amp=35.0,
        onset_strength=0.60,
        onset_threshold=1.35,
        audio=None,
        base_distance=1.15,
        min_distance=0.40,
        max_distance=2.20,
        hfov=75.0,
        depth_ratio=10.0,
        pivot_z=0.90,
        smooth_depth=False,
        invert_depth=False,
        interp_motion="ease_in_out",
        interpolation="smooth",
        proximity_boost_db=4.0,
        holophonic_coherence=0.15,
    ):
        gc.collect()
        try:
            import comfy.model_management
            comfy.model_management.soft_empty_cache()
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        frames = images
        depth = depth_maps

        if isinstance(frames, torch.Tensor):
            B = int(frames.shape[0])
            if isinstance(depth, torch.Tensor) and frames.shape[1:3] != depth.shape[1:3]:
                print(f"[CrossViewAudioSyncWarp] Resizing depth map from {depth.shape[1:3]} to {frames.shape[1:3]}")
                depth_p = depth.permute(0, 3, 1, 2)
                depth_resized = F.interpolate(
                    depth_p,
                    size=(frames.shape[1], frames.shape[2]),
                    mode="bilinear",
                    align_corners=False,
                )
                depth = depth_resized.permute(0, 2, 3, 1)
        else:
            B = len(frames)

        B = max(2, B)

        # 1. Normalize incoming audio at the very beginning:
        #    DC offset removal + RMS loudness balance + peak normalization to 0.95
        norm_audio = _normalize_audio_dict(audio, target_peak=0.95, target_rms=0.20)

        # 2. Detect VHS Meta-Batch & slice exact audio for this batch
        metabatch_info = _get_vhs_metabatch_info()
        if metabatch_info is None or metabatch_info["batch_idx"] == 0:
            _clear_sync_file()

        start_frame = 0
        if metabatch_info is not None:
            step_frames = max(1, metabatch_info["frames_per_batch"] - metabatch_info["overlap"])
            start_frame = metabatch_info["batch_idx"] * step_frames

        batch_audio = norm_audio
        if metabatch_info is not None and norm_audio is not None:
            batch_audio = _slice_audio_for_batch(norm_audio, start_frame=start_frame, num_frames=B, fps=float(fps))
        batch_audio = _fit_audio_to_frames(batch_audio, num_frames=B, fps=float(fps))

        preset_cfg = STYLE_PRESETS.get(style_preset, STYLE_PRESETS["vocal_intimate_dolly"])
        if bool(preset_cfg.get("bullet_time_mode", False)):
            uid = metabatch_info["uid"] if metabatch_info is not None else "__single__"
            if metabatch_info is None or metabatch_info["batch_idx"] == 0:
                _GLOBAL_TRAJ_CACHE.pop(uid, None)

            audio_frames = 0
            if norm_audio is not None and isinstance(norm_audio, Mapping) and norm_audio.get("waveform") is not None:
                wav_ref = norm_audio["waveform"]
                sr_ref = int(norm_audio.get("sample_rate", 44100))
                n_samp = int(wav_ref.shape[-1]) if torch.is_tensor(wav_ref) else int(np.asarray(wav_ref).shape[-1])
                audio_frames = max(1, int(round((float(n_samp) / float(max(1, sr_ref))) * max(1.0, float(fps)))))

            mb_total_frames = 0
            if metabatch_info is not None:
                if metabatch_info.get("total_frames"):
                    mb_total_frames = int(metabatch_info["total_frames"])
                elif metabatch_info.get("total_batches"):
                    step_f = max(1, metabatch_info["frames_per_batch"] - metabatch_info["overlap"])
                    mb_total_frames = (int(metabatch_info["total_batches"]) - 1) * step_f + metabatch_info["frames_per_batch"]

            if audio_frames > 0 and mb_total_frames > 0:
                valid_audio_frames = min(audio_frames, mb_total_frames)
                total_frames_global = max(mb_total_frames, start_frame + B)
            else:
                valid_audio_frames = audio_frames
                total_frames_global = max(B, start_frame + B, audio_frames)

            cached = _GLOBAL_TRAJ_CACHE.get(uid)
            if cached is None or cached["total_frames"] < (start_frame + B):
                az_full, el_full, dist_full, roll_full, used_audio = self._synthesize_bullet_time_spiral(
                    total_frames=total_frames_global,
                    valid_audio_frames=valid_audio_frames,
                    fps=float(fps),
                    audio=norm_audio,
                    preset=preset_cfg,
                    sensitivity=float(sensitivity),
                    temporal_smoothing=float(temporal_smoothing),
                    bass_weight=float(bass_weight),
                    vocal_mid_weight=float(vocal_mid_weight),
                    high_weight=float(high_weight),
                    dolly_amp=float(dolly_amp),
                    tilt_amp=float(tilt_amp),
                    roll_amp=float(roll_amp),
                    orbit_amp=float(orbit_amp),
                    onset_strength=float(onset_strength),
                    onset_threshold=float(onset_threshold),
                    base_distance=float(base_distance),
                    min_distance=float(min_distance),
                    max_distance=float(max_distance),
                )
                cached = {
                    "total_frames": total_frames_global,
                    "az": az_full,
                    "el": el_full,
                    "dist": dist_full,
                    "roll": roll_full,
                    "used_audio": used_audio,
                }
                _GLOBAL_TRAJ_CACHE[uid] = cached

            az_slice = cached["az"][start_frame : start_frame + B]
            el_slice = cached["el"][start_frame : start_frame + B]
            dist_slice = cached["dist"][start_frame : start_frame + B]
            roll_curve = cached["roll"][start_frame : start_frame + B]
            used_audio = cached["used_audio"]

            kf_list = [
                {
                    "f": int(idx + 1),
                    "az": round(float(az_slice[idx]), 2),
                    "el": round(float(el_slice[idx]), 2),
                    "dist": round(float(np.clip(dist_slice[idx], 0.12, 4.5)), 3),
                }
                for idx in range(B)
            ]
            if metabatch_info is None or metabatch_info.get("is_last"):
                _GLOBAL_TRAJ_CACHE.pop(uid, None)
        else:
            kf_list, roll_curve, used_audio = self._synthesize_trajectory(
                B=B,
                fps=float(fps),
                audio=batch_audio,
                style_preset=style_preset,
                sensitivity=float(sensitivity),
                temporal_smoothing=float(temporal_smoothing),
                bass_weight=float(bass_weight),
                vocal_mid_weight=float(vocal_mid_weight),
                high_weight=float(high_weight),
                dolly_amp=float(dolly_amp),
                pan_truck_amp=float(pan_truck_amp),
                tilt_amp=float(tilt_amp),
                roll_amp=float(roll_amp),
                orbit_amp=float(orbit_amp),
                onset_strength=float(onset_strength),
                onset_threshold=float(onset_threshold),
                base_distance=float(base_distance),
                min_distance=float(min_distance),
                max_distance=float(max_distance),
            )

        camera_trajectory_json = json.dumps(kf_list)
        _write_sync_entry(style_preset, kf_list)

        mb_tag = f"MetaBatch#{metabatch_info['batch_idx']}" if metabatch_info is not None else "SingleBatch"
        print(
            f"[CrossViewAudioSyncWarp] {mb_tag} | Preset={style_preset} | audio_active={used_audio} | "
            f"frames={B} @ {fps:.2f}fps | keyframes={len(kf_list)}"
        )

        # Reuse CrossViewWarp 3D depth-warp engine
        warp_engine = CrossViewWarp()
        warp_t, orbit_t = warp_engine.build(
            frames=frames,
            depth=depth,
            azimuth=0.0,
            elevation=0.0,
            distance=float(base_distance),
            hfov=float(hfov),
            head_bias=0.0,
            depth_ratio=float(depth_ratio),
            smooth_depth=bool(smooth_depth),
            invert_depth=bool(invert_depth),
            roll_lock=True,
            pivot_override=True,
            pivot_x=0.0,
            pivot_y=0.0,
            pivot_z=float(pivot_z),
            use_keyframes=True,
            frame_count=B,
            keyframes=camera_trajectory_json,
            interp_motion=interp_motion,
            interpolation=interpolation,
        )

        # Apply smooth micro-roll if enabled
        if isinstance(warp_t, torch.Tensor) and float(roll_amp) > 0.0 and used_audio:
            warp_t = _apply_micro_roll(warp_t, roll_curve)

        # Optional 3D Holophonic audio spatialization (using batch-sliced normalized audio)
        holophonic_audio = None
        if batch_audio is not None and spatialize_holophonic_audio is not None and _parse_keyframes is not None:
            try:
                parsed = _parse_keyframes(camera_trajectory_json, B)
                path_dict = _prepare_path(parsed)
                wav_in = batch_audio["waveform"]
                sr_in = batch_audio["sample_rate"]
                try:
                    import holophonic_dsp as _hd
                    _hd = importlib.reload(_hd)
                    _spat_fn = _hd.spatialize_holophonic_audio
                except Exception:
                    _spat_fn = spatialize_holophonic_audio

                holo_wav = _spat_fn(
                    wav_in,
                    sr_in,
                    fps=float(fps),
                    total_frames=B,
                    path_dict=path_dict,
                    interp_motion=interp_motion,
                    smooth=(interpolation == "smooth"),
                    proximity_boost_db=float(proximity_boost_db),
                    holophonic_coherence=float(holophonic_coherence),
                    sample_path_fn=_sample_path,
                )
                # holophonic_dsp already applies the final LUFS and true-peak
                # normalization. Do not RMS-normalize here again: that would
                # undo the DSP result and bring back the loud/clipping sound.
                holo_wav = torch.nan_to_num(
                    holo_wav,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                if holo_wav.numel():
                    sample_peak = float(torch.abs(holo_wav).max().item())
                    if sample_peak > 0.999:
                        holo_wav = holo_wav * (0.999 / sample_peak)
                holophonic_audio = {
                    "waveform": holo_wav,
                    "sample_rate": sr_in,
                }
            except Exception as e:
                print(f"[CrossViewAudioSyncWarp] Warning: holophonic spatialization failed ({e}), passing normalized audio.")
                holophonic_audio = batch_audio
        elif batch_audio is not None:
            holophonic_audio = batch_audio

        return (warp_t, orbit_t, holophonic_audio, camera_trajectory_json)


NODE_CLASS_MAPPINGS = {
    "CrossViewAudioSyncWarp": CrossViewAudioSyncWarp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CrossViewAudioSyncWarp": "CrossView Audio-Sync 3D Warp 🎵🎥",
}
