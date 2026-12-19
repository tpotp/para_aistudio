import math
import numpy as np
import torch
import scipy.signal
from scipy.spatial import KDTree

# ---------------------------------------------------------------------------
# Shared NaN/Inf sanitizer — used at every stage boundary
# ---------------------------------------------------------------------------
def _safe(arr: np.ndarray, name: str = "") -> np.ndarray:
    """Replace NaN/Inf with 0 and return the array."""
    bad = ~np.isfinite(arr)
    if bad.any():
        n = int(bad.sum())
        if name:
            print(f"[holophonic_dsp] WARNING: {n} NaN/Inf in '{name}' -> zeroed")
        arr = np.where(bad, 0.0, arr).astype(arr.dtype)
    return arr


# ---------------------------------------------------------------------------
# Minimum-phase conversion via real cepstrum (eliminates raw-HRIR comb filter)
# ---------------------------------------------------------------------------
def _to_minimum_phase(irs: np.ndarray, ir_len: int) -> np.ndarray:
    """
    Convert a batch of HRIRs [N, ir_len, 2] to minimum-phase equivalents
    using the real cepstrum (Oppenheim & Schafer).
    Preserves exact magnitude spectrum |H(w)| while aligning all phase/group-delay
    to t=0 so k=4 spherical interpolation has zero comb filtering.
    """
    n_fft = 1 << int(np.ceil(np.log2(max(2048, ir_len * 4))))
    H = np.fft.rfft(irs.astype(np.float64), n=n_fft, axis=1)
    log_mag = np.log(np.maximum(np.abs(H), 1e-8))
    cep = np.fft.irfft(log_mag, n=n_fft, axis=1)

    w = np.zeros(n_fft, dtype=np.float64)
    w[0] = 1.0
    w[1 : n_fft // 2] = 2.0
    w[n_fft // 2] = 1.0

    H_min = np.exp(np.fft.rfft(cep * w[None, :, None], n=n_fft, axis=1))
    irs_min = np.fft.irfft(H_min, n=n_fft, axis=1)[:, :ir_len, :].astype(np.float32)
    return _safe(irs_min, "KEMAR_min_phase")


# ---------------------------------------------------------------------------
# Causal fractional-delay filter (17-tap Blackman-windowed sinc)
# ---------------------------------------------------------------------------
def _fractional_delay_ir(ir: np.ndarray, delay_samples: float, out_len: int) -> np.ndarray:
    """Apply causal fractional delay (>= 0) to a 1D impulse response."""
    R = 8
    d_clamped = max(0.0, float(delay_samples))
    d_int = int(math.floor(d_clamped))
    d_frac = d_clamped - d_int

    k_idx = np.arange(-R, R + 1, dtype=np.float64)
    kernel = np.sinc(k_idx - d_frac) * np.blackman(2 * R + 1)
    k_sum = float(np.sum(kernel))
    if k_sum > 1e-12:
        kernel /= k_sum

    conv = np.convolve(ir.astype(np.float64), kernel, mode="full")
    out = np.zeros(out_len, dtype=np.float32)

    src_start = R - d_int
    dst_start = 0
    if src_start < 0:
        dst_start = -src_start
        src_start = 0

    copy_len = min(out_len - dst_start, len(conv) - src_start)
    if copy_len > 0:
        out[dst_start : dst_start + copy_len] = conv[src_start : src_start + copy_len].astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Continuous causal 2-pole (cascaded 1-pole) IIR low-pass for air + mouth directivity
# ---------------------------------------------------------------------------
def _apply_timevarying_air_directivity(
    mono: np.ndarray,
    sample_rate: int,
    fps: float,
    cycle_frames: float,
    path_dict: dict,
    interp_motion: str,
    smooth: bool,
    sample_path_fn,
) -> np.ndarray:
    """
    Causal, continuous 2nd-order (cascaded 1-pole) IIR low-pass filter with
    block-wise cutoff modulation (zero circular FFT aliasing, zero clicks):
      - Air absorption by distance (bright <= 0.55, warm/distant at 3..4)
      - Mouth/head-back directivity roll-off when |az| > 75 deg (behind head)
    """
    num_samples = len(mono)
    block_size = 256
    num_blocks = (num_samples + block_size - 1) // block_size
    nyq = sample_rate / 2.0
    max_fc = min(19000.0, nyq * 0.94)

    out = np.empty(num_samples, dtype=np.float32)
    y1_prev = 0.0
    y2_prev = 0.0

    for b in range(num_blocks):
        s_start = b * block_size
        s_end = min(s_start + block_size, num_samples)
        t_center = (s_start + (s_end - s_start) * 0.5) / float(sample_rate)
        frame_coord = min(1.0 + t_center * fps, cycle_frames + 1.0)

        az, _, dist = sample_path_fn(path_dict, float(frame_coord), interp_motion, smooth)
        az = float(az) if math.isfinite(az) else 0.0
        dist = float(np.clip(dist, 0.12, 4.5)) if math.isfinite(dist) else 1.0

        # Air absorption cutoff by distance
        if dist > 0.55:
            air_t = float(np.clip((dist - 0.55) / 3.95, 0.0, 1.0))
            fc_air = max_fc * ((3000.0 / max(max_fc, 3200.0)) ** air_t)
        else:
            fc_air = max_fc

        # Mouth / back-of-head directivity when |az_wrapped| > 75 deg
        az_wrapped = ((az + 180.0) % 360.0) - 180.0
        abs_az = abs(az_wrapped)
        if abs_az > 75.0:
            back_t = float(np.clip((abs_az - 75.0) / 105.0, 0.0, 1.0))
            fc_back = max_fc * ((3800.0 / max(max_fc, 4000.0)) ** (back_t ** 1.15))
        else:
            fc_back = max_fc

        fc = float(np.clip(min(fc_air, fc_back), 1800.0, max_fc))
        alpha = math.exp(-2.0 * math.pi * fc / float(sample_rate))
        b_coef = np.array([1.0 - alpha], dtype=np.float64)
        a_coef = np.array([1.0, -alpha], dtype=np.float64)

        x_blk = mono[s_start:s_end].astype(np.float64)
        y1_blk, zf1 = scipy.signal.lfilter(b_coef, a_coef, x_blk, zi=np.array([alpha * y1_prev]))
        y2_blk, zf2 = scipy.signal.lfilter(b_coef, a_coef, y1_blk, zi=np.array([alpha * y2_prev]))
        y1_prev = float(y1_blk[-1])
        y2_prev = float(y2_blk[-1])

        out[s_start:s_end] = y2_blk.astype(np.float32)

    return _safe(out, "mono_air_directivity")


# ---------------------------------------------------------------------------
# Global in-memory cache for pre-processed minimum-phase KEMAR HRTF dataset
# ---------------------------------------------------------------------------
_KEMAR_CACHE = {}


def _get_kemar_dataset(sample_rate: int):
    """
    Loads and caches the MIT KEMAR Dummy Head HRTF dataset (710 positions).
    In slab.HRTF.kemar():
      - az=0 = front, az=90 = LEFT ear, az=180 = back, az=270 = RIGHT ear.
      - el in [-40, +90].
    All HRIRs are resampled to target sample_rate and converted to minimum-phase
    so k=4 spherical interpolation produces zero comb filtering.
    """
    global _KEMAR_CACHE
    if sample_rate in _KEMAR_CACHE:
        return _KEMAR_CACHE[sample_rate]

    try:
        import slab
        hrtf = slab.HRTF.kemar()
        src_sph = hrtf.sources[1]  # [710, 3]: azimuth, elevation, distance

        az_deg = src_sph[:, 0]
        el_deg = src_sph[:, 1]
        az_rad = np.radians(az_deg)
        el_rad = np.radians(el_deg)

        # KEMAR coordinate frame: 0=front, 90=left, 180=back, 270=right
        x = np.cos(el_rad) * np.cos(az_rad)
        y = np.cos(el_rad) * np.sin(az_rad)
        z = np.sin(el_rad)
        coords = np.stack([x, y, z], axis=-1).astype(np.float32)
        tree = KDTree(coords)

        ir_orig = np.stack([f.data for f in hrtf.data], axis=0).astype(np.float32)
        ir_orig = _safe(ir_orig, "KEMAR_ir_orig")

        if sample_rate != 44100:
            ir_len = int(round(512 * sample_rate / 44100.0))
            all_irs = scipy.signal.resample(ir_orig, ir_len, axis=1).astype(np.float32)
        else:
            ir_len = 512
            all_irs = ir_orig

        all_irs = _safe(all_irs, "KEMAR_all_irs")
        all_irs_min = _to_minimum_phase(all_irs, ir_len)

        data = {
            "tree": tree,
            "all_irs": all_irs_min,
            "ir_len": ir_len,
            "sample_rate": sample_rate,
        }
        _KEMAR_CACHE[sample_rate] = data
        return data

    except Exception as e:
        print(f"[Holophonics/KEMAR] Warning: could not load slab KEMAR HRTF ({e}). Using analytical model.")
        return None


# ---------------------------------------------------------------------------
# Zuccarelli Holophonic Reference Wave
# ---------------------------------------------------------------------------
def _holophonic_reference_wave(
    sig_L: np.ndarray, sig_R: np.ndarray, sample_rate: int, coherence: float
) -> tuple:
    """
    Zuccarelli Holophonic Reference Wave -- acoustic hologram carrier.
    Cascade of 8 first-order all-pass filters, pole frequencies 150 Hz .. 14 kHz.
    """
    if coherence < 1e-4:
        return sig_L, sig_R

    nyq = sample_rate / 2.0
    poles = np.geomspace(150.0, min(14000.0, nyq * 0.95), 8)

    def _allpass_cascade(x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float64)
        for fc in poles:
            tan_w = np.tan(np.pi * np.clip(fc, 1.0, nyq - 1.0) / sample_rate)
            a_coef = float((tan_w - 1.0) / max(tan_w + 1.0, 1e-12))
            b_coef = np.array([a_coef, 1.0], dtype=np.float64)
            a_filt = np.array([1.0, a_coef], dtype=np.float64)
            out = scipy.signal.lfilter(b_coef, a_filt, out)
        return out.astype(np.float32)

    ref_L = _safe(_allpass_cascade(sig_L), "ref_L")
    ref_R = _safe(_allpass_cascade(sig_R), "ref_R")

    dry_peak = max(float(np.max(np.abs(sig_L))), float(np.max(np.abs(sig_R))), 1e-9)
    ref_peak = max(float(np.max(np.abs(ref_L))), float(np.max(np.abs(ref_R))), 1e-9)
    ref_scale = coherence * 0.5 * dry_peak / ref_peak

    out_L = _safe(sig_L + ref_R * ref_scale, "holophonic_L")
    out_R = _safe(sig_R + ref_L * ref_scale, "holophonic_R")

    return out_L.astype(np.float32), out_R.astype(np.float32)


# ---------------------------------------------------------------------------
# ITU-R BS.1770-4 LUFS normalizer + true-peak soft-knee limiter
# ---------------------------------------------------------------------------
def _lufs_normalize_and_limit(
    out_L: np.ndarray,
    out_R: np.ndarray,
    sample_rate: int,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
) -> tuple:
    """
    1. Measure integrated loudness via ITU-R BS.1770-4 K-weighting + gating.
    2. Apply linear gain to reach target_lufs.
    3. Apply soft-knee true-peak limiter at true_peak_dbtp.

    BS.1770 K-weighting coefficients for 48 kHz (from ITU-R BS.1770-4 Table 1):
      Stage 1 — high-shelf pre-filter
      Stage 2 — 2nd-order high-pass (38.13 Hz)
    For sample rates != 48000, coefficients are recomputed via bilinear transform.
    """
    # --- K-weighting filter coefficients (computed for target sample rate) ---
    fs = float(sample_rate)

    # Stage 1: High-shelf pre-filter
    # Prototype: Vh/Vb/V0 design (Vb^2 K^2 + Vb K sqrt(2) + 1) …
    db1 = 3.99984385397
    f1 = 1681.97447768
    Q1 = 0.7071
    K1 = math.tan(math.pi * f1 / fs)
    Vh = 10.0 ** (db1 / 20.0)
    Vb = Vh ** 0.4845
    a0 = 1.0 + math.sqrt(2.0) * K1 + K1 * K1
    b1_hs = np.array([
        (Vh + math.sqrt(2.0 * Vh) * K1 + K1 * K1) / a0,
        (2.0 * (K1 * K1 - Vh)) / a0,
        (Vh - math.sqrt(2.0 * Vh) * K1 + K1 * K1) / a0,
    ])
    a1_hs = np.array([1.0, (2.0 * (K1 * K1 - 1.0)) / a0, (1.0 - math.sqrt(2.0) * K1 + K1 * K1) / a0])

    # Stage 2: 2nd-order Butterworth high-pass at 38.135 Hz
    f2 = 38.13547088
    K2 = math.tan(math.pi * f2 / fs)
    a0_hp = 1.0 + math.sqrt(2.0) * K2 + K2 * K2
    b1_hp = np.array([1.0 / a0_hp, -2.0 / a0_hp, 1.0 / a0_hp])
    a1_hp = np.array([1.0, (2.0 * (K2 * K2 - 1.0)) / a0_hp, (1.0 - math.sqrt(2.0) * K2 + K2 * K2) / a0_hp])

    def _kweight(x):
        s1 = scipy.signal.lfilter(b1_hs, a1_hs, x.astype(np.float64))
        s2 = scipy.signal.lfilter(b1_hp, a1_hp, s1)
        return s2.astype(np.float32)

    # --- Integrated loudness with gating (BS.1770-4 §2.8) ---
    block_len = int(0.4 * fs)  # 400 ms blocks
    hop_len = int(0.1 * fs)   # 100 ms hop (75% overlap)

    kL = _kweight(out_L)
    kR = _kweight(out_R)

    n = min(len(kL), len(kR))
    blocks = []
    i = 0
    while i + block_len <= n:
        ms_L = float(np.mean(kL[i:i + block_len] ** 2))
        ms_R = float(np.mean(kR[i:i + block_len] ** 2))
        z = ms_L + ms_R  # stereo: equal weights L=R=1.0
        if z > 0:
            blocks.append(z)
        i += hop_len

    if not blocks:
        # No signal — return as-is with just hard clip
        return np.clip(out_L, -1.0, 1.0).astype(np.float32), np.clip(out_R, -1.0, 1.0).astype(np.float32)

    blocks = np.array(blocks, dtype=np.float64)

    # Absolute gate: -70 LUFS (z < 10^((-70+0.691)/10))
    abs_thresh = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated = blocks[blocks >= abs_thresh]
    if len(gated) == 0:
        gated = blocks

    # Relative gate: ungated mean - 10 LU
    lkg_ungated = -0.691 + 10.0 * math.log10(float(np.mean(gated)) + 1e-30)
    rel_thresh = 10.0 ** ((lkg_ungated - 10.0 + 0.691) / 10.0)
    gated2 = gated[gated >= rel_thresh]
    if len(gated2) == 0:
        gated2 = gated

    loudness_lufs = -0.691 + 10.0 * math.log10(float(np.mean(gated2)) + 1e-30)

    # --- Compute gain needed to reach target ---
    gain_db = target_lufs - loudness_lufs
    gain_lin = float(10.0 ** (gain_db / 20.0))
    # Safety: never boost > +18 dB (prevents blowup on near-silence passages)
    gain_lin = min(gain_lin, 10.0 ** (18.0 / 20.0))
    print(f"[holophonic_dsp] Measured {loudness_lufs:.2f} LUFS -> gain {gain_db:+.1f} dB to reach {target_lufs} LUFS")

    out_L = (out_L * gain_lin).astype(np.float64)
    out_R = (out_R * gain_lin).astype(np.float64)

    # --- Soft-knee true-peak limiter at true_peak_dbtp ---
    ceiling = float(10.0 ** (true_peak_dbtp / 20.0))   # e.g. 0.891 for -1 dBTP
    knee_start = ceiling * 0.80   # soft knee begins at 80% of ceiling

    for arr in (out_L, out_R):
        over = np.abs(arr) > knee_start
        if over.any():
            sgn = np.sign(arr[over])
            # Smooth tanh knee from knee_start to ceiling
            x_norm = (np.abs(arr[over]) - knee_start) / max(ceiling - knee_start, 1e-9)
            arr[over] = sgn * (knee_start + (ceiling - knee_start) * np.tanh(x_norm))

    out_L = np.clip(out_L, -ceiling, ceiling).astype(np.float32)
    out_R = np.clip(out_R, -ceiling, ceiling).astype(np.float32)

    # Sample peaks alone miss inter-sample overshoot after the HRTF convolution.
    # Check a 4x reconstruction and apply one final common gain so stereo image
    # and proximity dynamics stay intact while true peak remains below ceiling.
    def _true_peak(arr):
        reconstructed = scipy.signal.resample_poly(arr.astype(np.float64), 4, 1)
        return float(np.max(np.abs(reconstructed))) if reconstructed.size else 0.0

    measured_true_peak = max(_true_peak(out_L), _true_peak(out_R))
    if measured_true_peak > ceiling:
        out_L *= float((ceiling * 0.999) / measured_true_peak)
        out_R *= float((ceiling * 0.999) / measured_true_peak)

    out_L = np.clip(out_L, -ceiling, ceiling).astype(np.float32)
    out_R = np.clip(out_R, -ceiling, ceiling).astype(np.float32)
    return _safe(out_L, "lufs_L"), _safe(out_R, "lufs_R")


# ---------------------------------------------------------------------------
def _distance_gain(dist_clamped: float) -> float:
    """
    Physical near-1/r distance curve (~20 dB contrast between dist=0.20 and dist=4.0):
      - dist < 1.0 (near-field): intimate boost up to +10.1 dB (3.2x)
      - dist = 1.0: 0 dB (1.0x)
      - dist = 4.0: -10.2 dB (0.308x)
    """
    if dist_clamped < 1.0:
        return min(3.2, 1.0 / (dist_clamped ** 0.85))
    return 1.0 / (dist_clamped ** 0.85)


def _room_send_gain(dist_clamped: float) -> float:
    """
    Reverb send weight relative to direct signal:
      - dist <= 0.35 (mouth/eyes): 0.0 (100% dry, intimate)
      - dist = 1.0: ~0.31
      - dist = 3.0..4.0: 1.0 (reverberant D/R ratio rises proportionally)
    """
    return float(np.clip((dist_clamped - 0.35) / 2.65, 0.0, 1.0) ** 0.8)


# ---------------------------------------------------------------------------
# Main spatializer
# ---------------------------------------------------------------------------
def spatialize_holophonic_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    fps: float,
    total_frames: int,
    path_dict: dict,
    interp_motion: str = "ease_in_out",
    smooth: bool = True,
    head_radius_m: float = 0.0875,
    pinna_intensity: float = 1.0,
    proximity_boost_db: float = 4.0,
    holophonic_coherence: float = 0.12,
    sample_path_fn=None,
) -> torch.Tensor:
    """
    Physically consistent 3D Binaural / KEMAR Spatializer for CrossViewWarp.

    CrossViewWarp coordinate convention:
      - az = +90 -> source on listener's RIGHT; az = -90/270 -> listener's LEFT
        (mapped to KEMAR via az_kemar = (-az) % 360, since KEMAR az=90 is LEFT)
      - el = +60 -> camera high looking down -> source is BELOW listener (el_source = -el)
    """
    if sample_path_fn is None:
        raise ValueError("sample_path_fn must be provided.")

    # 1. Standardize input to 1D float32 numpy, NaN-safe
    if isinstance(waveform, torch.Tensor):
        if waveform.dim() == 3:
            waveform = waveform.squeeze(0)
        if waveform.dim() == 2 and waveform.shape[0] > 1:
            mono = waveform.mean(dim=0).cpu().numpy().astype(np.float32)
        elif waveform.dim() == 2:
            mono = waveform[0].cpu().numpy().astype(np.float32)
        else:
            mono = waveform.cpu().numpy().astype(np.float32)
    else:
        mono = np.asarray(waveform, dtype=np.float32).ravel()

    mono = _safe(mono, "input_mono")

    num_samples = len(mono)
    if num_samples == 0:
        return torch.zeros((1, 2, 0), dtype=torch.float32)

    total_frames = max(2, int(total_frames))
    fps = max(1.0, float(fps))
    max_frame = float(total_frames)  # 1-based last frame (clamp, no wrap)
    cycle_frames = float(total_frames - 1)  # kept for _apply_timevarying_air_directivity signature

    # 2a. Input peak normalization — prevent downstream overflow
    in_peak = float(np.max(np.abs(mono)))
    if in_peak > 1.0:
        mono = mono / in_peak

    # 2b. Causal continuous IIR air-absorption + mouth/back directivity (no Doppler flutter)
    mono_filtered = _apply_timevarying_air_directivity(
        mono, sample_rate, fps, cycle_frames, path_dict, interp_motion, smooth, sample_path_fn
    )

    kemar = _get_kemar_dataset(sample_rate)

    if kemar is not None:
        tree = kemar["tree"]
        all_irs = kemar["all_irs"]
        ir_len = kemar["ir_len"]

        # Extra padding for continuous fractional ITD delay
        base_delay = 8.0
        max_itd_samples = int(math.ceil((head_radius_m / 343.0) * (1.0 + math.pi * 0.5) * sample_rate)) + 16
        ir_out_len = ir_len + max_itd_samples

        # 2c. Overlap-Add Block Convolution with Hann Window
        L = 1024
        hop = L // 2
        window = np.hanning(L).astype(np.float32)

        num_frames = (num_samples + hop - 1) // hop
        out_L = np.zeros(num_samples + ir_out_len + L, dtype=np.float64)
        out_R = np.zeros(num_samples + ir_out_len + L, dtype=np.float64)
        wet_in_L = np.zeros(num_samples + ir_out_len + L, dtype=np.float64)
        wet_in_R = np.zeros(num_samples + ir_out_len + L, dtype=np.float64)

        # Near-field warmth bass pre-filter (240 Hz) + intimacy presence (2.5-5.5 kHz)
        nyq = sample_rate / 2.0
        cutoff = float(np.clip(240.0 / nyq, 1e-4, 0.85))
        sos_bass = scipy.signal.butter(2, cutoff, btype="low", output="sos")
        mono_bass = _safe(scipy.signal.sosfilt(sos_bass, mono_filtered).astype(np.float32), "mono_bass")

        pres_lo = float(np.clip(2500.0 / nyq, 1e-4, 0.80))
        pres_hi = float(np.clip(5500.0 / nyq, pres_lo + 0.02, 0.90))
        sos_pres = scipy.signal.butter(2, [pres_lo, pres_hi], btype="bandpass", output="sos")
        mono_pres = _safe(scipy.signal.sosfilt(sos_pres, mono_filtered).astype(np.float32), "mono_pres")

        c_sound = 343.0

        for i in range(num_frames):
            s_start = i * hop
            s_end = min(s_start + L, num_samples)
            cur_len = s_end - s_start
            if cur_len <= 0:
                break

            seg = np.zeros(L, dtype=np.float32)
            seg[:cur_len] = mono_filtered[s_start:s_end] * window[:cur_len]
            seg = _safe(seg, "seg")

            t_center = (s_start + cur_len * 0.5) / float(sample_rate)
            frame_coord = min(1.0 + t_center * fps, cycle_frames + 1.0)

            az, el, dist = sample_path_fn(path_dict, float(frame_coord), interp_motion, smooth)

            az = float(az) if math.isfinite(az) else 0.0
            el = float(el) if math.isfinite(el) else 0.0
            dist = float(dist) if math.isfinite(dist) else 1.0

            # Fix (1) & (2): CrossViewWarp -> KEMAR coordinate mapping
            #   az_kemar = (-az) % 360  (CrossViewWarp +90=Right -> KEMAR 270=Right)
            #   el_source = -el         (CrossViewWarp el=+60 camera above -> source below)
            az_kemar = (-az) % 360.0
            el_source = float(np.clip(-el, -40.0, 90.0))
            dist_clamped = float(np.clip(dist, 0.12, 4.5))

            az_k_rad = np.radians(az_kemar)
            el_s_rad = np.radians(el_source)
            qx = np.cos(el_s_rad) * np.cos(az_k_rad)
            qy = np.cos(el_s_rad) * np.sin(az_k_rad)
            qz = np.sin(el_s_rad)

            if not (math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
                qx, qy, qz = 1.0, 0.0, 0.0

            # Spherical k=4 IDW interpolation on minimum-phase KEMAR HRIRs (no comb filtering)
            dists_kd, idxs = tree.query([qx, qy, qz], k=4)
            weights = 1.0 / np.maximum(dists_kd, 1e-6)
            w_sum = np.sum(weights)
            if not math.isfinite(w_sum) or w_sum < 1e-12:
                weights = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                weights /= w_sum

            hrir_min = (
                weights[0] * all_irs[idxs[0]]
                + weights[1] * all_irs[idxs[1]]
                + weights[2] * all_irs[idxs[2]]
                + weights[3] * all_irs[idxs[3]]
            )
            hrir_min = _safe(hrir_min, "hrir_min")

            # Continuous Woodworth-Schlosberg ITD in CrossViewWarp frame (+az = Right)
            az_src_rad = np.radians(az)
            lat_arg = float(np.clip(np.cos(el_s_rad) * np.sin(az_src_rad), -1.0, 1.0))
            theta_lat = math.asin(lat_arg)
            abs_lat = abs(theta_lat)
            itd_sec = (head_radius_m / c_sound) * (math.sin(abs_lat) + abs_lat)
            itd_samples = itd_sec * float(sample_rate)

            # If theta_lat > 0 (source on RIGHT), LEFT ear is delayed; else RIGHT ear is delayed
            delay_L = base_delay + (itd_samples if theta_lat > 0.0 else 0.0)
            delay_R = base_delay + (itd_samples if theta_lat < 0.0 else 0.0)

            hrir_L = _fractional_delay_ir(hrir_min[:, 0], delay_L, ir_out_len)
            hrir_R = _fractional_delay_ir(hrir_min[:, 1], delay_R, ir_out_len)

            dist_gain = _distance_gain(dist_clamped)
            room_send = _room_send_gain(dist_clamped)

            # FFT convolution — both outputs sanitized
            y_L_unit = _safe(scipy.signal.fftconvolve(seg, hrir_L), "y_L")
            y_R_unit = _safe(scipy.signal.fftconvolve(seg, hrir_R), "y_R")

            # Near-field acoustic parallax ILD (Brungart & Rabinowitz):
            # KEMAR is measured at 1.4m; inside 0.75m, r_L and r_R diverge physically.
            if dist_clamped < 0.75:
                r_eff = max(0.14, dist_clamped * 0.55)
                sin_lat = math.sin(theta_lat)
                r_L = math.sqrt(r_eff * r_eff + head_radius_m * head_radius_m + 2.0 * r_eff * head_radius_m * sin_lat)
                r_R = math.sqrt(r_eff * r_eff + head_radius_m * head_radius_m - 2.0 * r_eff * head_radius_m * sin_lat)
                nf_blend = (0.75 - dist_clamped) / 0.63
                ild_L = float(np.clip(1.0 + nf_blend * ((r_eff / max(r_L, 0.06)) ** 0.75 - 1.0), 0.60, 1.55))
                ild_R = float(np.clip(1.0 + nf_blend * ((r_eff / max(r_R, 0.06)) ** 0.75 - 1.0), 0.60, 1.55))
            else:
                ild_L = 1.0
                ild_R = 1.0

            y_L = y_L_unit * float(dist_gain * ild_L)
            y_R = y_R_unit * float(dist_gain * ild_R)

            # Near-field warmth (<240 Hz) + intimate vocal presence (2.5-5.5 kHz) when dist < 0.75
            if dist_clamped < 0.75 and proximity_boost_db > 0.1:
                prox_factor = ((0.75 - dist_clamped) / 0.63) * (proximity_boost_db / 6.0)
                seg_bass = np.zeros(L, dtype=np.float32)
                seg_bass[:cur_len] = mono_bass[s_start:s_end] * window[:cur_len]
                seg_pres = np.zeros(L, dtype=np.float32)
                seg_pres[:cur_len] = mono_pres[s_start:s_end] * window[:cur_len]
                sin_az = float(math.sin(az_src_rad))
                base_warmth = prox_factor * 0.42
                b_gain_R = base_warmth + max(0.0, sin_az) * prox_factor * 0.55
                b_gain_L = base_warmth + max(0.0, -sin_az) * prox_factor * 0.55
                p_gain = prox_factor * 0.45
                y_L[:cur_len] = _safe(y_L[:cur_len] + seg_bass[:cur_len] * b_gain_L + seg_pres[:cur_len] * (p_gain * ild_L), "y_L_prox")
                y_R[:cur_len] = _safe(y_R[:cur_len] + seg_bass[:cur_len] * b_gain_R + seg_pres[:cur_len] * (p_gain * ild_R), "y_R_prox")

            out_L[s_start : s_start + len(y_L)] += y_L
            out_R[s_start : s_start + len(y_R)] += y_R

            # Room feed: scales up with distance so D/R ratio drops naturally at dist 3..4
            if room_send > 1e-4:
                wet_gain = room_send * max(dist_gain, 0.55)
                wet_in_L[s_start : s_start + len(y_L_unit)] += y_L_unit * wet_gain
                wet_in_R[s_start : s_start + len(y_R_unit)] += y_R_unit * wet_gain

        out_L = _safe(out_L[:num_samples].astype(np.float32), "out_L_post_ola")
        out_R = _safe(out_R[:num_samples].astype(np.float32), "out_R_post_ola")
        wet_in_L = _safe(wet_in_L[:num_samples].astype(np.float32), "wet_in_L")
        wet_in_R = _safe(wet_in_R[:num_samples].astype(np.float32), "wet_in_R")

        # 3. Early Room Reflections (distance-dependent D/R ratio)
        er_taps_ms = (7.2, 11.4, 17.1, 23.8, 31.5, 41.2)
        er_gains = (0.14, 0.11, 0.085, 0.065, 0.048, 0.032)
        max_tap = int(er_taps_ms[-1] * 0.001 * sample_rate)
        if num_samples > max_tap + 1:
            refl_L = np.zeros_like(out_L)
            refl_R = np.zeros_like(out_R)
            for idx_tap, (t_ms, g_tap) in enumerate(zip(er_taps_ms, er_gains)):
                d_tap = int(round(t_ms * 0.001 * sample_rate))
                if d_tap <= 0 or d_tap >= num_samples:
                    continue
                if idx_tap % 2 == 0:
                    refl_L[d_tap:] += wet_in_R[:-d_tap] * g_tap
                    refl_R[d_tap:] += wet_in_L[:-d_tap] * g_tap
                else:
                    refl_L[d_tap:] += wet_in_L[:-d_tap] * g_tap
                    refl_R[d_tap:] += wet_in_R[:-d_tap] * g_tap

            er_cut = float(np.clip(4500.0 / nyq, 1e-4, 0.90))
            sos_er = scipy.signal.butter(1, er_cut, btype="low", output="sos")
            refl_L = _safe(scipy.signal.sosfilt(sos_er, refl_L).astype(np.float32), "refl_L")
            refl_R = _safe(scipy.signal.sosfilt(sos_er, refl_R).astype(np.float32), "refl_R")
            out_L = _safe(out_L + refl_L, "out_L_er")
            out_R = _safe(out_R + refl_R, "out_R_er")

    else:
        out_L, out_R = _analytical_fallback(
            mono_filtered,
            sample_rate,
            fps,
            cycle_frames,
            path_dict,
            interp_motion,
            smooth,
            sample_path_fn,
            proximity_boost_db,
            head_radius_m,
        )
        out_L = _safe(out_L, "fallback_L")
        out_R = _safe(out_R, "fallback_R")

    # 4. Holophonic Reference Wave (Zuccarelli contra-lateral phase interference)
    if holophonic_coherence > 1e-4:
        out_L, out_R = _holophonic_reference_wave(out_L, out_R, sample_rate, holophonic_coherence)

    # 5–6. LUFS normalization (ITU-R BS.1770-4) + true-peak soft-knee limiter
    out_L, out_R = _lufs_normalize_and_limit(
        out_L, out_R, sample_rate,
        target_lufs=-14.0,
        true_peak_dbtp=-0.1,   # 0 dBFS peak (máximo sin clipear)
    )

    stereo_out = np.stack([out_L, out_R], axis=0)  # [2, num_samples]
    result = torch.from_numpy(stereo_out).unsqueeze(0)  # [1, 2, num_samples]

    # 7. Torch-level NaN guard
    if not torch.isfinite(result).all():
        print("[holophonic_dsp] WARNING: non-finite values in output tensor — zeroing")
        result = torch.zeros_like(result)

    return result


# ---------------------------------------------------------------------------
# Analytical fallback (Woodworth-Schlosberg + fractional ITD + D/R room)
# ---------------------------------------------------------------------------
def _analytical_fallback(
    mono,
    sample_rate,
    fps,
    cycle_frames,
    path_dict,
    interp_motion,
    smooth,
    sample_path_fn,
    proximity_boost_db,
    head_radius_m=0.0875,
):
    num_samples = len(mono)
    block_size = 64
    num_blocks = (num_samples + block_size - 1) // block_size
    block_times = (np.arange(num_blocks, dtype=np.float64) * block_size) / float(sample_rate)
    frame_coords = 1.0 + (block_times * fps) % cycle_frames

    az_blocks = np.zeros(num_blocks, dtype=np.float32)
    el_blocks = np.zeros(num_blocks, dtype=np.float32)
    dist_blocks = np.zeros(num_blocks, dtype=np.float32)

    for b in range(num_blocks):
        az, el, dist = sample_path_fn(path_dict, float(frame_coords[b]), interp_motion, smooth)
        az_blocks[b] = az if math.isfinite(az) else 0.0
        el_blocks[b] = el if math.isfinite(el) else 0.0
        dist_blocks[b] = dist if math.isfinite(dist) else 1.0

    az_wrapped = ((az_blocks + 180.0) % 360.0) - 180.0
    cam_az = np.radians(az_wrapped)
    # Fix (2): el_source = -el
    src_el = np.radians(np.clip(-el_blocks, -88.0, 88.0))
    src_dist = np.clip(dist_blocks, 0.12, 4.5)

    # +az = Right -> z_blocks > 0 = Right
    z_blocks = _safe((np.cos(src_el) * np.sin(cam_az)).astype(np.float32), "z_blocks")

    theta_lat = np.arcsin(np.clip(z_blocks, -1.0, 1.0))
    abs_lat = np.abs(theta_lat)

    c = 343.0
    itd_sec = (head_radius_m / c) * (np.sin(abs_lat) + abs_lat)
    itd_sec = _safe(itd_sec, "itd_sec")

    delay_L = np.where(z_blocks > 0, itd_sec * sample_rate, 0.0).astype(np.float32)
    delay_R = np.where(z_blocks < 0, itd_sec * sample_rate, 0.0).astype(np.float32)

    g_dist = np.where(
        src_dist < 1.0,
        np.minimum(1.85, 1.0 / (src_dist ** 0.45)),
        1.0 / (src_dist ** 0.68),
    ).astype(np.float32)
    g_dist = _safe(g_dist, "g_dist")

    g_dir_R = np.clip(0.65 * (1.0 + z_blocks) + 0.05, 0.05, 1.0) * g_dist
    g_dir_L = np.clip(0.65 * (1.0 - z_blocks) + 0.05, 0.05, 1.0) * g_dist

    out_L = np.zeros(num_samples, dtype=np.float32)
    out_R = np.zeros(num_samples, dtype=np.float32)

    for b in range(num_blocks):
        s_start = b * block_size
        s_end = min(s_start + block_size, num_samples)
        cur_len = s_end - s_start
        if cur_len <= 0:
            break

        idx = np.arange(s_start, s_end, dtype=np.float64)
        pos_L = np.clip(idx - float(delay_L[b]), 0.0, float(num_samples - 1))
        pos_R = np.clip(idx - float(delay_R[b]), 0.0, float(num_samples - 1))
        seg_L = np.interp(pos_L, np.arange(num_samples, dtype=np.float64), mono).astype(np.float32)
        seg_R = np.interp(pos_R, np.arange(num_samples, dtype=np.float64), mono).astype(np.float32)

        out_L[s_start:s_end] = seg_L * g_dir_L[b]
        out_R[s_start:s_end] = seg_R * g_dir_R[b]

    return out_L, out_R
