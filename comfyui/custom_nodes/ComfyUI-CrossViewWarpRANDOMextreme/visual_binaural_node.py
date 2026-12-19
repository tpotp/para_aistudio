"""Visual-tracking Binaural 3D Audio Sync node for ComfyUI-CrossViewWarpRANDOMextreme.

Tracks the subject's real screen scale and position directly from the final
rendered video frames (in-memory tensor, zero disk decode). When running inside a
VHS Meta-Batch, accumulates raw per-frame visual tracks across all batches (with
exact overlap handling) and spatializes the FULL audio track ONCE on the final
batch using KEMAR min-phase HRTF + near-field parallax + global BS.1770 LUFS
(-14 LUFS, -0.1 dBTP) so the audio always matches the complete camera trajectory.
"""

import json
import os
import numpy as np
import cv2
import torch
from scipy.ndimage import gaussian_filter1d

try:
    from .holophonic_dsp import spatialize_holophonic_audio
    from .audio_reactive_warp_node import (
        _normalize_audio_dict,
        _get_vhs_metabatch_info,
        _parse_keyframes,
        _prepare_path,
        _sample_path,
    )
except (ImportError, ValueError):
    from holophonic_dsp import spatialize_holophonic_audio
    from audio_reactive_warp_node import (
        _normalize_audio_dict,
        _get_vhs_metabatch_info,
        _parse_keyframes,
        _prepare_path,
        _sample_path,
    )


# Process-local accumulator across VHS Meta-Batch requeues, keyed by manager uid
_BATCH_TRACK_ACCUM = {}
_BATCH_TRAJ_ACCUM = {}
_SYNC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_trajectory_sync.json")


def _fit_audio_to_video(audio_dict, total_frames: int, fps: float):
    """Make the audio window exactly equal to the rendered camera window."""
    if not isinstance(audio_dict, dict):
        return audio_dict
    waveform = audio_dict.get("waveform")
    sample_rate = int(audio_dict.get("sample_rate", 44100))
    if waveform is None or not torch.is_tensor(waveform):
        return audio_dict
    target_samples = max(1, int(round(float(total_frames) / max(1.0, float(fps)) * sample_rate)))
    current_samples = int(waveform.shape[-1])
    if current_samples > target_samples:
        waveform = waveform[..., :target_samples]
    elif current_samples < target_samples:
        waveform = torch.nn.functional.pad(waveform, (0, target_samples - current_samples))
    return {"waveform": waveform, "sample_rate": sample_rate}


def _detect_batch_raw_tracks(images: torch.Tensor, step: int = 3):
    """Detect raw per-frame (w_frac, cx, cy) arrays of length B from [B, H, W, C] tensor."""
    total = int(images.shape[0])
    step = max(1, int(step))
    W, H = 352, 640

    fc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    pc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

    indices = list(range(0, total, step))
    n = len(indices)
    s_w = np.full(n, np.nan, dtype=np.float32)
    s_cx = np.full(n, np.nan, dtype=np.float32)
    s_cy = np.full(n, np.nan, dtype=np.float32)

    for idx, fi in enumerate(indices):
        frame_np = (images[fi].detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
        gray = cv2.equalizeHist(cv2.cvtColor(cv2.resize(frame_np, (W, H)), cv2.COLOR_RGB2GRAY))

        faces = fc.detectMultiScale(gray, 1.12, 3, minSize=(18, 18))
        if len(faces) == 0:
            faces = pc.detectMultiScale(gray, 1.12, 3, minSize=(18, 18))
        if len(faces) == 0:
            flipped = cv2.flip(gray, 1)
            ff = pc.detectMultiScale(flipped, 1.12, 3, minSize=(18, 18))
            if len(ff) > 0:
                x, y, fw, fh = max(ff, key=lambda b: b[2] * b[3])
                faces = [(W - x - fw, y, fw, fh)]
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            s_w[idx] = fw / float(W)
            s_cx[idx] = (x + fw * 0.5) / float(W)
            s_cy[idx] = (y + fh * 0.5) / float(H)

    # Expand sampled detections to exact per-frame length B (keeping NaNs for gaps)
    raw_w = np.full(total, np.nan, dtype=np.float32)
    raw_cx = np.full(total, np.nan, dtype=np.float32)
    raw_cy = np.full(total, np.nan, dtype=np.float32)
    for idx, fi in enumerate(indices):
        end_fi = min(total, fi + step)
        if np.isfinite(s_w[idx]):
            raw_w[fi:end_fi] = s_w[idx]
            raw_cx[fi:end_fi] = s_cx[idx]
            raw_cy[fi:end_fi] = s_cy[idx]
    return raw_w, raw_cx, raw_cy


def _tracks_to_keyframes(raw_w: np.ndarray, raw_cx: np.ndarray, raw_cy: np.ndarray, fps: float, smoothing_sec: float, step: int = 3):
    """Convert raw per-frame detections across the full timeline into smooth CrossViewWarp keyframes."""
    total = len(raw_w)
    fps = max(1.0, float(fps))
    step = max(1, int(step))

    # Downsample back to regular grid `step` so long_gap / smoothing match standalone tracker
    indices = list(range(0, total, step))
    w_f = raw_w[indices].copy()
    cx_f = raw_cx[indices].copy()
    cy_f = raw_cy[indices].copy()
    n = len(indices)

    long_gap = max(10, int(1.5 * fps / step))
    i = 0
    while i < n:
        if not np.isfinite(w_f[i]):
            j = i
            while j < n and not np.isfinite(w_f[j]):
                j += 1
            if (j - i) >= long_gap:
                prev_w = w_f[i - 1] if i > 0 else 0.08
                next_w = w_f[j] if j < n else 0.08
                if not (prev_w > 0.65 and next_w > 0.65):
                    w_f[i:j] = 0.08
                    cx_f[i:j] = 0.50
                    cy_f[i:j] = 0.50
            i = j
        else:
            i += 1

    idx_all = np.arange(n)
    for arr, default in [(w_f, 0.25), (cx_f, 0.5), (cy_f, 0.45)]:
        m = np.isfinite(arr)
        if m.any():
            arr[~m] = np.interp(idx_all[~m], idx_all[m], arr[m])
        else:
            arr[:] = default

    sigma = max(1.0, float(smoothing_sec) * fps / step)
    w_s = gaussian_filter1d(w_f, sigma=sigma)
    cx_s = gaussian_filter1d(cx_f, sigma=sigma)
    cy_s = gaussian_filter1d(cy_f, sigma=sigma)

    dist_s = np.clip(0.14 / (np.maximum(w_s, 0.06) ** 1.32), 0.16, 4.0)
    az_s = np.clip((cx_s - 0.5) * 140.0, -75.0, 75.0)
    el_s = np.clip((cy_s - 0.5) * 90.0, -45.0, 60.0)

    kfs = []
    for idx, fi in enumerate(indices):
        kfs.append({
            "f": int(fi + 1),
            "az": round(float(az_s[idx]), 2),
            "el": round(float(el_s[idx]), 2),
            "dist": round(float(dist_s[idx]), 3),
        })
    if kfs[-1]["f"] != total:
        kfs.append({
            "f": total,
            "az": kfs[-1]["az"],
            "el": kfs[-1]["el"],
            "dist": kfs[-1]["dist"],
        })
    return kfs


def _resolve_metabatch(meta_batch, prompt=None):
    """Resolve VHS_BatchManager state directly from input or sys.modules fallback."""
    if meta_batch is not None:
        uid = str(getattr(meta_batch, "unique_id", None) or "default")
        requeue = int(getattr(meta_batch, "current_requeue", 0))
        if prompt is not None and uid in prompt:
            requeue = int(prompt[uid].get("inputs", {}).get("requeue", requeue))
        fpb = int(getattr(meta_batch, "frames_per_batch", 0))
        overlap = max(0, int(getattr(meta_batch, "overlap", 0)))
        total_b = None
        try:
            total_b = meta_batch.calculate_total_batches()
        except Exception:
            total_b = None
        has_closed = bool(getattr(meta_batch, "has_closed_inputs", False))
        is_last = has_closed or (total_b is not None and (requeue + 1) >= int(total_b))
        return {
            "batch_idx": max(0, requeue),
            "frames_per_batch": fpb,
            "overlap": overlap,
            "total_batches": int(total_b) if total_b is not None else None,
            "is_last": is_last,
            "uid": uid,
        }
    return _get_vhs_metabatch_info()


def _merge_batch_tracks(uid: str, batch_idx: int, overlap: int, raw_w: np.ndarray, raw_cx: np.ndarray, raw_cy: np.ndarray):
    """Accumulate raw per-frame tracks for VHS Meta-Batch without duplicating overlap frames."""
    if batch_idx == 0 or uid not in _BATCH_TRACK_ACCUM:
        _BATCH_TRACK_ACCUM[uid] = {}
    _BATCH_TRACK_ACCUM[uid][batch_idx] = (raw_w, raw_cx, raw_cy)

    # Assemble in batch order: batch 0 keeps all frames, batch k>0 skips leading `overlap` frames
    parts_w, parts_cx, parts_cy = [], [], []
    for k in sorted(_BATCH_TRACK_ACCUM[uid].keys()):
        bw, bcx, bcy = _BATCH_TRACK_ACCUM[uid][k]
        skip = min(overlap, max(0, len(bw) - 1)) if k > 0 else 0
        parts_w.append(bw[skip:])
        parts_cx.append(bcx[skip:])
        parts_cy.append(bcy[skip:])
    return np.concatenate(parts_w), np.concatenate(parts_cx), np.concatenate(parts_cy)


def _resolve_batch_traj_arrays(camera_trajectory_json: str, batch_idx: int, B: int):
    """Sample per-frame (az, el, dist) arrays of length B from camera_trajectory_json or sync file."""
    if _parse_keyframes is None or _prepare_path is None or _sample_path is None:
        return None
    raw = str(camera_trajectory_json or "").strip()
    if not raw or raw in ("[]", "null"):
        try:
            if os.path.exists(_SYNC_FILE):
                with open(_SYNC_FILE, "r", encoding="utf-8") as sf:
                    sd = json.load(sf)
                batches = sd.get("batches", []) if isinstance(sd, dict) else []
                if 0 <= batch_idx < len(batches):
                    kfs_sync = batches[batch_idx].get("keyframes")
                    if kfs_sync:
                        raw = json.dumps(kfs_sync)
        except Exception:
            raw = ""
    if not raw or raw in ("[]", "null"):
        return None
    try:
        raw_list = json.loads(raw)
        if not isinstance(raw_list, list) or not raw_list:
            return None
        max_f = max(int(round(float(kf["f"]))) for kf in raw_list if isinstance(kf, dict) and "f" in kf)
        parsed = _parse_keyframes(raw, max(B, max_f))
        if not parsed:
            return None
        path_dict = _prepare_path(parsed)
        az_arr = np.empty(B, dtype=np.float32)
        el_arr = np.empty(B, dtype=np.float32)
        dist_arr = np.empty(B, dtype=np.float32)
        for i in range(B):
            az_v, el_v, dist_v = _sample_path(path_dict, float(i + 1), "linear", True)
            az_arr[i] = float(az_v)
            el_arr[i] = float(el_v)
            dist_arr[i] = float(dist_v)
        az_arr = np.degrees(np.unwrap(np.radians(az_arr.astype(np.float64)))).astype(np.float32)
        return az_arr, el_arr, dist_arr
    except Exception as err:
        print(f"[CrossViewVisualBinauralSync] Warning: failed to resolve batch trajectory ({err})")
        return None


def _merge_batch_trajectories(uid: str, batch_idx: int, overlap: int, az_arr: np.ndarray, el_arr: np.ndarray, dist_arr: np.ndarray):
    """Accumulate per-batch camera trajectories for VHS Meta-Batch without duplicating overlap frames."""
    if batch_idx == 0 or uid not in _BATCH_TRAJ_ACCUM:
        _BATCH_TRAJ_ACCUM[uid] = {}
    _BATCH_TRAJ_ACCUM[uid][batch_idx] = (az_arr, el_arr, dist_arr)

    parts_az, parts_el, parts_dist = [], [], []
    for k in sorted(_BATCH_TRAJ_ACCUM[uid].keys()):
        baz, bel, bdist = _BATCH_TRAJ_ACCUM[uid][k]
        skip = min(overlap, max(0, len(baz) - 1)) if k > 0 else 0
        parts_az.append(baz[skip:])
        parts_el.append(bel[skip:])
        parts_dist.append(bdist[skip:])
    full_az = np.degrees(np.unwrap(np.radians(np.concatenate(parts_az).astype(np.float64)))).astype(np.float32)
    return full_az, np.concatenate(parts_el), np.concatenate(parts_dist)


def _traj_arrays_to_keyframes(az_arr: np.ndarray, el_arr: np.ndarray, dist_arr: np.ndarray):
    """Convert dense per-frame (az, el, dist) arrays into CrossViewWarp keyframes."""
    return [
        {
            "f": int(i + 1),
            "az": round(float(az_arr[i]), 2),
            "el": round(float(el_arr[i]), 2),
            "dist": round(float(np.clip(dist_arr[i], 0.12, 4.5)), 3),
        }
        for i in range(len(az_arr))
    ]


class CrossViewVisualBinauralSync:
    """Spatializes audio using the real subject trajectory tracked from rendered video frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                "proximity_boost_db": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 12.0, "step": 0.5}),
                "holophonic_coherence": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 0.5, "step": 0.01}),
                "smoothing_sec": ("FLOAT", {"default": 0.12, "min": 0.02, "max": 1.0, "step": 0.02}),
                "sample_step": ("INT", {"default": 3, "min": 1, "max": 10, "step": 1}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "meta_batch": ("VHS_BatchManager",),
                "sync_mode": (["visual_face_tracking", "camera_trajectory_sync"], {"default": "visual_face_tracking"}),
                "camera_trajectory_json": ("STRING", {"default": "", "forceInput": True}),
            },
            "hidden": {
                "prompt": "PROMPT",
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("binaural_audio", "trajectory_json")
    FUNCTION = "execute"
    CATEGORY = "CrossViewWarp/Audio"

    def execute(
        self,
        images,
        fps=30.0,
        proximity_boost_db=6.0,
        holophonic_coherence=0.18,
        smoothing_sec=0.12,
        sample_step=3,
        audio=None,
        meta_batch=None,
        sync_mode="visual_face_tracking",
        camera_trajectory_json="",
        prompt=None,
    ):
        B = max(2, int(images.shape[0]))
        fps_f = max(1.0, float(fps))
        step_i = max(1, int(sample_step))

        mb = _resolve_metabatch(meta_batch, prompt)
        used_traj_sync = False

        if sync_mode == "camera_trajectory_sync":
            b_idx = mb["batch_idx"] if mb is not None else 0
            traj_batch = _resolve_batch_traj_arrays(camera_trajectory_json, batch_idx=b_idx, B=B)
            if traj_batch is None and mb is not None and mb["uid"] in _BATCH_TRAJ_ACCUM and _BATCH_TRAJ_ACCUM[mb["uid"]]:
                # Preserve previously accumulated batches if the final batch had no trajectory string
                last_k = max(_BATCH_TRAJ_ACCUM[mb["uid"]].keys())
                laz, lel, ldist = _BATCH_TRAJ_ACCUM[mb["uid"]][last_k]
                traj_batch = (
                    np.full(B, float(laz[-1]), dtype=np.float32),
                    np.full(B, float(lel[-1]), dtype=np.float32),
                    np.full(B, float(ldist[-1]), dtype=np.float32),
                )
            if traj_batch is not None:
                used_traj_sync = True
                az_b, el_b, dist_b = traj_batch
                if mb is not None:
                    uid = mb["uid"]
                    overlap = mb["overlap"]
                    full_az, full_el, full_dist = _merge_batch_trajectories(uid, b_idx, overlap, az_b, el_b, dist_b)
                    total_frames = len(full_az)
                    if not mb["is_last"]:
                        print(
                            f"[CrossViewVisualBinauralSync] MetaBatch {b_idx + 1}/{mb['total_batches'] or '?'} "
                            f"accumulated {B} traj frames -> total={total_frames} frames (deferring spatialize to final batch)"
                        )
                        return (audio, "[]")
                    kfs = _traj_arrays_to_keyframes(full_az, full_el, full_dist)
                    _BATCH_TRAJ_ACCUM.pop(uid, None)
                else:
                    total_frames = B
                    kfs = _traj_arrays_to_keyframes(az_b, el_b, dist_b)

        if not used_traj_sync:
            raw_w, raw_cx, raw_cy = _detect_batch_raw_tracks(images, step=step_i)

            if mb is not None:
                uid = mb["uid"]
                batch_idx = mb["batch_idx"]
                overlap = mb["overlap"]
                full_w, full_cx, full_cy = _merge_batch_tracks(uid, batch_idx, overlap, raw_w, raw_cx, raw_cy)
                total_frames = len(full_w)

                if not mb["is_last"]:
                    print(
                        f"[CrossViewVisualBinauralSync] MetaBatch {batch_idx + 1}/{mb['total_batches'] or '?'} "
                        f"accumulated {B} frames -> total={total_frames} frames (deferring spatialize to final batch)"
                    )
                    return (audio, "[]")

                # Final batch: compute smooth trajectory across ENTIRE video & spatialize FULL audio once
                kfs = _tracks_to_keyframes(full_w, full_cx, full_cy, fps=fps_f, smoothing_sec=float(smoothing_sec), step=step_i)
                _BATCH_TRACK_ACCUM.pop(uid, None)
            else:
                total_frames = B
                kfs = _tracks_to_keyframes(raw_w, raw_cx, raw_cy, fps=fps_f, smoothing_sec=float(smoothing_sec), step=step_i)

        traj_json = json.dumps(kfs)
        if audio is None:
            return (None, traj_json)

        norm_audio = _normalize_audio_dict(audio, target_peak=0.95, target_rms=0.20)
        if norm_audio is None or _parse_keyframes is None or _prepare_path is None or _sample_path is None:
            return (norm_audio, traj_json)

        # The camera trajectory is the authority for duration. This prevents
        # VHS/ffmpeg from stretching or truncating a different audio window.
        norm_audio = _fit_audio_to_video(norm_audio, total_frames=total_frames, fps=fps_f)

        parsed = _parse_keyframes(traj_json, total_frames)
        path_dict = _prepare_path(parsed)
        holo_wav = spatialize_holophonic_audio(
            norm_audio["waveform"],
            norm_audio["sample_rate"],
            fps=fps_f,
            total_frames=total_frames,
            path_dict=path_dict,
            interp_motion="linear" if used_traj_sync else "ease_in_out",
            smooth=True,
            proximity_boost_db=float(proximity_boost_db),
            holophonic_coherence=float(holophonic_coherence),
            sample_path_fn=_sample_path,
        )
        print(
            f"[CrossViewVisualBinauralSync] Final spatialize: {total_frames} frames @ {fps_f:.2f}fps -> "
            f"{len(kfs)} keyframes | audio={holo_wav.shape[-1]/norm_audio['sample_rate']:.2f}s"
        )

        # Keep the same direct-WAV behavior as the legacy spatializer, but
        # write the result produced by the visual trajectory motor.
        try:
            import scipy.io.wavfile as wavfile
            try:
                import folder_paths
                out_dir = folder_paths.get_output_directory()
            except Exception:
                out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
            os.makedirs(out_dir, exist_ok=True)
            wav_path = os.path.join(out_dir, "SOLO_AUDIO_3D_Holophonic.wav")
            w_np = holo_wav.squeeze(0).detach().cpu().numpy().T
            peak = float(np.max(np.abs(w_np))) if w_np.size else 0.0
            if peak > 1.0:
                w_np = w_np / peak * 0.98
            wavfile.write(wav_path, int(norm_audio["sample_rate"]), (w_np * 32767.0).astype(np.int16))
            print(f"[CrossViewVisualBinauralSync] Saved direct WAV: {wav_path}")
        except Exception as err:
            print(f"[CrossViewVisualBinauralSync] Direct WAV save failed: {err}")
        return ({"waveform": holo_wav, "sample_rate": norm_audio["sample_rate"]}, traj_json)


NODE_CLASS_MAPPINGS = {
    "CrossViewVisualBinauralSync": CrossViewVisualBinauralSync,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CrossViewVisualBinauralSync": "CrossView Visual Binaural 3D Sync",
}
