import os
import sys
import json
import random
from collections.abc import Mapping
import numpy as np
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

_STATE_FILE = os.path.join(current_dir, "random_warp_extreme_state.json")
_SYNC_FILE  = os.path.join(current_dir, "audio_trajectory_sync.json")


def _clear_trajectory_sync():
    """Reset the audio-video trajectory sync file (called on first batch of a new render)."""
    try:
        with open(_SYNC_FILE, "w", encoding="utf-8") as f:
            json.dump({"batches": []}, f)
    except Exception:
        pass


def _write_trajectory_sync(chosen_name: str, kf_list: list):
    """Append this batch's trajectory info to the sync file for the spatializer."""
    try:
        data = {"batches": []}
        if os.path.exists(_SYNC_FILE):
            with open(_SYNC_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        data["batches"].append({"name": chosen_name, "keyframes": kf_list})
        with open(_SYNC_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def _clamp(val, min_v, max_v):
    return max(min_v, min(max_v, val))


def _normalize_audio_waveform(wav_np: np.ndarray, target_peak: float = 0.95, target_rms: float = 0.20) -> np.ndarray:
    """DC removal, active-region RMS loudness balance, soft-knee limiter, and 0.95 peak normalization."""
    arr = np.asarray(wav_np, dtype=np.float32)
    if arr.size == 0:
        return arr
    arr = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    arr = arr - np.mean(arr, axis=-1, keepdims=True)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs < 1e-7:
        return np.zeros_like(arr, dtype=np.float32)
    abs_arr = np.abs(arr)
    active_mask = abs_arr >= max(1e-5, max_abs * 0.03)
    if np.any(active_mask):
        rms = float(np.sqrt(np.mean(arr[active_mask] ** 2) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
    if rms > 1e-7:
        arr = arr * float(np.clip(target_rms / rms, 0.20, 20.0))
    post_peak = float(np.max(np.abs(arr)))
    if post_peak > target_peak:
        knee = 0.85 * target_peak
        over = np.maximum(np.abs(arr) - knee, 0.0)
        headroom = max(target_peak - knee, 1e-4)
        compressed = knee + headroom * np.tanh(over / headroom)
        arr = np.where(np.abs(arr) > knee, np.sign(arr) * compressed, arr)
        post_peak = float(np.max(np.abs(arr)))
    if post_peak > 1e-7:
        arr = arr * (target_peak / post_peak)
    return np.clip(arr, -target_peak, target_peak).astype(np.float32)

def _build_keyframes_from_waypoints(waypoints, total_frames, speed_mult=1.0, dist_scale=1.0):
    """
    Given a list of waypoints [(t_rel, az, el, dist), ...],
    where t_rel is in [0.0, 1.0], maps them to 1-based frames [1..total_frames].
    Ensures:
      - Frame 1 is the first keyframe.
      - Frame total_frames is the last keyframe.
      - Strictly ascending frames with no duplicate frame numbers.
      - Safe mathematical bounds for az, el, and dist.
    """
    total_frames = max(2, int(total_frames))
    n = len(waypoints)
    
    raw_frames = []
    for i, (t, az, el, dist) in enumerate(waypoints):
        if i == 0:
            f = 1
        elif i == n - 1:
            f = total_frames
        else:
            f = int(round(1 + t * (total_frames - 1)))
        raw_frames.append(f)
    
    assigned_frames = [1] * n
    assigned_frames[-1] = total_frames
    
    for i in range(1, n - 1):
        assigned_frames[i] = max(assigned_frames[i - 1] + 1, min(raw_frames[i], total_frames - (n - 1 - i)))
    
    for i in range(n - 2, 0, -1):
        if assigned_frames[i] >= assigned_frames[i + 1]:
            assigned_frames[i] = max(1, assigned_frames[i + 1] - 1)

    kfs = []
    for i, (t, az, el, dist) in enumerate(waypoints):
        f = int(assigned_frames[i])
        cur_az = float(az * speed_mult)
        cur_el = float(_clamp(el, -88.0, 88.0))
        cur_dist = float(_clamp(dist * dist_scale, 0.2, 3.0))
        
        kfs.append({
            "f": f,
            "az": round(cur_az, 2),
            "el": round(cur_el, 2),
            "dist": round(cur_dist, 3)
        })
    
    dedup = []
    seen_f = set()
    for item in kfs:
        if item["f"] not in seen_f:
            seen_f.add(item["f"])
            dedup.append(item)
            
    if len(dedup) < 2:
        dedup = [
            {"f": 1, "az": kfs[0]["az"], "el": kfs[0]["el"], "dist": kfs[0]["dist"]},
            {"f": total_frames, "az": kfs[-1]["az"], "el": kfs[-1]["el"], "dist": kfs[-1]["dist"]}
        ]
    
    dedup[0]["f"] = 1
    dedup[-1]["f"] = total_frames
    return dedup


# ==============================================================================
# 18 EXTREME CINEMATIC & FPV DRONE CAMERA TRAJECTORIES
# ==============================================================================

def traj_fpv_drone_dive_and_swoop(b, speed=1.0, dist_s=1.0):
    """High altitude zenith dive, skimming centimeter-close to subject and climbing."""
    wps = [
        (0.0, 0.0, 78.0, 2.8),
        (0.35, -20.0, 25.0, 1.2),
        (0.70, -35.0, -35.0, 0.30),
        (1.0, 45.0, 45.0, 2.2),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_spiral_ascending_vortex(b, speed=1.0, dist_s=1.0):
    """360+ corkscrew spiral rising from low tight shot to stratosphere aerial."""
    wps = [
        (0.0, -160.0, -40.0, 0.35),
        (0.20, -90.0, -20.0, 0.55),
        (0.40, 0.0, 5.0, 0.95),
        (0.60, 90.0, 30.0, 1.50),
        (0.80, 180.0, 55.0, 2.10),
        (1.0, -90.0, 75.0, 2.70),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_spiral_descending_plunge(b, speed=1.0, dist_s=1.0):
    """Aerial top-down corkscrew spiral drilling down directly onto face/eyes."""
    wps = [
        (0.0, 170.0, 80.0, 2.8),
        (0.20, 90.0, 55.0, 2.1),
        (0.40, 0.0, 30.0, 1.4),
        (0.60, -90.0, 10.0, 0.8),
        (0.80, -170.0, -10.0, 0.45),
        (1.0, -60.0, -20.0, 0.25),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_face_punch_180_whip_out(b, speed=1.0, dist_s=1.0):
    """Edgar Wright/Michael Bay face crash: slams to face, 180 wrap, whip-out."""
    wps = [
        (0.0, 0.0, 10.0, 2.5),
        (0.30, -15.0, 0.0, 0.25),
        (0.50, 75.0, 15.0, 0.30),
        (0.65, 170.0, -10.0, 0.35),
        (1.0, -45.0, 25.0, 2.6),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_full_360_speed_orbit(b, speed=1.0, dist_s=1.0):
    """Rapid 360 revolution around scene center with undulating elevation."""
    wps = [
        (0.0, -180.0, 10.0, 1.0),
        (0.25, -90.0, -30.0, 1.4),
        (0.50, 0.0, 35.0, 0.65),
        (0.75, 90.0, -25.0, 1.3),
        (1.0, 180.0, 10.0, 1.0),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_double_720_hyper_orbit(b, speed=1.0, dist_s=1.0):
    """Dual 720 high-speed hyper-orbital revolution."""
    wps = [
        (0.0, 0.0, -15.0, 1.3),
        (0.125, 90.0, 20.0, 0.8),
        (0.25, 180.0, -10.0, 1.2),
        (0.375, -90.0, 25.0, 0.7),
        (0.50, 0.0, -20.0, 1.1),
        (0.625, 90.0, 30.0, 0.6),
        (0.75, 180.0, -15.0, 1.0),
        (0.875, -90.0, 20.0, 0.8),
        (1.0, 0.0, 0.0, 1.2),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_fpv_slingshot_power_loop(b, speed=1.0, dist_s=1.0):
    """Ground-to-sky vertical loop over the top of the subject's crown."""
    wps = [
        (0.0, -40.0, -65.0, 1.3),
        (0.35, -10.0, 10.0, 0.6),
        (0.55, 0.0, 85.0, 0.35),
        (0.75, 60.0, 15.0, 1.2),
        (1.0, 110.0, -35.0, 2.6),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_dolly_zoom_crash_orbit(b, speed=1.0, dist_s=1.0):
    """Hitchcock vertigo push-in crash zoom, lateral banking, snap retreat."""
    wps = [
        (0.0, -50.0, -20.0, 2.8),
        (0.40, 0.0, 0.0, 0.22),
        (0.65, 85.0, 25.0, 0.50),
        (1.0, -30.0, -15.0, 2.2),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_gods_eye_drone_drop(b, speed=1.0, dist_s=1.0):
    """Zenith 90 top-down satellite drop leveling to ground-skimming worm eye."""
    wps = [
        (0.0, 0.0, 88.0, 2.9),
        (0.35, 25.0, 55.0, 1.7),
        (0.65, -30.0, 0.0, 0.55),
        (1.0, 65.0, -45.0, 0.35),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_fpv_knife_edge_slalom(b, speed=1.0, dist_s=1.0):
    """High-velocity diagonal slalom flyby carving past the shoulder."""
    wps = [
        (0.0, -140.0, 35.0, 2.4),
        (0.35, -45.0, -20.0, 0.30),
        (0.65, 35.0, 10.0, 0.70),
        (1.0, 125.0, 45.0, 2.3),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_figure_8_infinity_rollercoaster(b, speed=1.0, dist_s=1.0):
    """3D Lissajous infinity figure-8 weaving around subject."""
    wps = [
        (0.0, -60.0, 30.0, 1.5),
        (0.16, 0.0, -25.0, 0.35),
        (0.33, 60.0, 30.0, 1.5),
        (0.50, 0.0, 10.0, 0.55),
        (0.66, -60.0, -25.0, 1.3),
        (0.83, 0.0, 25.0, 0.40),
        (1.0, 60.0, -20.0, 1.4),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_pendulum_gravity_assist(b, speed=1.0, dist_s=1.0):
    """High pendulum sweep diving into maximum speed pass at bottom center."""
    wps = [
        (0.0, -95.0, 55.0, 2.2),
        (0.30, -40.0, 5.0, 0.9),
        (0.50, 0.0, -40.0, 0.28),
        (0.70, 40.0, 5.0, 0.9),
        (1.0, 95.0, 55.0, 2.2),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_bullet_time_zigzag_snap(b, speed=1.0, dist_s=1.0):
    """Action staccato rapid zigzag whips across angles."""
    wps = [
        (0.0, 80.0, 25.0, 2.0),
        (0.25, -75.0, -25.0, 0.35),
        (0.50, 75.0, 35.0, 1.3),
        (0.75, -80.0, 0.0, 0.45),
        (1.0, 0.0, -10.0, 2.4),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_subsurface_to_stratosphere(b, speed=1.0, dist_s=1.0):
    """Extreme low floor perspective blasting straight up into high sky panorama."""
    wps = [
        (0.0, -35.0, -70.0, 0.40),
        (0.30, 0.0, -30.0, 0.55),
        (0.60, 35.0, 25.0, 1.4),
        (1.0, 60.0, 80.0, 2.8),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_snorricam_kinetic_frenzy(b, speed=1.0, dist_s=1.0):
    """Aggressive subject-locked kinetic rig with oscillatory depth/angle frenzies."""
    wps = [
        (0.0, -35.0, 15.0, 0.32),
        (0.25, 40.0, -20.0, 0.65),
        (0.50, -45.0, 25.0, 0.28),
        (0.75, 30.0, -15.0, 0.60),
        (1.0, -20.0, 10.0, 0.35),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_michael_bay_low_360_hero(b, speed=1.0, dist_s=1.0):
    """Low-angle upward-tilted 360 hero shot sweep."""
    wps = [
        (0.0, -180.0, -40.0, 0.7),
        (0.25, -90.0, -35.0, 1.3),
        (0.50, 0.0, -45.0, 0.5),
        (0.75, 90.0, -35.0, 1.2),
        (1.0, 180.0, -40.0, 0.7),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_crown_skim_apex_flyover(b, speed=1.0, dist_s=1.0):
    """Flyover skimming directly over the crown of the head from front to back."""
    wps = [
        (0.0, 0.0, -25.0, 2.2),
        (0.35, 0.0, 30.0, 0.8),
        (0.50, 0.0, 85.0, 0.32),
        (0.65, 180.0, 30.0, 0.8),
        (1.0, 180.0, -25.0, 2.2),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)

def traj_tornado_vortex_acceleration(b, speed=1.0, dist_s=1.0):
    """Inward exponential spiral accelerating into an extreme close-up."""
    wps = [
        (0.0, -180.0, 65.0, 2.7),
        (0.35, -60.0, 40.0, 1.8),
        (0.60, 60.0, 15.0, 1.0),
        (0.80, 170.0, -5.0, 0.5),
        (0.92, -90.0, -15.0, 0.32),
        (1.0, 0.0, 0.0, 0.22),
    ]
    return _build_keyframes_from_waypoints(wps, b, speed, dist_s)


TRAJECTORY_REGISTRY = {
    "01_fpv_drone_dive_and_swoop": traj_fpv_drone_dive_and_swoop,
    "02_spiral_ascending_vortex": traj_spiral_ascending_vortex,
    "03_spiral_descending_plunge": traj_spiral_descending_plunge,
    "04_face_punch_180_whip_out": traj_face_punch_180_whip_out,
    "05_full_360_speed_orbit": traj_full_360_speed_orbit,
    "06_double_720_hyper_orbit": traj_double_720_hyper_orbit,
    "07_fpv_slingshot_power_loop": traj_fpv_slingshot_power_loop,
    "08_dolly_zoom_crash_orbit": traj_dolly_zoom_crash_orbit,
    "09_gods_eye_drone_drop": traj_gods_eye_drone_drop,
    "10_fpv_knife_edge_slalom": traj_fpv_knife_edge_slalom,
    "11_figure_8_infinity_rollercoaster": traj_figure_8_infinity_rollercoaster,
    "12_pendulum_gravity_assist": traj_pendulum_gravity_assist,
    "13_bullet_time_zigzag_snap": traj_bullet_time_zigzag_snap,
    "14_subsurface_to_stratosphere": traj_subsurface_to_stratosphere,
    "15_snorricam_kinetic_frenzy": traj_snorricam_kinetic_frenzy,
    "16_michael_bay_low_360_hero": traj_michael_bay_low_360_hero,
    "17_crown_skim_apex_flyover": traj_crown_skim_apex_flyover,
    "18_tornado_vortex_acceleration": traj_tornado_vortex_acceleration,
}

TRAJECTORY_NAMES = list(TRAJECTORY_REGISTRY.keys())


def _select_extreme_trajectory(trajectory_mode: str, selected_trajectory: str, allow_repeat: bool) -> str:
    """
    Selects the next trajectory based on mode and allow_repeat flag.
    When allow_repeat is False, uses a persistent deck without replacement until all 18 are used.
    """
    if trajectory_mode == "manual_select":
        return selected_trajectory if selected_trajectory in TRAJECTORY_REGISTRY else TRAJECTORY_NAMES[0]
    
    state = {}
    try:
        if os.path.exists(_STATE_FILE):
            with open(_STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
    except Exception:
        state = {}

    last_name = state.get("last_name", "")
    deck = state.get("deck", [])
    cycle_idx = state.get("cycle_index", 0)

    if not allow_repeat:
        # Non-repeating deck shuffle: every consecutive run is unique until all 18 are exhausted
        valid_deck = [name for name in deck if name in TRAJECTORY_NAMES]
        if not valid_deck:
            valid_deck = list(TRAJECTORY_NAMES)
            random.shuffle(valid_deck)
            # Avoid repeating the immediate previous name across deck resets
            if len(valid_deck) > 1 and valid_deck[0] == last_name:
                valid_deck[0], valid_deck[-1] = valid_deck[-1], valid_deck[0]
        
        chosen_name = valid_deck.pop(0)
        state["deck"] = valid_deck
        state["last_name"] = chosen_name
    else:
        # Repetition allowed
        if trajectory_mode == "random_cycle":
            chosen_name = TRAJECTORY_NAMES[cycle_idx % len(TRAJECTORY_NAMES)]
        else:  # random_shuffle
            chosen_name = random.choice(TRAJECTORY_NAMES)
        state["last_name"] = chosen_name

    state["cycle_index"] = cycle_idx + 1

    try:
        with open(_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f)
    except Exception:
        pass

    return chosen_name


# ==============================================================================
# ComfyUI Node Class: CrossViewWarpRANDOMextreme
# ==============================================================================

class CrossViewWarpRANDOMextreme(CrossViewWarp):
    @classmethod
    def INPUT_TYPES(cls):
        import copy
        inputs = copy.deepcopy(CrossViewWarp.INPUT_TYPES())
        
        req = inputs.get("required", {})
        opt = inputs.get("optional", {})
        
        # Modify default values for extreme experience
        if "azimuth" in req: req["azimuth"][1]["default"] = 0.0
        if "elevation" in req: req["elevation"][1]["default"] = 0.0
        if "distance" in req: req["distance"][1]["default"] = 1.0
        if "hfov" in req: req["hfov"][1]["default"] = 55.0
        if "head_bias" in req: req["head_bias"][1]["default"] = 0.0
        if "depth_ratio" in req: req["depth_ratio"][1]["default"] = 6.0
        if "smooth_depth" in req: req["smooth_depth"][1]["default"] = False
        if "invert_depth" in req: req["invert_depth"][1]["default"] = False
        
        if "roll_lock" in opt: opt["roll_lock"][1]["default"] = True
        if "pivot_override" in opt: opt["pivot_override"][1]["default"] = True
        if "pivot_x" in opt: opt["pivot_x"][1]["default"] = 0.0
        if "pivot_y" in opt: opt["pivot_y"][1]["default"] = 0.0
        if "pivot_z" in opt: opt["pivot_z"][1]["default"] = 1.05
        if "use_keyframes" in opt: opt["use_keyframes"][1]["default"] = True
        if "frame_count" in opt: opt["frame_count"][1]["default"] = 0
        if "keyframes" in opt: opt["keyframes"][1]["default"] = ""
        if "interp_motion" in opt: opt["interp_motion"][1]["default"] = "ease_in_out"
        if "interpolation" in opt: opt["interpolation"][1]["default"] = "smooth"
        
        # Add extreme control widgets
        req["trajectory_mode"] = (["random_cycle", "random_shuffle", "manual_select"], {
            "default": "random_cycle",
            "tooltip": "random_cycle: Cycles through extreme moves.\n"
                       "random_shuffle: Picks extreme moves randomly.\n"
                       "manual_select: Uses the trajectory chosen in 'selected_trajectory'."
        })
        
        req["selected_trajectory"] = (TRAJECTORY_NAMES, {
            "default": TRAJECTORY_NAMES[0],
            "tooltip": "Trajectory used when trajectory_mode is 'manual_select'."
        })

        req["allow_repeat"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "Si está desactivado (False), las cámaras consecutivas siempre son distintas sin repetirse hasta haber usado todas las 18 disponibles; luego se reinicia la baraja. Si está activado (True), las cámaras se pueden repetir libremente."
        })
        
        opt["speed_multiplier"] = ("FLOAT", {
            "default": 1.0,
            "min": 0.2,
            "max": 4.0,
            "step": 0.05,
            "tooltip": "Multiplier for angular velocity and rotation speed (1.0 = normal extreme speed, 2.0 = double speed)."
        })
        
        opt["distance_scale"] = ("FLOAT", {
            "default": 1.0,
            "min": 0.5,
            "max": 2.5,
            "step": 0.05,
            "tooltip": "Multiplier for zoom depth extremes (zooms closer into face or pulls further out)."
        })

        opt["audio"] = ("AUDIO", {
            "tooltip": "Optional input audio to spatialize in 3D Holophonics (Hugo Zuccarelli theory) matching this camera trajectory."
        })
        opt["proximity_boost_db"] = ("FLOAT", {
            "default": 4.0,
            "min": 0.0,
            "max": 12.0,
            "step": 0.5,
            "tooltip": "Zuccarelli near-field bass proximity boost (dB) when camera skims close to subject."
        })
        opt["holophonic_coherence"] = ("FLOAT", {
            "default": 0.15,
            "min": 0.0,
            "max": 0.5,
            "step": 0.01,
            "tooltip": "Zuccarelli acoustic reference-wave holographic interferometry coherence."
        })
        opt["fps"] = ("FLOAT", {
            "default": 30.0,
            "min": 1.0,
            "max": 120.0,
            "step": 0.01,
            "tooltip": "Frame rate for audio-video time synchronization."
        })
        
        return inputs

    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("warp", "orbit_view", "holophonic_audio", "keyframes_json")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Always re-evaluate on every queue run
        return float("nan")

    def build(self, frames, depth, azimuth, elevation, distance, hfov, head_bias, depth_ratio, smooth_depth, invert_depth,
              trajectory_mode="random_cycle", selected_trajectory=TRAJECTORY_NAMES[0], allow_repeat=False,
              roll_lock=True, pivot_override=True, pivot_x=0.0, pivot_y=0.0, pivot_z=1.05,
              use_keyframes=True, frame_count=0, keyframes="", interp_motion="ease_in_out",
              interpolation="smooth", speed_multiplier=1.0, distance_scale=1.0,
              audio=None, proximity_boost_db=4.0, holophonic_coherence=0.15, fps=30.0):
        
        # Free dangling VRAM and reset PyTorch caching allocator before starting a new batch
        import gc
        gc.collect()
        try:
            import comfy.model_management
            comfy.model_management.soft_empty_cache()
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Determine number of frames B
        if isinstance(frames, torch.Tensor):
            B = frames.shape[0]
            # Handle spatial resolution mismatch between frames and depth maps
            if isinstance(depth, torch.Tensor):
                if frames.shape[1:3] != depth.shape[1:3]:
                    print(f"[CrossViewWarpRANDOMextreme] Resizing depth map from {depth.shape[1:3]} to {frames.shape[1:3]}")
                    depth_p = depth.permute(0, 3, 1, 2)
                    depth_resized = F.interpolate(
                        depth_p,
                        size=(frames.shape[1], frames.shape[2]),
                        mode="bilinear",
                        align_corners=False
                    )
                    depth = depth_resized.permute(0, 2, 3, 1)
        else:
            B = len(frames)

        if B < 2:
            B = max(2, frame_count if frame_count > 0 else 24)

        # Detect fresh render: deck was empty (about to be refilled) before this call
        try:
            with open(_STATE_FILE, "r", encoding="utf-8") as _sf:
                _pre = json.load(_sf)
            _pre_deck = [n for n in _pre.get("deck", []) if n in TRAJECTORY_NAMES]
            _fresh_render = len(_pre_deck) == 0
        except Exception:
            _fresh_render = True

        # Decide which trajectory to use using allow_repeat & mode logic
        chosen_name = _select_extreme_trajectory(trajectory_mode, selected_trajectory, allow_repeat)

        # Write to sync file so CrossViewHolophonicSpatializer uses the same trajectory
        if _fresh_render:
            _clear_trajectory_sync()
        _write_trajectory_sync(chosen_name, kf_list if 'kf_list' in dir() else [])

        # Generate the extreme keyframes
        traj_fn = TRAJECTORY_REGISTRY.get(chosen_name, TRAJECTORY_REGISTRY[TRAJECTORY_NAMES[0]])
        kf_list = traj_fn(B, speed=speed_multiplier, dist_s=distance_scale)
        generated_keyframes_json = json.dumps(kf_list)

        # Update sync file with actual keyframes now that kf_list is computed
        _write_trajectory_sync.__module__  # touch to avoid lint warning
        try:
            with open(_SYNC_FILE, "r", encoding="utf-8") as _sf:
                _sd = json.load(_sf)
            if _sd["batches"]:
                _sd["batches"][-1]["keyframes"] = kf_list  # update last entry with real kf
            with open(_SYNC_FILE, "w", encoding="utf-8") as _sf:
                json.dump(_sd, _sf)
        except Exception:
            pass
        
        print(f"[CrossViewWarpRANDOMextreme] Mode: {trajectory_mode} (allow_repeat={allow_repeat}) | Trajectory [{chosen_name}]: {generated_keyframes_json}")

        # Always enable keyframes and use smooth Catmull-Rom interpolation for extreme moves
        warp_res = super().build(
            frames=frames,
            depth=depth,
            azimuth=azimuth,
            elevation=elevation,
            distance=distance,
            hfov=hfov,
            head_bias=head_bias,
            depth_ratio=depth_ratio,
            smooth_depth=smooth_depth,
            invert_depth=invert_depth,
            roll_lock=roll_lock,
            pivot_override=pivot_override,
            pivot_x=pivot_x,
            pivot_y=pivot_y,
            pivot_z=pivot_z,
            use_keyframes=True,
            frame_count=B,
            keyframes=generated_keyframes_json,
            interp_motion=interp_motion,
            interpolation=interpolation
        )
        warp_t, orbit_t = warp_res

        # Spatialize audio using Hugo Zuccarelli Holophonics 3D engine if audio provided
        holophonic_audio = None
        if audio is not None and isinstance(audio, Mapping) and spatialize_holophonic_audio is not None and _parse_keyframes is not None:
            try:
                parsed = _parse_keyframes(generated_keyframes_json, B)
                path_dict = _prepare_path(parsed)
                wav_in = audio.get("waveform")
                sr_in = int(audio.get("sample_rate", 44100))
                import importlib
                try:
                    import holophonic_dsp as _hd
                    _hd = importlib.reload(_hd)
                    _spat_fn = _hd.spatialize_holophonic_audio
                except Exception:
                    _spat_fn = spatialize_holophonic_audio

                holo_wav = _spat_fn(
                    wav_in,
                    sr_in,
                    fps=fps,
                    total_frames=B,
                    path_dict=path_dict,
                    interp_motion=interp_motion,
                    smooth=(interpolation == "smooth"),
                    proximity_boost_db=proximity_boost_db,
                    holophonic_coherence=holophonic_coherence,
                    sample_path_fn=_sample_path
                )
                holophonic_audio = {"waveform": holo_wav, "sample_rate": sr_in}
                print(f"[CrossViewWarpRANDOMextreme] Hugo Zuccarelli Holophonic 3D audio generated successfully! (SR: {sr_in}Hz, {holo_wav.shape[-1]} samples)")
            except Exception as e:
                print(f"[CrossViewWarpRANDOMextreme] Warning: failed to spatialize audio ({e}), passing None.")
                holophonic_audio = None
        elif audio is not None and isinstance(audio, Mapping):
            try:
                wav_fb = audio.get("waveform")
                sr_fb = int(audio.get("sample_rate", 44100))
                holophonic_audio = {"waveform": wav_fb, "sample_rate": sr_fb} if wav_fb is not None else None
            except Exception:
                holophonic_audio = None

        return (warp_t, orbit_t, holophonic_audio, generated_keyframes_json)


class CrossViewHolophonicSpatializer:
    """Dedicated Hugo Zuccarelli Holophonics 3D Binaural Spatializer.

    Takes any input audio and spatializes it in full 3D VR binaural space
    according to camera trajectory or custom JSON keyframes. Ideal for
    standalone audio processing or fast Video Bypass rendering.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {
                    "tooltip": "Source audio to spatialize in 3D Holophonics."
                }),
                "trajectory_mode": (["random_cycle", "random_shuffle", "manual_select"], {
                    "default": "random_cycle",
                    "tooltip": "Trajectory generation mode."
                }),
                "selected_trajectory": (TRAJECTORY_NAMES, {
                    "default": TRAJECTORY_NAMES[0],
                    "tooltip": "Trajectory used in manual_select mode."
                }),
                "speed_multiplier": ("FLOAT", {
                    "default": 1.0, "min": 0.2, "max": 4.0, "step": 0.05,
                    "tooltip": "Camera angular velocity multiplier."
                }),
                "distance_scale": ("FLOAT", {
                    "default": 1.0, "min": 0.5, "max": 2.5, "step": 0.05,
                    "tooltip": "Distance / zoom scale factor."
                }),
                "interp_motion": (["linear", "ease_in_out", "ease_in", "ease_out"], {
                    "default": "ease_in_out",
                    "tooltip": "Easing curve between keyframes."
                }),
                "interpolation": (["linear", "smooth"], {
                    "default": "smooth",
                    "tooltip": "Catmull-Rom spline (smooth) or linear path."
                }),
                "frame_count": ("INT", {
                    "default": 177, "min": 2, "max": 100000, "step": 1,
                    "tooltip": "Duration in video frames for trajectory timing."
                }),
                "fps": ("FLOAT", {
                    "default": 30.0, "min": 1.0, "max": 120.0, "step": 0.01,
                    "tooltip": "Video frame rate."
                }),
            },
            "optional": {
                "overlap": ("INT", {
                    "default": 22, "min": 0, "max": 1000, "step": 1,
                    "tooltip": "Overlap frames between batches, matching VHS_BatchManager (default: 22)."
                }),
                "custom_keyframes_json": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Optional custom JSON keyframes. If non-empty, overrides trajectory_mode."
                }),
                "proximity_boost_db": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 12.0, "step": 0.5,
                    "tooltip": "Zuccarelli near-field bass proximity boost (dB)."
                }),
                "holophonic_coherence": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 0.5, "step": 0.01,
                    "tooltip": "Zuccarelli acoustic reference wave interference coherence."
                }),
                "allow_repeat": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Allow repetition in random modes."
                }),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("holophonic_audio", "keyframes_json", "trajectory_name")
    FUNCTION = "spatialize"
    CATEGORY = "CrossView/Audio"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def spatialize(self, audio, trajectory_mode, selected_trajectory, speed_multiplier,
                   distance_scale, interp_motion, interpolation, frame_count, fps,
                   overlap=22, custom_keyframes_json="", proximity_boost_db=4.0,
                   holophonic_coherence=0.15, allow_repeat=False):
        
        has_valid_audio = False
        wav_in = None
        sr_in = 44100
        if audio is not None and isinstance(audio, Mapping):
            try:
                cand_wav = audio.get("waveform")
                cand_sr = audio.get("sample_rate", 44100)
                if cand_wav is not None:
                    if torch.is_tensor(cand_wav) and cand_wav.numel() > 0:
                        wav_in = cand_wav
                        sr_in = int(cand_sr)
                        has_valid_audio = True
                    elif isinstance(cand_wav, (list, np.ndarray)) and len(cand_wav) > 0:
                        wav_in = cand_wav
                        sr_in = int(cand_sr)
                        has_valid_audio = True
            except Exception as e:
                print(f"[CrossViewHolophonicSpatializer] Source video contains no audio stream ({e}). Generating synchronized silent stereo audio.")
                has_valid_audio = False

        if not has_valid_audio:
            B = max(2, int(frame_count))
            is_custom = bool(custom_keyframes_json and custom_keyframes_json.strip().startswith("["))
            if is_custom:
                generated_keyframes_json = custom_keyframes_json.strip()
                chosen_name = "custom_keyframes"
            else:
                chosen_name = _select_extreme_trajectory(trajectory_mode, selected_trajectory, allow_repeat)
                traj_fn = TRAJECTORY_REGISTRY.get(chosen_name, TRAJECTORY_REGISTRY[TRAJECTORY_NAMES[0]])
                kf_list = traj_fn(B, speed=speed_multiplier, dist_s=distance_scale)
                generated_keyframes_json = json.dumps(kf_list)

            fps_val = max(1.0, float(fps))
            total_samples = max(int(round(float(B) / fps_val * sr_in)), sr_in)
            holo_wav = torch.zeros((1, 2, total_samples), dtype=torch.float32)
            audio_out = {"waveform": holo_wav, "sample_rate": sr_in}
            print(f"[CrossViewHolophonicSpatializer] Silent 3D audio generated (no input audio track): {chosen_name} | {total_samples} samples @ {sr_in}Hz")
            return (audio_out, generated_keyframes_json, chosen_name)

        # Standard processing when valid audio exists — normalize at the very start
        if isinstance(wav_in, torch.Tensor):
            total_samples = wav_in.shape[-1]
            if wav_in.dim() == 3:
                mono_np = wav_in.squeeze(0).mean(dim=0).detach().cpu().numpy().astype(np.float32)
            elif wav_in.dim() == 2 and wav_in.shape[0] > 1:
                mono_np = wav_in.mean(dim=0).detach().cpu().numpy().astype(np.float32)
            elif wav_in.dim() == 2:
                mono_np = wav_in[0].detach().cpu().numpy().astype(np.float32)
            else:
                mono_np = wav_in.detach().cpu().numpy().astype(np.float32)
        else:
            mono_np = np.asarray(wav_in, dtype=np.float32).ravel()
            total_samples = len(mono_np)

        B = max(2, int(frame_count))

        # The camera trajectory is defined over this exact video window. Do not
        # let a longer source track create extra trajectory cycles or a longer WAV.
        target_samples = max(1, int(round(float(B) / max(1.0, float(fps)) * sr_in)))
        if mono_np.shape[-1] > target_samples:
            mono_np = mono_np[:target_samples]
        elif mono_np.shape[-1] < target_samples:
            mono_np = np.pad(mono_np, (0, target_samples - mono_np.shape[-1]))
        total_samples = target_samples
        mono_np = _normalize_audio_waveform(mono_np, target_peak=0.95, target_rms=0.20)
        wav_in = torch.from_numpy(mono_np).unsqueeze(0).unsqueeze(0)

        ov = max(0, min(int(overlap), B - 1))
        step_frames = B - ov

        fpb_samples = int(round(B / fps * sr_in))
        step_samples = int(round(step_frames / fps * sr_in))
        overlap_samples = fpb_samples - step_samples

        # Load sync_batches from audio_trajectory_sync.json BEFORE checking is_multibatch
        # so multibatch uses sync_batches even when custom_keyframes_json has data.
        sync_batches = []
        try:
            if os.path.exists(_SYNC_FILE):
                with open(_SYNC_FILE, "r", encoding="utf-8") as _sf:
                    _sd = json.load(_sf)
                sync_batches = _sd.get("batches", []) if isinstance(_sd, dict) else []
        except Exception:
            sync_batches = []

        has_sync_batches = len(sync_batches) > 0
        is_custom = bool(custom_keyframes_json and custom_keyframes_json.strip().startswith("["))
        is_multibatch = (total_samples > fpb_samples + 100) and (
            has_sync_batches or ((not is_custom) and (trajectory_mode != "manual_select"))
        )

        import importlib
        try:
            import holophonic_dsp as _hd
            _hd = importlib.reload(_hd)
            _spat_fn = _hd.spatialize_holophonic_audio
        except Exception:
            _spat_fn = spatialize_holophonic_audio

        if is_multibatch:
            if sync_batches:
                print(f"[CrossViewHolophonicSpatializer] Sync file found: {len(sync_batches)} visual-batch trajectories -> perfect A/V sync")
            else:
                print(f"[CrossViewHolophonicSpatializer] No sync file — using independent random trajectories")

            out_master = np.zeros((2, total_samples), dtype=np.float32)
            cur_sample = 0
            b_idx = 0
            chosen_names = []

            # Cosine equal-power crossfade weights
            if overlap_samples > 0:
                ramp = np.linspace(0, np.pi / 2.0, overlap_samples, dtype=np.float32)
                w_in = np.sin(ramp)[None, :]
                w_out = np.cos(ramp)[None, :]

            while cur_sample < total_samples:
                end_sample = min(cur_sample + fpb_samples, total_samples)
                chunk = mono_np[cur_sample:end_sample]
                actual_len = len(chunk)

                # --- Trajectory selection: sync file takes priority ---
                if b_idx < len(sync_batches):
                    # Use exact trajectory the warp node used for this visual batch
                    entry = sync_batches[b_idx]
                    batch_traj_name = entry["name"]
                    raw_kf = entry.get("keyframes")
                    if raw_kf:
                        kf_list = raw_kf
                    else:
                        traj_fn = TRAJECTORY_REGISTRY.get(batch_traj_name, TRAJECTORY_REGISTRY[TRAJECTORY_NAMES[0]])
                        kf_list = traj_fn(B, speed=speed_multiplier, dist_s=distance_scale)
                elif is_custom:
                    batch_traj_name = "custom_keyframes"
                    kf_list = json.loads(custom_keyframes_json.strip())
                else:
                    # Audio is longer than video — pick randomly WITHOUT touching the deck
                    batch_traj_name = random.choice(TRAJECTORY_NAMES)
                    traj_fn = TRAJECTORY_REGISTRY.get(batch_traj_name, TRAJECTORY_REGISTRY[TRAJECTORY_NAMES[0]])
                    kf_list = traj_fn(B, speed=speed_multiplier, dist_s=distance_scale)

                chosen_names.append(batch_traj_name)
                parsed   = _parse_keyframes(json.dumps(kf_list), B)
                path_dict = _prepare_path(parsed)

                chunk_torch = torch.from_numpy(chunk).unsqueeze(0).unsqueeze(0)
                res_b = _spat_fn(
                    chunk_torch,
                    sr_in,
                    fps=fps,
                    total_frames=B,
                    path_dict=path_dict,
                    interp_motion=interp_motion,
                    smooth=(interpolation == "smooth"),
                    proximity_boost_db=proximity_boost_db,
                    holophonic_coherence=holophonic_coherence,
                    sample_path_fn=_sample_path
                ).squeeze(0).cpu().numpy()  # [2, actual_len]

                # NaN guard per batch
                bad = ~np.isfinite(res_b)
                if bad.any():
                    print(f"[CrossViewHolophonicSpatializer] WARNING batch {b_idx} [{batch_traj_name}]: {int(bad.sum())} NaN/Inf -> zeroed")
                    res_b = np.where(bad, 0.0, res_b).astype(np.float32)

                if b_idx == 0:
                    out_master[:, :actual_len] = res_b
                else:
                    ov_len = min(overlap_samples, actual_len)
                    out_master[:, cur_sample:cur_sample + ov_len] = (
                        out_master[:, cur_sample:cur_sample + ov_len] * w_out[:, :ov_len] +
                        res_b[:, :ov_len] * w_in[:, :ov_len]
                    )
                    if actual_len > ov_len:
                        out_master[:, cur_sample + ov_len:cur_sample + actual_len] = res_b[:, ov_len:]

                cur_sample += step_samples
                b_idx += 1
                if end_sample >= total_samples:
                    break

            holo_wav = torch.from_numpy(out_master).unsqueeze(0)  # [1, 2, total_samples]
            chosen_name = f"MetaBatch_{b_idx}batches_" + "_".join([n[:2] for n in chosen_names[:5]])
            generated_keyframes_json = json.dumps({"batches": chosen_names, "count": b_idx, "frames_per_batch": B, "overlap": ov})
            print(f"[CrossViewHolophonicSpatializer] MetaBatch Processed {b_idx} batches ({B}f/ov{ov}): {chosen_names}")
        else:
            # Single batch (or manual_select / custom keyframes)
            if is_custom:
                generated_keyframes_json = custom_keyframes_json.strip()
                chosen_name = "custom_keyframes"
            else:
                chosen_name = _select_extreme_trajectory(trajectory_mode, selected_trajectory, allow_repeat)
                traj_fn = TRAJECTORY_REGISTRY.get(chosen_name, TRAJECTORY_REGISTRY[TRAJECTORY_NAMES[0]])
                kf_list = traj_fn(B, speed=speed_multiplier, dist_s=distance_scale)
                generated_keyframes_json = json.dumps(kf_list)

            parsed = _parse_keyframes(generated_keyframes_json, B)
            path_dict = _prepare_path(parsed)

            holo_wav = _spat_fn(
                wav_in,
                sr_in,
                fps=fps,
                total_frames=B,
                path_dict=path_dict,
                interp_motion=interp_motion,
                smooth=(interpolation == "smooth"),
                proximity_boost_db=proximity_boost_db,
                holophonic_coherence=holophonic_coherence,
                sample_path_fn=_sample_path
            )

        # --- NaN/Inf sanitization (prevents ffmpeg AAC encoder crash) ---
        if torch.is_tensor(holo_wav):
            bad_mask = ~torch.isfinite(holo_wav)
            if bad_mask.any():
                n_bad = int(bad_mask.sum().item())
                print(f"[CrossViewHolophonicSpatializer] WARNING: {n_bad} NaN/Inf samples detected — replacing with zeros.")
                holo_wav = holo_wav.clone()
                holo_wav[bad_mask] = 0.0
            peak = holo_wav.abs().max()
            if peak > 1.0:
                holo_wav = holo_wav / peak * 0.98

        audio_out = {"waveform": holo_wav, "sample_rate": sr_in}
        print(f"[CrossViewHolophonicSpatializer] Generated 3D Holophonic Audio: {chosen_name} | {holo_wav.shape[-1]} samples @ {sr_in}Hz")

        # Save direct WAV file to ComfyUI output folder
        try:
            import scipy.io.wavfile as wavfile
            try:
                import folder_paths
                out_dir = folder_paths.get_output_directory()
            except Exception:
                pass
            os.makedirs(out_dir, exist_ok=True)
            wav_path = os.path.join(out_dir, "SOLO_AUDIO_3D_Holophonic.wav")
            w_np = holo_wav.squeeze(0).cpu().numpy().T
            max_v = np.max(np.abs(w_np))
            if max_v > 1.0:
                w_np = w_np / max_v * 0.98
            wavfile.write(wav_path, int(sr_in), (w_np * 32767.0).astype(np.int16))
            print(f"[CrossViewHolophonicSpatializer] Successfully saved direct WAV: {wav_path}")
        except Exception as err:
            print(f"[CrossViewHolophonicSpatializer] Error saving direct WAV: {err}")

        return (audio_out, generated_keyframes_json, chosen_name)


class FastGroupsBypasserFallback:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {},
            "optional": {
                "opt_connection": ("*",),
            }
        }
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("OPT_CONNECTION",)
    FUNCTION = "noop"
    CATEGORY = "rgthree"

    def noop(self, **kwargs):
        return (None,)


NODE_CLASS_MAPPINGS = {
    "CrossViewWarpRANDOMextreme": CrossViewWarpRANDOMextreme,
    "CrossViewHolophonicSpatializer": CrossViewHolophonicSpatializer,
    "Fast Groups Bypasser (rgthree)": FastGroupsBypasserFallback,
    "Fast Groups Muter (rgthree)": FastGroupsBypasserFallback,
    "Bypasser (rgthree)": FastGroupsBypasserFallback,
    "Muter (rgthree)": FastGroupsBypasserFallback,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CrossViewWarpRANDOMextreme": "CrossView Warp RANDOM EXTREME 🚀",
    "CrossViewHolophonicSpatializer": "CrossView Holophonic 3D Spatializer 🎧",
    "Fast Groups Bypasser (rgthree)": "Fast Groups Bypasser (rgthree)",
    "Fast Groups Muter (rgthree)": "Fast Groups Muter (rgthree)",
    "Bypasser (rgthree)": "Bypasser (rgthree)",
    "Muter (rgthree)": "Muter (rgthree)",
}
