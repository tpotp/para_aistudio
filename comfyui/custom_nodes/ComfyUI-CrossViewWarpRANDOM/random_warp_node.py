import os
import sys
import json
import random
import torch
import torch.nn.functional as F

# Add adjacent folder to sys.path so we can import CrossViewWarp
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
target_dir = os.path.join(parent_dir, "ComfyUI-CrossViewWarp")
if target_dir not in sys.path:
    sys.path.insert(0, target_dir)

candidate_paths = [
    os.path.join(parent_dir, "ComfyUI-CrossViewWarp"),
    os.path.join(parent_dir, "ComfyUI-CrossViewWrap"),
]
for p in candidate_paths:
    norm_p = os.path.abspath(p)
    if os.path.exists(norm_p) and norm_p not in sys.path:
        sys.path.insert(0, norm_p)

try:
    from crossview_warp_node import CrossViewWarp
except ImportError:
    class CrossViewWarp:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}, "optional": {}}
        def build(self, *args, **kwargs):
            raise ImportError("Could not import CrossViewWarp from ComfyUI-CrossViewWarp.")

_DIR = os.path.dirname(__file__)
_STATE_FILE = os.path.join(_DIR, "random_warp_state.json")

def _clamp(val, min_v, max_v):
    return max(min_v, min(max_v, val))

def _build_keyframes_from_waypoints(waypoints, total_frames):
    """
    Given a list of waypoints [(t_rel, az, el, dist), ...],
    where t_rel is in [0.0, 1.0], maps them to 1-based frames [1..total_frames].
    Ensures:
      - Frame 1 is first, frame total_frames is last.
      - Strictly ascending frames with no duplicate frame numbers.
      - Safe mathematical bounds.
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
        cur_az = float(az)
        cur_el = float(_clamp(el, -88.0, 88.0))
        cur_dist = float(_clamp(dist, 0.2, 3.0))
        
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

def _get_next_index(num_trajectories: int, allow_repeat: bool) -> int:
    state = {}
    try:
        if os.path.exists(_STATE_FILE):
            with open(_STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
    except Exception:
        state = {}

    last_idx = state.get("last_index", -1)
    deck = state.get("deck", [])
    cycle_idx = state.get("cycle_index", 0)

    if not allow_repeat:
        # Non-repeating deck shuffle: each consecutive run is distinct until all are exhausted
        valid_deck = [i for i in deck if isinstance(i, int) and 0 <= i < num_trajectories]
        if not valid_deck:
            valid_deck = list(range(num_trajectories))
            random.shuffle(valid_deck)
            # Prevent repeating the last item of the previous deck if possible
            if len(valid_deck) > 1 and valid_deck[0] == last_idx:
                valid_deck[0], valid_deck[-1] = valid_deck[-1], valid_deck[0]
        
        selected_idx = valid_deck.pop(0)
        state["deck"] = valid_deck
        state["last_index"] = selected_idx
    else:
        # Allow repetition: random pick
        selected_idx = random.randint(0, num_trajectories - 1)
        state["last_index"] = selected_idx

    state["cycle_index"] = cycle_idx + 1

    try:
        with open(_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f)
    except Exception:
        pass

    return selected_idx

class CrossViewWarpRANDOM(CrossViewWarp):
    @classmethod
    def INPUT_TYPES(cls):
        import copy
        inputs = copy.deepcopy(CrossViewWarp.INPUT_TYPES())
        
        req = inputs.get("required", {})
        opt = inputs.get("optional", {})
        
        if "azimuth" in req: req["azimuth"][1]["default"] = 0.0
        if "elevation" in req: req["elevation"][1]["default"] = 0.0
        if "distance" in req: req["distance"][1]["default"] = 1.75
        if "hfov" in req: req["hfov"][1]["default"] = 50.0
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
        if "keyframes" in opt: opt["keyframes"][1]["default"] = "[{\"f\":1,\"az\":5,\"el\":-5,\"dist\":0.2},{\"f\":50,\"az\":-35,\"el\":0,\"dist\":0.5},{\"f\":100,\"az\":-20,\"el\":20,\"dist\":1.6},{\"f\":124,\"az\":35,\"el\":25,\"dist\":1.75}]"
        if "interp_motion" in opt: opt["interp_motion"][1]["default"] = "linear"
        if "interpolation" in opt: opt["interpolation"][1]["default"] = "smooth"
        
        # Selector for allowing repetition
        req["allow_repeat"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "Si está desactivado (False), las cámaras consecutivas siempre son distintas sin repetirse hasta que se hayan ocupado todas; luego se reinicia la baraja. Si está activado (True), las cámaras se pueden repetir libremente."
        })
        
        return inputs

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Force re-evaluation every time
        return float("nan")

    def build(self, frames, depth, azimuth, elevation, distance, hfov, head_bias, depth_ratio, smooth_depth, invert_depth,
              allow_repeat=False,
              roll_lock=True, pivot_override=True, pivot_x=0.0, pivot_y=0.0, pivot_z=1.05,
              use_keyframes=False, frame_count=0, keyframes="", interp_motion="linear",
              interpolation="linear"):
        
        # Determine number of frames B
        if isinstance(frames, torch.Tensor):
            B = frames.shape[0]
            # Fix for operand broadcast error if depth dimensions mismatch frames
            if isinstance(depth, torch.Tensor):
                if frames.shape[1:3] != depth.shape[1:3]:
                    print(f"[CrossViewWarpRANDOM] Resizing depth map from {depth.shape[1:3]} to {frames.shape[1:3]} to match frames")
                    depth_p = depth.permute(0, 3, 1, 2)
                    depth_resized = F.interpolate(depth_p, size=(frames.shape[1], frames.shape[2]), mode='bilinear', align_corners=False)
                    depth = depth_resized.permute(0, 2, 3, 1)
        else:
            B = len(frames)

        if B < 2:
            B = max(2, frame_count if frame_count > 0 else 24)
            
        # Define cinematic trajectories with waypoints [(t, az, el, dist)]
        def bullet_time(b):
            return _build_keyframes_from_waypoints([(0.0, -45, 0, 1.0), (1.0, 45, 0, 1.0)], b)
                    
        def drone_reveal(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 45, 2.0), (1.0, 0, 0, 1.0)], b)
                    
        def spiral_dive(b):
            return _build_keyframes_from_waypoints([(0.0, -60, 30, 1.5), (0.5, 0, 10, 1.0), (1.0, 60, -10, 0.8)], b)
                    
        def low_angle_pan(b):
            return _build_keyframes_from_waypoints([(0.0, -40, -30, 1.2), (1.0, 40, -30, 1.2)], b)
                    
        def dramatic_push_in(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 0, 2.0), (1.0, 0, 0, 0.5)], b)
                    
        def pull_out_orbit(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 10, 0.5), (1.0, 45, 30, 2.0)], b)
                    
        def vertigo_effect(b):
            return _build_keyframes_from_waypoints([(0.0, 70, 40, 2.0), (0.5, 0, 10, 1.2), (1.0, -70, -20, 0.5)], b)
                    
        def matrix_dodge(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 0, 1.0), (0.33, 60, -30, 0.7), (1.0, -60, 10, 1.5)], b)
                    
        def hero_landing(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 60, 1.5), (1.0, 0, -40, 0.8)], b)
                    
        def drunk_cam(b):
            return _build_keyframes_from_waypoints([(0.0, -20, 10, 1.0), (0.25, 30, -15, 1.2), (0.5, -40, 20, 0.9), (0.75, 20, -10, 1.1), (1.0, -10, 5, 1.0)], b)
                    
        def orbital_slingshot(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 0, 1.0), (0.5, -20, 10, 1.5), (1.0, 70, -10, 0.4)], b)
                    
        def gods_eye_drop(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 80, 2.5), (0.5, 20, 45, 1.5), (1.0, 45, 15, 1.0)], b)
                    
        def face_snap_out(b):
            return _build_keyframes_from_waypoints([(0.0, 0, 0, 0.2), (0.25, 10, 10, 2.0), (1.0, 20, 15, 2.5)], b)
                    
        def drone_flyby(b):
            return _build_keyframes_from_waypoints([(0.0, -80, 20, 1.5), (0.5, 0, 5, 0.5), (1.0, 80, 20, 1.5)], b)
                    
        def full_360_orbit(b):
            return _build_keyframes_from_waypoints([(0.0, -179, 10, 1.5), (0.33, -60, 0, 1.0), (0.66, 60, 0, 1.0), (1.0, 179, 10, 1.5)], b)
                    
        def whip_pan(b):
            return _build_keyframes_from_waypoints([(0.0, -20, 0, 1.0), (0.33, -10, 0, 1.0), (0.66, 60, 0, 1.0), (1.0, 70, 0, 1.0)], b)
                    
        trajectories = [
            ("bullet_time", bullet_time),
            ("drone_reveal", drone_reveal),
            ("spiral_dive", spiral_dive),
            ("low_angle_pan", low_angle_pan),
            ("dramatic_push_in", dramatic_push_in),
            ("pull_out_orbit", pull_out_orbit),
            ("vertigo_effect", vertigo_effect),
            ("matrix_dodge", matrix_dodge),
            ("hero_landing", hero_landing),
            ("drunk_cam", drunk_cam),
            ("orbital_slingshot", orbital_slingshot),
            ("gods_eye_drop", gods_eye_drop),
            ("face_snap_out", face_snap_out),
            ("drone_flyby", drone_flyby),
            ("full_360_orbit", full_360_orbit),
            ("whip_pan", whip_pan)
        ]
        
        # Select trajectory using allow_repeat logic
        idx = _get_next_index(len(trajectories), allow_repeat)
        traj_name, selected_traj = trajectories[idx]
        kf_list = selected_traj(B)
        keyframes = json.dumps(kf_list)
        use_keyframes = True
        interp_motion = "ease_in_out"
        interpolation = "smooth"
        
        print(f"[CrossViewWarpRANDOM] Trajectory [{traj_name}] (allow_repeat={allow_repeat}): {keyframes}")
        
        return super().build(
            frames=frames, depth=depth, azimuth=azimuth, elevation=elevation, distance=distance, 
            hfov=hfov, head_bias=head_bias, depth_ratio=depth_ratio, smooth_depth=smooth_depth, invert_depth=invert_depth,
            roll_lock=roll_lock, pivot_override=pivot_override, pivot_x=pivot_x, pivot_y=pivot_y, pivot_z=pivot_z,
            use_keyframes=use_keyframes, frame_count=B, keyframes=keyframes, interp_motion=interp_motion,
            interpolation=interpolation
        )

NODE_CLASS_MAPPINGS = {"CrossViewWarpRANDOM": CrossViewWarpRANDOM}
NODE_DISPLAY_NAME_MAPPINGS = {"CrossViewWarpRANDOM": "CrossView Warp RANDOM 🎬"}
