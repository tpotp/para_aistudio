# ComfyUI-CrossViewWarpRANDOMextreme 🚀🎬

An extreme cinematic and FPV drone camera movement generator for [ComfyUI-CrossViewWarp](https://github.com/cseti007/ComfyUI-CrossViewWarp).

This node replaces subtle camera orbits with high-speed, spectacular, realistic cinematography and acrobatic FPV drone trajectories designed for intense video generation workflows (such as LTX-Video 2.3 with CrossView-Warp IC-LoRA).

---

## 🎬 18 Extreme Trajectories Included

1. **`01_fpv_drone_dive_and_swoop`**: High-altitude sky dive plunging straight down to a centimeter-close ground skim, then climbing back into the sky looking back.
2. **`02_spiral_ascending_vortex`**: 360°+ rising spiral corkscrew starting from an ultra-tight low angle and soaring into a stratosphere aerial panorama.
3. **`03_spiral_descending_plunge`**: Overhead top-down aerial corkscrew drill plunging directly down into the subject's face/eyes.
4. **`04_face_punch_180_whip_out`**: Edgar Wright / Michael Bay snap - distant establishing shot, sudden crash zoom to face (0.25x distance), 180° rotation wrap around the head, and slingshot whip-out.
5. **`05_full_360_speed_orbit`**: High-speed full 360° revolution around the scene center with undulating elevation (-30° to +35°) and dynamic distance breathing.
6. **`06_double_720_hyper_orbit`**: Dual full 720° high-speed orbital revolutions with continuous centrifugal acceleration.
7. **`07_fpv_slingshot_power_loop`**: Ground-to-sky vertical inverted loop soaring over the subject's crown and racing into the horizon.
8. **`08_dolly_zoom_crash_orbit`**: Hitchcock Vertigo push-in crash zoom, lateral banking orbit sweep, and snap retreat.
9. **`09_gods_eye_drone_drop`**: 90° overhead zenith satellite view dropping like a stone to a ground-skimming worm's-eye view.
10. **`10_fpv_knife_edge_slalom`**: High-velocity diagonal slalom skimming past the subject's ear/shoulder and carving across the scene.
11. **`11_figure_8_infinity_rollercoaster`**: 3D Lissajous infinity figure-8 weaving around the subject and center point with continuous elevation shifts.
12. **`12_pendulum_gravity_assist`**: High pendulum arc swing diving into a maximum-speed bottom pass and soaring up high right.
13. **`13_bullet_time_zigzag_snap`**: Rapid action staccato zig-zag whips across multiple dramatic angles.
14. **`14_subsurface_to_stratosphere`**: Floor-level rocket launch perspective blasting straight up into high aerial panorama.
15. **`15_snorricam_kinetic_frenzy`**: Dynamic action chest-rig locked simulation with rapid angular oscillations and breathing depth.
16. **`16_michael_bay_low_360_hero`**: Ground-level upward-tilted 360° hero shot sweep orbiting the subject.
17. **`17_crown_skim_apex_flyover`**: High-speed flyover skimming directly over the top of the subject's head from front to back.
18. **`18_tornado_vortex_acceleration`**: Exponential inward spiral accelerating into an extreme close-up.

---

## ⚙️ Parameters & Features

- **`trajectory_mode`**:
  - `random_cycle`: Automatically cycles through all 18 extreme moves on every prompt queue.
  - `random_shuffle`: Randomly picks one of the 18 moves uniformly on every queue.
  - `manual_select`: Locks to the specific trajectory chosen in `selected_trajectory`.
- **`selected_trajectory`**: Dropdown of all 18 named camera moves.
- **`speed_multiplier`**: Scale angular speed and orbit rotation velocity (0.2x - 4.0x).
- **`distance_scale`**: Scale zoom extremes (closer face push-in or wider retreat).
- **`motion_easing`**: `ease_in_out`, `linear`, `ease_in`, `ease_out`.
- **`spline_interpolation`**: `smooth` (Catmull-Rom spline) or `linear`.
- **Automatic Depth Resizing**: Automatically handles spatial resolution differences between frames and depth tensors.
