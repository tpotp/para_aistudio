from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

from .config import SeamCarvingConfig
from .seam_carving import SeamCarvingEngine


def run_parity_against_reference(
    input_img_path: Path,
    reference_seam_carving_img_path: Path,
    strength: float = 1.65,
    axis: str = "both",
    response: str = "liquid",
) -> dict:
    src = cv2.imread(str(input_img_path))
    ref = cv2.imread(str(reference_seam_carving_img_path))
    if src is None or ref is None:
        raise FileNotFoundError("Falta imagen de entrada o imagen de referencia.")

    h, w = ref.shape[:2]
    cfg = SeamCarvingConfig(
        mode="seam_carving_gpu",
        axis=axis,
        response=response,
        strength=strength,
    )
    eng = SeamCarvingEngine(cfg)
    ours = eng.process_frame(src, out_w=w, out_h=h, audio_level=0.75)

    p_val = float(psnr(ref, ours, data_range=255))
    s_val = float(ssim(ref, ours, channel_axis=2, data_range=255))
    mae = float(np.mean(np.abs(ref.astype(np.float32) - ours.astype(np.float32))))

    return {
        "psnr_db": round(p_val, 3),
        "ssim": round(s_val, 4),
        "mae_px": round(mae, 3),
        "passed": bool(s_val >= 0.72 and p_val >= 18.0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    if args.input and args.reference:
        print(json.dumps(run_parity_against_reference(args.input, args.reference), indent=2))
    else:
        # Auto-test sintético sin referencia externa
        tmp_src = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(tmp_src, (320, 180), 75, (0, 220, 255), -1)
        eng = SeamCarvingEngine(SeamCarvingConfig())
        out = eng.process_frame(tmp_src, 1080, 1920, audio_level=0.8)
        print("Self-check OK:", out.shape, out.dtype)
