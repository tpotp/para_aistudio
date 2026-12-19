from __future__ import annotations

import os
import sys
from pathlib import Path

from engine.config import BoomerangConfig, SeamCarvingConfig, ShuffleConfig
from engine.effects import probe_video_info
from engine.pipeline import render_clip_with_seam_carving
from engine.seam_carving import SeamCarvingEngine


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Uso: run.py <input.mp4> <output.mp4> <horizontal|vertical>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    variant = sys.argv[3].strip().lower()
    if variant not in {"horizontal", "vertical"}:
        raise SystemExit(f"Variante inválida: {variant}")

    info = probe_video_info(src)
    w = int(info["width"])
    h = int(info["height"])
    fps = max(1, int(round(float(info["fps"] or 30))))

    cfg = SeamCarvingConfig(
        enabled=True,
        mode=os.environ.get("FACTORY_SEAM_MODE", "seam_carving_gpu"),
        axis=os.environ.get("FACTORY_SEAM_AXIS", "both"),
        polarity=os.environ.get("FACTORY_SEAM_POLARITY", "beats"),
        response=os.environ.get("FACTORY_SEAM_RESPONSE", "liquid"),
        strength=float(os.environ.get("FACTORY_SEAM_STRENGTH", "1.65")),
        temporal_alpha=float(os.environ.get("FACTORY_SEAM_ALPHA", "0.0")),
    )
    last_bucket = -1

    def on_progress(pct: float) -> None:
        nonlocal last_bucket
        bucket = int(pct // 5) * 5
        if bucket > last_bucket or pct >= 99.9:
            last_bucket = bucket
            print(f"PROGRESS {pct:.0f}%", flush=True)

    engine = SeamCarvingEngine(cfg)
    render_clip_with_seam_carving(
        src, dst, w, h, fps, engine,
        ShuffleConfig(enabled=False), BoomerangConfig(enabled=False),
        "", "Seam Carving", "", "es", variant == "vertical",
        progress_callback=on_progress,
    )


if __name__ == "__main__":
    main()
