from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SeamCarvingConfig:
    enabled: bool = True
    mode: str = "seam_carving_gpu"  # "seam_carving_gpu" | "discrete_dp"
    axis: str = "both"              # "both" | "vert" | "horiz"
    polarity: str = "beats"         # "beats" | "silence"
    response: str = "liquid"        # "liquid" | "strobe"
    strength: float = 1.65          # 165% como preset default de Seam Carving
    proxy_width: int = 320
    temporal_alpha: float = 0.72    # Suavizado temporal para evitar jitter
    face_protect_weight: float = 4.0


@dataclass
class ShuffleConfig:
    enabled: bool = True
    neighborhood: int = 5
    normal_enabled: bool = True
    normal_chance_pct: float = 10.0
    normal_min_sec: float = 1.0
    normal_max_sec: float = 3.0


@dataclass
class BoomerangConfig:
    enabled: bool = True
    locura: float = 45.0            # 0..100 (en compilaciones, 35-55 mantiene comicidad sin fatigar)
    apply_probability: float = 0.35 # % de clips que reciben toque DJ/Boomerang


@dataclass
class OutputProfileConfig:
    long_width: int = 1920
    long_height: int = 1080
    long_fps: int = 30
    long_min_seconds: int = 180     # 3 min; 8 min o más permiten anuncios mid-roll
    long_max_seconds: int = 720     # 12 min máximo
    short_width: int = 1080
    short_height: int = 1920
    short_fps: int = 30
    short_min_seconds: int = 30
    short_max_seconds: int = 45
    short_target_seconds: int = 36  # Banda dulce retención 22-45s
    short_hard_max_seconds: int = 45
    processing_mode: str = "fast"
    tts_voice: str = "es-CL-LorenzoNeural"
    language: str = "es"
    contains_synthetic_media: bool = False
    privacy_status: str = "private" # "private" con publishAt o "public"
    long_publish_hour_utc: int = 19 # ~16:00 Chile
    short_offset_minutes: int = 120 # Short 2h después del largo
    max_uploads_per_24h: int = 2


@dataclass
class PathsConfig:
    work_dir: Path = field(default_factory=lambda: Path(os.environ.get("FACTORY_WORK_DIR", "./work")))
    state_file: Path = field(default_factory=lambda: Path(os.environ.get("FACTORY_STATE_FILE", "./work/factory_state.json")))

    def ensure(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
