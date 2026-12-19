from __future__ import annotations

import sys
from pathlib import Path

from engine.config import ShuffleConfig
from engine.effects import apply_shuffle_neighborhood


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Uso: run.py <input.mp4> <output.mp4> <horizontal|vertical>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    apply_shuffle_neighborhood(src, dst, ShuffleConfig(enabled=True), seed=42)


if __name__ == "__main__":
    main()
