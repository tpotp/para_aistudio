from __future__ import annotations

import sys
from pathlib import Path

from engine.config import BoomerangConfig
from engine.effects import apply_boomerang_dj


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Uso: run.py <input.mp4> <output.mp4> <horizontal|vertical>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    apply_boomerang_dj(src, dst, BoomerangConfig(enabled=True), seed=43)


if __name__ == "__main__":
    main()
