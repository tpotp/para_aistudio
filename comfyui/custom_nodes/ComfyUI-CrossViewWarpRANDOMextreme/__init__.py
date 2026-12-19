"""CrossView-Warp RANDOM EXTREME ComfyUI node package.

Features high-speed, spectacular, realistic cinematic & FPV drone camera trajectories.
"""

try:
    from .extreme_warp_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from .audio_reactive_warp_node import (
        NODE_CLASS_MAPPINGS as AUDIO_SYNC_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as AUDIO_SYNC_DISPLAY_MAPPINGS,
    )
    from .visual_binaural_node import (
        NODE_CLASS_MAPPINGS as VISUAL_BINAURAL_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as VISUAL_BINAURAL_DISPLAY_MAPPINGS,
    )
except (ImportError, ValueError):
    from extreme_warp_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from audio_reactive_warp_node import (
        NODE_CLASS_MAPPINGS as AUDIO_SYNC_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as AUDIO_SYNC_DISPLAY_MAPPINGS,
    )
    from visual_binaural_node import (
        NODE_CLASS_MAPPINGS as VISUAL_BINAURAL_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as VISUAL_BINAURAL_DISPLAY_MAPPINGS,
    )

NODE_CLASS_MAPPINGS = {
    **NODE_CLASS_MAPPINGS,
    **AUDIO_SYNC_CLASS_MAPPINGS,
    **VISUAL_BINAURAL_CLASS_MAPPINGS,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **NODE_DISPLAY_NAME_MAPPINGS,
    **AUDIO_SYNC_DISPLAY_MAPPINGS,
    **VISUAL_BINAURAL_DISPLAY_MAPPINGS,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
