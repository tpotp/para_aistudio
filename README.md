# para_aistudio

Curated source snapshot for reviewing the ComfyUI nodes and the Viral Seam Factory Kaggle module pipeline.

## Contents

- comfyui/custom_nodes/: selected custom nodes for the requested ComfyUI-to-Kaggle conversion, including directly related Python and browser-side source.
- `viral_seam_factory/`: the factory engine, control panel, module examples, conversion prompt, Kaggle worker scripts, and dependency lists.

## Exclusions

This snapshot omits model weights, portable Python, virtual environments, generated videos, caches, backups, temporary patch scripts, OAuth files, tokens, local .env values, and private Kaggle notebook metadata. The .env.example here is a placeholder template. Machine-specific Windows path fallbacks were removed from the copied CrossView node source.

The ComfyUI tree is a source reference for AI-assisted conversion, not a complete portable ComfyUI installation. Some nodes rely on ComfyUI APIs or separately installed extensions and GPU libraries. Review those requirements before running converted modules.
