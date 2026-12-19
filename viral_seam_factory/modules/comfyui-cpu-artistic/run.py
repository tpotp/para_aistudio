from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

from engine.effects import probe_video_info, require_ffmpeg

COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", "/tmp/comfy"))
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
HERE = Path(__file__).resolve().parent
WORKFLOW_FILE = HERE / "workflow_artistic_api.json"
NODE_FILE = HERE / "artistic_cpu_node.py"


def _ensure_comfy_factory():
    scripts_dir = COMFY_ROOT / "scripts"
    if not (scripts_dir / "comfy_factory.py").is_file():
        tar_matches = sorted(Path("/kaggle/input").rglob("comfyui-factory.tar.gz")) if Path("/kaggle/input").exists() else []
        if tar_matches:
            print(f"PROGRESS 6% Extrayendo {tar_matches[0].name}...", flush=True)
            COMFY_ROOT.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_matches[0], "r:gz") as tf:
                tf.extractall(COMFY_ROOT)
    dev_scripts = Path("/kaggle/working/COMFYUI-DEV/scripts")
    for cand in (scripts_dir, dev_scripts):
        if (cand / "comfy_factory.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            import comfy_factory  # type: ignore
            return comfy_factory
    raise RuntimeError(
        "No se encontró comfyui-factory.tar.gz en /kaggle/input ni COMFYUI-DEV. "
        "Adjunta notebook05ecbd10df o el dataset comfyui-factory en VideoTube."
    )


def _has_comfy_deps() -> bool:
    for mod in ("aiohttp", "yaml", "PIL", "cv2", "onnxruntime", "safetensors", "transformers", "kornia", "einops", "scipy", "tqdm"):
        try:
            __import__(mod)
        except Exception:
            return False
    return True


def _install_from_wheelhouse_if_present() -> bool:
    inp = Path("/kaggle/input")
    if not inp.exists():
        return False
    wheel_dirs = [p.parent for p in inp.rglob("*.whl")]
    if not wheel_dirs:
        return False
    # Pick directory with the most wheels (e.g. attached comfyui-wheels dataset)
    best_dir = max(set(wheel_dirs), key=lambda d: sum(1 for _ in d.glob("*.whl")))
    whl_files = sorted(str(w) for w in best_dir.glob("*.whl"))
    if len(whl_files) < 5:
        return False
    print(f"PROGRESS 12% Instalando {len(whl_files)} wheels cacheadas desde {best_dir.name} (offline)...", flush=True)
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(best_dir), "--no-deps", *whl_files],
        capture_output=True, text=True,
    )
    return res.returncode == 0 and _has_comfy_deps()


def _install_custom_node(cf_root: Path) -> bool:
    """Install ComfyUI-ArtisticCPU custom node into ComfyUI/custom_nodes/. Returns True if newly installed/updated."""
    node_dir = cf_root / "ComfyUI" / "custom_nodes" / "ComfyUI-ArtisticCPU"
    target = node_dir / "__init__.py"
    src_text = NODE_FILE.read_text(encoding="utf-8")
    if target.is_file() and target.read_text(encoding="utf-8") == src_text:
        return False
    node_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(src_text, encoding="utf-8")
    wf_dir = cf_root / "ComfyUI" / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(WORKFLOW_FILE, wf_dir / "COMFYUI_CPU_ARTISTIC_API.json")
    return True


def _has_node(node_name: str, port: int = COMFY_PORT) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/{node_name}", timeout=5) as r:
            return r.status == 200 and node_name in r.read().decode("utf-8", "replace")
    except Exception:
        return False


def build_artistic_workflow(
    src: Path,
    variant: str,
    width: int,
    height: int,
    fps: float,
    frames: int,
    style: str = "anime_shinkai",
    blend: float = 0.95,
    temporal_smooth: float = 0.28,
    max_side: int = 512,
    saturation: float = 1.18,
    contrast: float = 1.06,
) -> dict[str, Any]:
    wf = json.loads(WORKFLOW_FILE.read_text(encoding="utf-8"))
    is_vertical = variant == "vertical" or height > width
    proc_w, proc_h = (360, 640) if is_vertical else (640, 360)
    safe_fps = round(max(8.0, min(30.0, float(fps or 24.0))), 2)
    dur_est = max(1.0, float(frames) / max(1.0, float(fps or 24.0)))
    if int(frames) > 360:
        # Preserve FULL duration within CPU frame budget by lowering sampling fps
        safe_fps = round(max(6.0, min(safe_fps, 360.0 / dur_est)), 2)
    cap = max(1, int(round(dur_est * safe_fps)) + 2)

    wf["1"]["inputs"]["video"] = str(src)
    wf["1"]["inputs"]["force_rate"] = safe_fps
    wf["1"]["inputs"]["custom_width"] = proc_w
    wf["1"]["inputs"]["custom_height"] = proc_h
    wf["1"]["inputs"]["frame_load_cap"] = cap

    wf["2"]["inputs"]["style"] = style
    wf["2"]["inputs"]["blend"] = blend
    wf["2"]["inputs"]["temporal_smooth"] = temporal_smooth
    wf["2"]["inputs"]["max_side"] = max_side
    wf["2"]["inputs"]["saturation"] = saturation
    wf["2"]["inputs"]["contrast"] = contrast

    wf["3"]["inputs"]["frame_rate"] = safe_fps
    return wf


def _find_output_video(history_entry: dict[str, Any]) -> Path | None:
    outputs = history_entry.get("outputs") or {}
    preferred = [outputs.get("3"), *outputs.values()]
    for node_out in preferred:
        if not isinstance(node_out, dict):
            continue
        for key in ("gifs", "videos"):
            for item in node_out.get(key) or []:
                fp = item.get("fullpath")
                if fp and Path(fp).is_file():
                    return Path(fp)
    return None


def _normalize_to_contract(raw_out: Path, dst: Path, width: int, height: int, duration: float, fps: float) -> None:
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-i", str(raw_out),
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},tpad=stop_mode=clone:stop_duration=2,fps={fps:.3f}",
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(dst),
        ],
        check=True,
    )


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Uso: run.py <input.mp4> <output.mp4> <horizontal|vertical>")
    src = Path(sys.argv[1]).resolve()
    dst = Path(sys.argv[2]).resolve()
    variant = sys.argv[3].strip().lower()
    if variant not in {"horizontal", "vertical"}:
        raise SystemExit(f"Variante inválida: {variant}")

    info = probe_video_info(src)
    w = int(info["width"])
    h = int(info["height"])
    dur = float(info["duration"] or 5.0)
    fps = float(info["fps"] or 24.0)
    frames = max(1, int(round(dur * fps)))

    cf = _ensure_comfy_factory()
    cf_root = Path(cf._find_root())
    node_changed = _install_custom_node(cf_root)

    if not cf.is_ready(port=COMFY_PORT):
        if _has_comfy_deps():
            print("PROGRESS 18% Dependencias ComfyUI ya presentes (skip install)...", flush=True)
        elif _install_from_wheelhouse_if_present():
            print("PROGRESS 22% Dependencias cargadas desde wheelhouse cacheado.", flush=True)
        else:
            print("PROGRESS 12% Instalando dependencias ComfyUI (CPU)...", flush=True)
            cf.install(download_models=False)
        print("PROGRESS 30% Iniciando ComfyUI con nodo AI Artístico...", flush=True)
        cf.start(port=COMFY_PORT, tunnel=False)
    elif node_changed or not _has_node("ArtisticStyleCPU", port=COMFY_PORT):
        print("PROGRESS 30% Recargando ComfyUI con nodo ArtisticStyleCPU...", flush=True)
        cf.start(port=COMFY_PORT, tunnel=True)

    style = os.environ.get("COMFY_ARTISTIC_STYLE", "anime_shinkai").strip() or "anime_shinkai"
    wf = build_artistic_workflow(src, variant, w, h, fps, frames, style=style)

    print(f"PROGRESS 45% Renderizando estilo AI '{style}' ({variant}, {frames} frames)...", flush=True)
    resp = cf.queue_prompt(wf, port=COMFY_PORT, client_id="viral-seam-factory-artistic")
    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI no devolvió prompt_id: {resp}")

    hist = cf.wait_prompt(prompt_id, port=COMFY_PORT, timeout=900, poll=2.0)
    raw_out = _find_output_video(hist)
    if not raw_out:
        status = hist.get("status", {})
        raise RuntimeError(f"ComfyUI finalizó sin salida ({prompt_id}): {status}")

    print("PROGRESS 90% Normalizando resolución y audio final...", flush=True)
    _normalize_to_contract(raw_out, dst, w, h, dur, fps)
    if not dst.is_file() or dst.stat().st_size < 1024:
        raise RuntimeError("No se generó el MP4 final desde comfyui-cpu-artistic.")
    print("PROGRESS 100%", flush=True)


if __name__ == "__main__":
    main()
