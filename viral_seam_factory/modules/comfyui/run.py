from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from engine.effects import probe_video_info, require_ffmpeg

WORKFLOW_NAME = "VIDEO_FULL_Y_AUDIO_3D_2_SOL_ATTN.json"
COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", "/tmp/comfy"))
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))


def _ensure_comfy_factory():
    """Find or extract comfyui-factory.tar.gz from /kaggle/input and import comfy_factory."""
    scripts_dir = COMFY_ROOT / "scripts"
    if not (scripts_dir / "comfy_factory.py").is_file():
        tar_matches = sorted(Path("/kaggle/input").rglob("comfyui-factory.tar.gz")) if Path("/kaggle/input").exists() else []
        if tar_matches:
            print(f"PROGRESS 5% Extrayendo {tar_matches[0].name}...", flush=True)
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


def _has_gpu() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    return out.returncode == 0 and bool(out.stdout.strip())


def parametrize_workflow(
    workflow: dict[str, Any],
    input_path: Path,
    variant: str,
    width: int,
    height: int,
    frames: int,
    fps: float,
) -> dict[str, Any]:
    """Parametrize LTX-2.3 workflow orientation, dimensions, frame count, and input path.

    Works on both API-format ({id: {class_type, inputs}}) and UI-format ({nodes: [...]}) workflows.
    """
    wf = copy.deepcopy(workflow)
    is_vertical = variant == "vertical" or height > width
    target_w, target_h = (720, 1280) if is_vertical else (1280, 720)
    latent_w, latent_h = (544, 960) if is_vertical else (960, 544)
    # LTX-2.3 frame count works best as 8*k + 1
    ltx_frames = max(9, ((max(9, frames) - 1) // 8) * 8 + 1)
    safe_fps = round(max(8.0, min(60.0, float(fps or 29.97))), 2)

    if isinstance(wf.get("nodes"), list):
        for node in wf["nodes"]:
            nid = str(node.get("id", ""))
            ntype = str(node.get("type", ""))
            wv = node.get("widgets_values")
            if nid == "5087" and ntype == "INTConstant":
                node["widgets_values"] = [target_w]
            elif nid == "5088" and ntype == "INTConstant":
                node["widgets_values"] = [target_h]
            elif nid == "5099" and ntype == "INTConstant":
                node["widgets_values"] = [ltx_frames]
            elif nid == "5092" and ntype == "FloatConstant":
                node["widgets_values"] = [safe_fps]
            elif nid == "5446" and ntype == "EmptyLTXVLatentVideo" and isinstance(wv, list) and len(wv) >= 4:
                wv[0], wv[1], wv[2] = latent_w, latent_h, min(ltx_frames, 121)
            elif ntype == "VHS_LoadVideoFFmpegPath" and isinstance(wv, dict):
                wv["video"] = str(input_path)
                wv["frame_load_cap"] = ltx_frames
                wv["force_rate"] = safe_fps
            elif ntype == "VHS_VideoCombine" and isinstance(wv, dict):
                wv["frame_rate"] = safe_fps
                wv["post_action"] = "None"
                if nid == "5511":
                    wv["format"] = "video/h264-mp4"
                    wv["save_output"] = True
                    wv.pop("profile", None)
    else:
        for nid, node in wf.items():
            if not isinstance(node, dict) or "inputs" not in node:
                continue
            ctype = str(node.get("class_type", ""))
            inp = node["inputs"]
            if nid == "5087" and ctype == "INTConstant":
                inp["value"] = target_w
            elif nid == "5088" and ctype == "INTConstant":
                inp["value"] = target_h
            elif nid == "5099" and ctype == "INTConstant":
                inp["value"] = ltx_frames
            elif nid == "5092" and ctype == "FloatConstant":
                inp["value"] = safe_fps
            elif ctype == "EmptyLTXVLatentVideo":
                inp["width"] = latent_w
                inp["height"] = latent_h
                inp["length"] = min(ltx_frames, 121)
            elif ctype == "VHS_LoadVideoFFmpegPath":
                inp["video"] = str(input_path)
                inp["frame_load_cap"] = ltx_frames
                inp["force_rate"] = safe_fps
            elif ctype == "VHS_VideoCombine":
                inp["frame_rate"] = safe_fps
                inp["post_action"] = "None"
                if nid == "5511":
                    inp["format"] = "video/h264-mp4"
                    inp["save_output"] = True
                    inp.pop("profile", None)
    return wf


def _find_output_video(history_entry: dict[str, Any]) -> Path | None:
    outputs = history_entry.get("outputs") or {}
    preferred = [outputs.get("5511"), *outputs.values()]
    for node_out in preferred:
        if not isinstance(node_out, dict):
            continue
        for key in ("gifs", "videos"):
            for item in node_out.get(key) or []:
                fp = item.get("fullpath")
                if fp and Path(fp).is_file():
                    return Path(fp)
    return None


def _normalize_to_contract(raw_out: Path, dst: Path, src: Path, width: int, height: int, duration: float, fps: float) -> None:
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-i", str(raw_out),
            "-i", str(src),
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps:.3f}",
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

    if not _has_gpu():
        raise RuntimeError(
            "El módulo ComfyUI (LTX-2.3 22B) requiere GPU activa en Kaggle (T4 x2). "
            "Activa GPU en Session options o desmarca el módulo comfyui para correr en CPU."
        )

    info = probe_video_info(src)
    w = int(info["width"])
    h = int(info["height"])
    dur = float(info["duration"] or 5.0)
    fps = float(info["fps"] or 29.97)
    frames = max(9, int(round(dur * fps)))

    cf = _ensure_comfy_factory()
    if not cf.is_ready(port=COMFY_PORT):
        print("PROGRESS 12% Instalando entorno ComfyUI + modelos...", flush=True)
        has_models = Path("/kaggle/input/comfyui-models").is_dir() or Path("/tmp/comfy_models/diffusion_models").is_dir()
        cf.install(download_models=not has_models)
        print("PROGRESS 35% Iniciando ComfyUI (2x T4)...", flush=True)
        started = cf.start(port=COMFY_PORT, tunnel=True)
        pub_url = (started or {}).get("public_url") if isinstance(started, dict) else ""
        if pub_url:
            topic = os.environ.get("COMFY_DISCOVERY_TOPIC", "").strip()
            if not topic:
                try:
                    for st_cand in (Path("/kaggle/temp/factory_work/factory_state.json"), Path("work/factory_state.json")):
                        if st_cand.is_file():
                            st = json.loads(st_cand.read_text(encoding="utf-8"))
                            cfg = st.get("config") or {}
                            base = str((cfg.get("schedule") or {}).get("telemetry_topic") or "").strip()
                            topic = str((cfg.get("comfyui") or {}).get("discovery_topic") or (f"{base}-comfy" if base else "")).strip()
                            if topic:
                                break
                except Exception:
                    pass
            if topic:
                try:
                    urllib.request.urlopen(
                        urllib.request.Request(
                            f"https://ntfy.sh/{topic}",
                            data=json.dumps({"url": pub_url}).encode("utf-8"),
                            method="POST",
                        ),
                        timeout=5,
                    )
                    print(f"PROGRESS 40% Túnel ComfyUI publicado: {pub_url}", flush=True)
                except Exception:
                    pass

    wf_raw = cf.load_workflow(name=WORKFLOW_NAME)
    wf = parametrize_workflow(wf_raw, src, variant, w, h, frames, fps)

    orient_label = "vertical (720x1280)" if (variant == "vertical" or h > w) else "horizontal (1280x720)"
    print(f"PROGRESS 45% Workflow LTX-2.3 parametrizado en {orient_label} ({frames} frames)...", flush=True)

    # Save parametrized workflow copy for manual inspection in ComfyUI UI too
    user_wf_dir = Path(cf._find_root()) / "ComfyUI" / "user" / "default" / "workflows"
    user_wf_dir.mkdir(parents=True, exist_ok=True)
    (user_wf_dir / f"LAST_RUN_{variant.upper()}.json").write_text(json.dumps(wf, indent=2), encoding="utf-8")

    # If the workflow is in UI format rather than API prompt format, require API export or skip gracefully
    if isinstance(wf.get("nodes"), list):
        api_override = Path(cf._find_root()) / "workflows" / "VIDEO_FULL_Y_AUDIO_3D_2_SOL_ATTN_API.json"
        if not api_override.is_file():
            raise RuntimeError(
                "El workflow está en formato UI (nodes[]), pero falta la versión API "
                "VIDEO_FULL_Y_AUDIO_3D_2_SOL_ATTN_API.json en workflows/ para ejecución headless. "
                "Abre ComfyUI -> Save (API Format) y guárdalo como VIDEO_FULL_Y_AUDIO_3D_2_SOL_ATTN_API.json. "
                f"Ya quedó guardado LAST_RUN_{variant.upper()}.json listo para render manual."
            )
        wf = parametrize_workflow(json.loads(api_override.read_text(encoding="utf-8")), src, variant, w, h, frames, fps)

    print("PROGRESS 55% Enviando job a ComfyUI /prompt...", flush=True)
    resp = cf.queue_prompt(wf, port=COMFY_PORT, client_id="viral-seam-factory")
    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI no devolvió prompt_id: {resp}")

    print(f"PROGRESS 60% Renderizando en ComfyUI ({prompt_id})...", flush=True)
    hist = cf.wait_prompt(prompt_id, port=COMFY_PORT, timeout=1500, poll=3.0)
    raw_out = _find_output_video(hist)
    if not raw_out:
        raise RuntimeError(f"ComfyUI finalizó ({prompt_id}) sin video de salida en /history.")

    print("PROGRESS 92% Ajustando resolución y duración final...", flush=True)
    _normalize_to_contract(raw_out, dst, src, w, h, dur, fps)
    if not dst.is_file() or dst.stat().st_size < 1024:
        raise RuntimeError("No se generó el MP4 final normalizado desde ComfyUI.")
    print("PROGRESS 100%", flush=True)


if __name__ == "__main__":
    main()
