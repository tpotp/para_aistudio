from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .effects import probe_video_info
from .module_manager import MODULE_ID, validate_manifest

logger = logging.getLogger(__name__)


class ModuleRunner:
    """Runs operator-enabled Linux modules against rendered files in Kaggle."""

    def __init__(
        self,
        module_root: Path | None,
        config: dict[str, Any],
        report: Callable[[str], None] | None = None,
        modules_override: list[str] | None = None,
    ):
        self.root = module_root
        self.config = config
        raw_list = modules_override if modules_override is not None else (config.get("modules") or {}).get("enabled", [])
        self.enabled = list(dict.fromkeys(raw_list))
        self.report = report or (lambda _message: None)
        self.installed: set[str] = set()
        self.bash = shutil.which("bash")

    def apply(self, video: Path, variant: str) -> Path:
        if not self.enabled:
            return video
        if not self.root:
            raise RuntimeError("Hay módulos activos, pero Kaggle no encontró el directorio modules.")
        total_mods = len(self.enabled)
        for mod_idx, module_id in enumerate(self.enabled, start=1):
            if not isinstance(module_id, str) or not MODULE_ID.fullmatch(module_id):
                raise RuntimeError(f"ID de módulo inválido en la configuración: {module_id!r}")
            module_dir = (self.root / module_id).resolve()
            if module_dir.parent != self.root.resolve():
                raise RuntimeError(f"Ruta inválida para el módulo {module_id}.")
            manifest_path = module_dir / "module.json"
            if not manifest_path.is_file():
                raise RuntimeError(f"El módulo {module_id} no está completo en el Dataset Kaggle.")
            manifest = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
            if manifest["id"] != module_id:
                raise RuntimeError(f"El manifest del módulo {module_id} declara otro ID.")
            runtime = manifest["runtime"]
            script = (module_dir / manifest["entrypoint"]).resolve()
            if script.parent != module_dir or not script.is_file():
                raise RuntimeError(f"Falta {manifest['entrypoint']} en el módulo {module_id}.")
            if runtime == "bash" and not self.bash:
                raise RuntimeError(f"El módulo {module_id} requiere Bash, pero no está disponible.")
            if module_id not in self.installed:
                self._run_install(module_id, module_dir)
                self.installed.add(module_id)

            temp_out = video.with_name(f"{video.stem}.{module_id}.tmp.mp4")
            temp_out.unlink(missing_ok=True)
            mod_label = f"Módulo [{mod_idx}/{total_mods}] {manifest['name']} ({variant})"
            self.report(mod_label)
            env = self._module_environment(module_id, variant, video, temp_out, module_dir)
            if module_id == "seam-carving":
                seam = self.config.get("seam_carving") or {}
                env.update({
                    "FACTORY_SEAM_MODE": str(seam.get("mode", "seam_carving_gpu")),
                    "FACTORY_SEAM_AXIS": str(seam.get("axis", "both")),
                    "FACTORY_SEAM_POLARITY": str(seam.get("polarity", "beats")),
                    "FACTORY_SEAM_RESPONSE": str(seam.get("response", "liquid")),
                    "FACTORY_SEAM_STRENGTH": str(seam.get("strength", 1.65)),
                    "FACTORY_SEAM_ALPHA": str(seam.get("temporal_alpha", 0.0)),
                })
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [sys.executable, "-u", str(script), str(video), str(temp_out), variant] if runtime == "python" else [self.bash, str(script), str(video), str(temp_out), variant]
            tail_lines: list[str] = []
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=module_dir, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    tail_lines.append(line)
                    if len(tail_lines) > 25:
                        tail_lines.pop(0)
                    if line.startswith("PROGRESS "):
                        self.report(f"{mod_label}: {line[9:].strip()}")
                returncode = proc.wait(timeout=1800)
                if returncode:
                    detail = "\n".join(tail_lines[-10:])[-1500:] or "sin detalle"
                    raise RuntimeError(f"El módulo {module_id} falló ({returncode}): {detail}")
                if not temp_out.is_file() or temp_out.stat().st_size < 1024:
                    raise RuntimeError(f"El módulo {module_id} no generó un MP4 de salida válido.")
                before, after = probe_video_info(video), probe_video_info(temp_out)
                if (before["width"], before["height"]) != (after["width"], after["height"]):
                    raise RuntimeError(f"El módulo {module_id} cambió la resolución del video.")
                if abs(float(before["duration"]) - float(after["duration"])) > 1.0:
                    raise RuntimeError(f"El módulo {module_id} cambió la duración más de 1 segundo.")
                os.replace(temp_out, video)
            except subprocess.TimeoutExpired as exc:
                if proc and proc.poll() is None:
                    proc.kill()
                raise RuntimeError(f"El módulo {module_id} superó el límite de 30 minutos.") from exc
            finally:
                temp_out.unlink(missing_ok=True)
                if not video.is_file():
                    raise RuntimeError(f"Se perdió el MP4 de entrada al ejecutar {module_id}.")
        return video

    def _run_install(self, module_id: str, module_dir: Path) -> None:
        env = self._module_environment(module_id, "install", Path(""), Path(""), module_dir)
        installer = module_dir / "install.sh"
        if installer.is_file():
            if not self.bash:
                raise RuntimeError(f"El módulo {module_id} incluye install.sh pero falta Bash.")
            self.report(f"Instalando dependencias de {module_id}")
            result = subprocess.run(
                [self.bash, str(installer)], cwd=module_dir,
                env=env, capture_output=True, text=True, timeout=1800, check=False,
            )
            if result.returncode:
                detail = (result.stderr or result.stdout or "sin detalle").strip()[-1500:]
                raise RuntimeError(f"La instalación del módulo {module_id} falló: {detail}")
        req_file = module_dir / "requirements.txt"
        if req_file.is_file():
            self.report(f"Instalando paquetes Python de {module_id}")
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
                cwd=module_dir, env=env, capture_output=True, text=True, timeout=1800, check=False,
            )
            if result.returncode:
                detail = (result.stderr or result.stdout or "sin detalle").strip()[-1500:]
                raise RuntimeError(f"Error instalando requirements.txt de {module_id}: {detail}")

    @staticmethod
    def _module_environment(module_id: str, variant: str, source: Path, output: Path, module_dir: Path) -> dict[str, str]:
        # Module code must not inherit notebook/API credentials from the worker.
        env = {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "KEY"))}
        repo_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        python_path = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        env.update({
            "PYTHONPATH": python_path,
            "FACTORY_MODULE_ID": module_id,
            "FACTORY_VARIANT": variant,
            "FACTORY_INPUT": str(source.resolve()) if str(source) not in {"", "."} else "",
            "FACTORY_OUTPUT": str(output.resolve()) if str(output) not in {"", "."} else "",
            "FACTORY_MODULE_DIR": str(module_dir),
        })
        return env
