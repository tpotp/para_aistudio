from __future__ import annotations

import io
import json
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


MODULE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
MAX_EXPANDED_BYTES = 300 * 1024 * 1024
MAX_FILES = 300


def list_modules(root: Path, enabled: list[str] | None = None) -> list[dict[str, Any]]:
    enabled_set = set(enabled or [])
    result = []
    for manifest_path in sorted(root.glob("*/module.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validate_manifest(manifest)
            result.append({**manifest, "enabled": manifest["id"] in enabled_set})
        except (OSError, ValueError, TypeError):
            continue
    return result


ENTRYPOINT_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


def validate_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("module.json debe contener un objeto JSON.")
    module_id = str(manifest.get("id", ""))
    if not MODULE_ID.fullmatch(module_id):
        raise ValueError("id debe ser minúscula, comenzar con letra o número y usar guiones o guion bajo.")
    runtime = str(manifest.get("runtime", "bash")).strip().lower()
    if runtime not in {"bash", "python"}:
        raise ValueError("runtime debe ser 'bash' o 'python'.")
    default_entry = "run.sh" if runtime == "bash" else "run.py"
    entrypoint = str(manifest.get("entrypoint") or default_entry).strip()
    if not ENTRYPOINT_NAME.fullmatch(entrypoint):
        raise ValueError("entrypoint debe ser un nombre de archivo válido en la raíz del ZIP.")
    expected_ext = ".sh" if runtime == "bash" else ".py"
    if not entrypoint.lower().endswith(expected_ext):
        raise ValueError(f"Para runtime '{runtime}', entrypoint debe terminar en {expected_ext}.")
    if not str(manifest.get("name", "")).strip() or not str(manifest.get("version", "")).strip():
        raise ValueError("module.json requiere name y version.")
    out = {
        "id": module_id,
        "name": str(manifest["name"]).strip()[:100],
        "version": str(manifest["version"]).strip()[:40],
        "runtime": runtime,
        "entrypoint": entrypoint,
    }
    desc = str(manifest.get("description", "")).strip()
    if desc:
        out["description"] = desc[:240]
    return out


def install_module_archive(data: bytes, root: Path) -> dict[str, Any]:
    if not data or len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError("El ZIP debe pesar entre 1 byte y 50 MB.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError("El archivo no es un ZIP válido.") from exc

    files: dict[str, bytes] = {}
    expanded = 0
    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if len(infos) > MAX_FILES:
            raise ValueError(f"El módulo supera el límite de {MAX_FILES} archivos.")
        for info in infos:
            name = info.filename
            path = PurePosixPath(name)
            mode = info.external_attr >> 16
            if "\\" in name or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts) or stat.S_ISLNK(mode):
                raise ValueError("El ZIP contiene una ruta insegura.")
            if name in files:
                raise ValueError("El ZIP contiene nombres de archivo duplicados.")
            expanded += info.file_size
            if expanded > MAX_EXPANDED_BYTES or info.file_size > MAX_EXPANDED_BYTES:
                raise ValueError("El módulo expandido supera 300 MB.")
            if info.file_size > 0 and info.file_size / max(1, info.compress_size) > 1000:
                raise ValueError("El ZIP contiene un archivo con compresión sospechosa.")
            files[name] = archive.read(info)

    if "module.json" not in files:
        raise ValueError("El ZIP debe incluir module.json en la raíz.")
    try:
        manifest = validate_manifest(json.loads(files["module.json"].decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("module.json no contiene JSON UTF-8 válido.") from exc
    entrypoint = manifest["entrypoint"]
    if entrypoint not in files:
        raise ValueError(f"El ZIP debe incluir {entrypoint} en la raíz.")
    module_id = manifest["id"]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / module_id
    if destination.exists():
        raise FileExistsError(f"Ya existe el módulo {module_id}; elimínalo en el panel antes de reemplazarlo.")
    staging = root / f".{module_id}.uploading"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        for name, content in files.items():
            target = staging.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix.lower() == ".sh":
                content = content.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            target.write_bytes(content)
        (staging / entrypoint).chmod(0o700)
        if (staging / "install.sh").exists():
            (staging / "install.sh").chmod(0o700)
        (staging / "module.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.replace(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
