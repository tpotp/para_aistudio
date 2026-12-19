"""
VHS Prompt Cycler - v8

Problema de v7: al hacer Stop en ComfyUI, _session_start_time queda con
valor. El próximo Play lo ve como "mismo Play" y no resetea.

Solución: combinar variables de clase CON id() del gate guardado en disco.
- Variables de clase detectan nuevo Play dentro de la misma sesión de ComfyUI
- id() en disco detecta nuevo Play después de Stop (el BatchManager se recrea)

Lógica:
  new_play si CUALQUIERA de estas condiciones es true:
    A) _session_start_time es None  (primera ejecución tras inicio de ComfyUI)
    B) _last_reset_time < current_start_time  (nuevo Play en misma sesión)
    C) id(gate) != gate_id guardado en disco  (nuevo BatchManager = nuevo Play, detecta post-Stop)
"""

import os
import time
import hashlib

_DIR        = os.path.dirname(__file__)
_STATE_FILE = os.path.join(_DIR, "vhs_prompt_cycler_state.txt")
_DEBUG_FILE = os.path.join(_DIR, "vhs_prompt_cycler_debug.log")
_HASH_FILE  = os.path.join(_DIR, "vhs_prompt_cycler_hash.txt")
_GATE_FILE  = os.path.join(_DIR, "vhs_prompt_cycler_gate.txt")


# ─────────────────────────────────────────
# ANYTYPE WILDCARD
# ─────────────────────────────────────────
class AnyType(str):
    def __ne__(self, other):
        return False

any_type = AnyType("*")


# ─────────────────────────────────────────
# DEBUG
# ─────────────────────────────────────────
def _debug(msg: str):
    try:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
        with open(_DEBUG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


# ─────────────────────────────────────────
# GATE ID (disco)
# ─────────────────────────────────────────
def _read_gate_id() -> str:
    try:
        if os.path.exists(_GATE_FILE):
            with open(_GATE_FILE, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def _write_gate_id(gate_id: str):
    try:
        with open(_GATE_FILE, "w", encoding="utf-8") as f:
            f.write(gate_id)
    except Exception as e:
        _debug(f"GATE WRITE ERROR {e}")


# ─────────────────────────────────────────
# STATE (disco)
# ─────────────────────────────────────────
def _read_index() -> int:
    return _read_index_for_key("")


def _write_index(index: int):
    _write_index_for_key(index, "")


def _state_path_for_key(key: str) -> str:
    if key:
        return os.path.join(_DIR, f"vhs_prompt_cycler_state_{key}.txt")
    return _STATE_FILE


def _hash_path_for_key(key: str) -> str:
    if key:
        return os.path.join(_DIR, f"vhs_prompt_cycler_hash_{key}.txt")
    return _HASH_FILE


def _read_index_for_key(key: str) -> int:
    try:
        path = _state_path_for_key(key)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
                if raw:
                    return int(raw)
    except Exception as e:
        _debug(f"READ ERROR {e}")
    return 0


def _write_index_for_key(index: int, key: str):
    try:
        path = _state_path_for_key(key)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(str(index))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception as e:
        _debug(f"WRITE ERROR {e}")


def _delete_state():
    for path in (_STATE_FILE, _HASH_FILE, _GATE_FILE):
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception as e:
            _debug(f"DELETE ERROR {path}: {e}")
    for name in os.listdir(_DIR):
        if (
            name.startswith("vhs_prompt_cycler_state_") or
            name.startswith("vhs_prompt_cycler_hash_")
        ) and name.endswith(".txt"):
            path = os.path.join(_DIR, name)
            try:
                os.remove(path)
            except Exception as e:
                _debug(f"DELETE ERROR {path}: {e}")
    _debug("STATE DELETED")


# ─────────────────────────────────────────
# PROMPT HELPERS
# ─────────────────────────────────────────
def _clean(prompts):
    return [p.strip() for p in prompts if isinstance(p, str) and p.strip()]


def _hash_prompts(prompts):
    return hashlib.md5("||".join(prompts).encode("utf-8")).hexdigest()


def _read_prompt_hash():
    return _read_prompt_hash_for_key("")


def _write_prompt_hash(h):
    _write_prompt_hash_for_key(h, "")


def _read_prompt_hash_for_key(key: str):
    try:
        path = _hash_path_for_key(key)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def _write_prompt_hash_for_key(h, key: str):
    try:
        path = _hash_path_for_key(key)
        with open(path, "w", encoding="utf-8") as f:
            f.write(h)
    except Exception as e:
        _debug(f"HASH WRITE ERROR {e}")


# ─────────────────────────────────────────────────────────
# NODO PRINCIPAL
# ─────────────────────────────────────────────────────────
class VHSPromptCycler:
    CATEGORY = "VHS/prompt"
    FUNCTION = "get_prompt"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "status")

    # Variables de clase (detectan nuevo Play en misma sesión de ComfyUI)
    _session_start_time = None
    _last_reset_time    = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gate":     (any_type,),
                "prompt_1": ("STRING", {"multiline": True, "default": "", "rows": 6}),
            },
            "optional": {
                "prompt_2": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "prompt_3": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "prompt_4": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "prompt_5": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "prompt_6": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "prompt_7": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "prompt_8": ("STRING", {"multiline": True, "default": "", "rows": 6}),
                "reset":    ("BOOLEAN", {"default": False}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def get_prompt(
        self,
        gate,
        prompt_1,
        prompt_2="", prompt_3="", prompt_4="",
        prompt_5="", prompt_6="", prompt_7="", prompt_8="",
        reset=False,
    ):
        # ── Señal A+B: variables de clase (igual que PersistentCounterTriggeredLoop) ──
        current_start_time = VHSPromptCycler._session_start_time
        if current_start_time is None:
            current_start_time = time.time()
            VHSPromptCycler._session_start_time = current_start_time

        class_new_play = (
            VHSPromptCycler._last_reset_time is None or
            VHSPromptCycler._last_reset_time < current_start_time
        )

        # ── Señal C: id() del gate vs disco (detecta Stop → Play) ────────────────
        current_gate_id = str(id(gate))
        disk_gate_id    = _read_gate_id()
        gate_new_play   = (disk_gate_id == "" or current_gate_id != disk_gate_id)

        new_play  = class_new_play or gate_new_play
        reason    = []
        if class_new_play: reason.append("class_vars")
        if gate_new_play:  reason.append(f"gate_id({disk_gate_id}→{current_gate_id})")

        if new_play:
            _debug(f"NEW PLAY | {', '.join(reason)} → RESET TO 0")
            _delete_state()
            _write_index(0)
            _write_gate_id(current_gate_id)
            VHSPromptCycler._last_reset_time = current_start_time

        # ── Reset manual ─────────────────────────────────────────────────────────
        if reset:
            _debug("MANUAL RESET")
            _delete_state()
            _write_index(0)
            _write_gate_id(current_gate_id)
            VHSPromptCycler._session_start_time = None
            VHSPromptCycler._last_reset_time    = None

        # ── Preparar prompts ─────────────────────────────────────────────────────
        all_prompts = [
            prompt_1, prompt_2, prompt_3, prompt_4,
            prompt_5, prompt_6, prompt_7, prompt_8,
        ]
        active = _clean(all_prompts)
        if not active:
            active = [""]
        total = len(active)

        # ── Detectar cambio en lista de prompts → reset índice ───────────────────
        ph     = _hash_prompts(active)
        state_key = ph[:12]
        old_ph = _read_prompt_hash_for_key(state_key)
        if ph != old_ph:
            _debug(f"PROMPTS CHANGED [{state_key}] → RESET INDEX")
            _write_index_for_key(0, state_key)
            _write_prompt_hash_for_key(ph, state_key)

        # ── Leer, usar y avanzar índice ──────────────────────────────────────────
        idx      = _read_index_for_key(state_key) % total
        prompt   = active[idx]
        next_idx = (idx + 1) % total

        _write_index_for_key(next_idx, state_key)

        status = (
            f"🎯 {idx+1}/{total}  ⏭ next {next_idx+1}\n"
            f"🆕 new={new_play}  {'  '.join(reason) if reason else 'continuing'}"
        )

        _debug(f"key={state_key} idx={idx} next={next_idx} new={new_play} reason={reason} prompt={prompt[:60]}")
        return (prompt, status)


# ─────────────────────────────────────────────────────────
# NODO RESET
# ─────────────────────────────────────────────────────────
class VHSPromptCyclerReset:
    CATEGORY = "VHS/prompt"
    FUNCTION = "reset_state"
    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("gate",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gate": (any_type,),
            }
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def reset_state(self, gate):
        VHSPromptCycler._session_start_time = None
        VHSPromptCycler._last_reset_time    = None
        _delete_state()
        _debug("RESET NODE TRIGGERED")
        return (gate,)


# ─────────────────────────────────────────────────────────
# MAPPINGS
# ─────────────────────────────────────────────────────────
NODE_CLASS_MAPPINGS = {
    "VHSPromptCycler":      VHSPromptCycler,
    "VHSPromptCyclerReset": VHSPromptCyclerReset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VHSPromptCycler":      "VHS Prompt Cycler 🔄",
    "VHSPromptCyclerReset": "VHS Prompt Reset ✅",
}
