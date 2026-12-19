from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

import requests

logger = logging.getLogger(__name__)


class LiveTelemetryReporter:
    """Publishes non-sensitive run progress to a random relay topic so the panel shows live %."""

    def __init__(self, topic: str, run_id: str, mode: str = "manual", gpu_info: str = "") -> None:
        self.topic = (topic or "").strip()
        self.run_id = run_id
        self.mode = mode
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._dirty = False
        self._last_push = 0.0
        self._logs: list[str] = []
        self._payload: dict[str, Any] = {
            "run_id": run_id,
            "mode": mode,
            "status": "running",
            "phase": "starting",
            "percent": 2.0,
            "message": "Worker iniciado en Kaggle",
            "selected_video": None,
            "upload_percent": None,
            "upload_type": "",
            "gpu": gpu_info,
            "logs": [],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._thread: threading.Thread | None = None
        if self.topic:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="kaggle-live-telemetry")
            self._thread.start()

    def update(
        self,
        *,
        phase: str | None = None,
        percent: float | None = None,
        message: str | None = None,
        status: str | None = None,
        selected_video: dict[str, Any] | None = None,
        upload_percent: float | None = None,
        upload_type: str | None = None,
        gpu_info: str | None = None,
        urgent: bool = False,
    ) -> None:
        with self._lock:
            if phase is not None:
                if phase != self._payload.get("phase"):
                    urgent = True
                self._payload["phase"] = phase
            if percent is not None:
                self._payload["percent"] = round(max(0.0, min(100.0, float(percent))), 1)
            if message is not None:
                clean_msg = str(message).strip()[:300]
                self._payload["message"] = clean_msg
                entry = f"[{self._payload.get('phase', 'run')}] {self._payload.get('percent', 0):.0f}% · {clean_msg}"
                if not self._logs or self._logs[-1] != entry:
                    self._logs.append(entry)
                    if len(self._logs) > 15:
                        self._logs.pop(0)
            if status is not None:
                self._payload["status"] = status
                if status in {"complete", "error"}:
                    urgent = True
            if selected_video is not None:
                self._payload["selected_video"] = selected_video
                urgent = True
            if phase and not str(phase).startswith("upload_"):
                self._payload["upload_percent"] = None
                self._payload["upload_type"] = ""
            if upload_percent is not None:
                self._payload["upload_percent"] = round(max(0.0, min(100.0, float(upload_percent))), 1)
            if upload_type is not None:
                self._payload["upload_type"] = upload_type
            if gpu_info is not None:
                self._payload["gpu"] = gpu_info
            self._payload["logs"] = list(self._logs)
            self._payload["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._dirty = True
            if urgent:
                self._last_push = 0.0
        self._wake.set()

    def flush(self, timeout_seconds: float = 5.0) -> None:
        if not self.topic:
            return
        self._stop = True
        self._wake.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout_seconds)
        if self._dirty:
            self._push_once()

    def _loop(self) -> None:
        while not self._stop:
            self._wake.wait(timeout=2.0)
            self._wake.clear()
            with self._lock:
                should_push = self._dirty and (time.monotonic() - self._last_push >= 5.0 or self._stop)
            if should_push:
                self._push_once()

    def _push_once(self) -> None:
        with self._lock:
            snap = json.dumps(self._payload, ensure_ascii=False)
            self._dirty = False
            self._last_push = time.monotonic()
        try:
            requests.post(
                f"https://ntfy.sh/{self.topic}",
                data=snap.encode("utf-8"),
                timeout=5,
            )
        except Exception:
            logger.debug("No se pudo publicar telemetría en vivo", exc_info=True)


def pull_live_status(topic: str, expected_run_id: str = "") -> dict[str, Any] | None:
    clean_topic = (topic or "").strip()
    if not clean_topic:
        return None
    try:
        resp = requests.get(
            f"https://ntfy.sh/{clean_topic}/json?poll=1&since=12h",
            timeout=5,
        )
        if resp.status_code != 200 or not resp.text.strip():
            return None
        latest: dict[str, Any] | None = None
        for line in resp.text.splitlines():
            line = line.strip()
            if not line:
                continue
            outer = json.loads(line)
            if outer.get("event") != "message":
                continue
            payload = json.loads(outer.get("message", "{}"))
            if not isinstance(payload, dict):
                continue
            if expected_run_id and payload.get("run_id") != expected_run_id:
                continue
            latest = payload
        return latest
    except Exception:
        return None
