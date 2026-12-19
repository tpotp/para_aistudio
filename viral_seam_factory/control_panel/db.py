from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.pipeline import clip_hash
from engine.state_sync import DEFAULT_STATE, load_state, save_state

DB_PATH = Path(os.environ.get("FACTORY_DB_PATH", "./work/factory.db"))
STATE_PATH = Path(os.environ.get("FACTORY_STATE_FILE", "./work/factory_state.json"))
STATE_LOCK = threading.RLock()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    s = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s, 120_000)
    return f"{s.hex()}:{dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(":", 1)
        cand = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 120_000)
        return hmac.compare_digest(cand.hex(), dk_hex)
    except Exception:
        return False


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                score INTEGER DEFAULT 0,
                status TEXT DEFAULT 'new',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clip_hash TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                source_url TEXT NOT NULL,
                category TEXT DEFAULT 'Mascotas/Humor',
                narration TEXT DEFAULT '',
                short_hook TEXT DEFAULT '',
                status TEXT DEFAULT 'approved',
                license_status TEXT DEFAULT 'owned_or_cc',
                duration REAL DEFAULT 0,
                used_in_publication TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                headline TEXT NOT NULL,
                target_type TEXT DEFAULT 'both',
                status TEXT DEFAULT 'queued',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS publications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pub_type TEXT NOT NULL,
                video_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                studio_url TEXT NOT NULL,
                related_long_id TEXT DEFAULT '',
                publish_at TEXT DEFAULT '',
                status TEXT DEFAULT 'scheduled',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS licenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                creator_name TEXT NOT NULL,
                contact_channel TEXT NOT NULL,
                clip_url TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                template_msg TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS search_calendar (
                search_date TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS search_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                video_id TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                score INTEGER DEFAULT 0,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(query, video_id)
            );
            CREATE TABLE IF NOT EXISTS run_history (
                run_id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                mode TEXT NOT NULL,
                scheduled_for TEXT DEFAULT '',
                status TEXT NOT NULL,
                phase TEXT NOT NULL,
                message TEXT NOT NULL,
                percent REAL DEFAULT 0,
                upload_percent REAL,
                outputs_json TEXT NOT NULL DEFAULT '[]',
                error TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS schedule_runs (
                run_date TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                run_id TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
        """)
        admin_user = os.environ.get("FACTORY_ADMIN_USER", "admin")
        admin_pass = os.environ.get("FACTORY_ADMIN_PASS", "admin1234")
        cur = conn.execute("SELECT id FROM users WHERE username = ?", (admin_user,))
        if cur.fetchone() is None:
            conn.execute(
                "INSERT INTO users(username, password_hash, created_at) VALUES(?,?,?)",
                (admin_user, _hash_password(admin_pass), datetime.now(timezone.utc).isoformat()),
            )
        cur_s = conn.execute("SELECT value_json FROM settings WHERE key = 'factory_config'")
        if cur_s.fetchone() is None:
            conn.execute(
                "INSERT INTO settings(key, value_json) VALUES('factory_config', ?)",
                (json.dumps(DEFAULT_STATE["config"]),),
            )
        # No marcar corridas 'running' como interrumpidas aquí: el startup del panel
        # intentará retomar el seguimiento si Kaggle sigue RUNNING/QUEUED.
    export_to_state_file()


def export_to_state_file() -> dict[str, Any]:
    with STATE_LOCK:
        state = load_state(STATE_PATH)
        with get_conn() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = 'factory_config'").fetchone()
            if row:
                state["config"] = json.loads(row["value_json"])
            state["clips"] = [dict(r) for r in conn.execute("SELECT * FROM clips ORDER BY id DESC").fetchall()]
            state["jobs"] = [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()]
            state["publications"] = [dict(r) for r in conn.execute("SELECT * FROM publications ORDER BY id DESC").fetchall()]
            state["licenses"] = [dict(r) for r in conn.execute("SELECT * FROM licenses ORDER BY id DESC").fetchall()]
            state["trends"] = [dict(r) for r in conn.execute("SELECT * FROM trends ORDER BY id DESC LIMIT 40").fetchall()]
            state["search_calendar"] = [
                dict(r) for r in conn.execute("SELECT search_date, query FROM search_calendar ORDER BY search_date").fetchall()
            ]
        save_state(STATE_PATH, state)
        return state


def import_from_state_file(state_file: Path) -> None:
    with STATE_LOCK:
        _import_from_state_file(state_file)


def _import_from_state_file(state_file: Path) -> None:
    if not state_file.exists():
        return
    state = load_state(state_file)
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        for cl in state.get("clips", []):
            h = cl.get("clip_hash") or clip_hash(cl["source_url"])
            conn.execute(
                """INSERT INTO clips(clip_hash, title, source_url, category, narration, short_hook, status, license_status, duration, used_in_publication, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(clip_hash) DO UPDATE SET
                    used_in_publication=CASE WHEN excluded.used_in_publication!='' THEN excluded.used_in_publication ELSE clips.used_in_publication END,
                   status=excluded.status,
                   duration=excluded.duration""",
                (
                    h, cl.get("title", "Clip"), cl["source_url"], cl.get("category", "Viral"),
                    cl.get("narration", ""), cl.get("short_hook", ""), cl.get("status", "approved"),
                    cl.get("license_status", "owned_or_cc"), float(cl.get("duration", 0) or 0),
                    cl.get("used_in_publication", ""), cl.get("created_at", now),
                ),
            )
        for pub in state.get("publications", []):
            vid = pub.get("video_id")
            if not vid:
                continue
            conn.execute(
                """INSERT OR IGNORE INTO publications(pub_type, video_id, title, url, studio_url, related_long_id, publish_at, status, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    pub.get("type", pub.get("pub_type", "short")), vid, pub.get("title", ""),
                    pub.get("url", ""), pub.get("studio_url", ""), pub.get("related_long_id", ""),
                    pub.get("publish_at", ""), "published_or_scheduled", pub.get("created_at", now),
                ),
            )
    export_to_state_file()
