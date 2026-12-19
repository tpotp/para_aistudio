from __future__ import annotations

import json
import http.client
import logging
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient import discovery, errors, http as media_http
import httplib2

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

RETRIABLE_STATUS = (500, 502, 503, 504)


def load_youtube_service(
    token_path: Optional[Path] = None,
    token_json_str: Optional[str] = None,
) -> Any:
    info = None
    access_token = ""
    if token_json_str:
        try:
            info = json.loads(token_json_str)
        except json.JSONDecodeError:
            access_token = token_json_str.strip()
    elif token_path and token_path.exists():
        info = json.loads(token_path.read_text(encoding="utf-8"))
    elif os.environ.get("YOUTUBE_TOKEN_JSON"):
        token_value = os.environ["YOUTUBE_TOKEN_JSON"].strip()
        try:
            info = json.loads(token_value)
        except json.JSONDecodeError:
            access_token = token_value

    if not info and not access_token:
        raise RuntimeError("Falta token OAuth de YouTube (token.json o YOUTUBE_TOKEN_JSON).")

    if access_token:
        if not access_token.startswith("ya29.") or any(ch.isspace() for ch in access_token):
            raise RuntimeError("YOUTUBE_TOKEN_JSON debe ser credencial OAuth JSON o un access token de Google.")
        raise RuntimeError(
            "YOUTUBE_TOKEN_JSON contiene solo un access token, que vence y no se puede renovar. "
            "Guarda el JSON OAuth completo de YouTube con refresh_token, token_uri, client_id y client_secret en Kaggle Secrets."
        )
    else:
        required_refresh_fields = ("refresh_token", "token_uri", "client_id", "client_secret")
        missing_fields = [field for field in required_refresh_fields if not info.get(field)]
        if missing_fields:
            raise RuntimeError(
                "YOUTUBE_TOKEN_JSON no es renovable: faltan campos OAuth requeridos "
                f"({', '.join(missing_fields)}). Guarda el JSON OAuth completo en Kaggle Secrets."
            )
        creds = Credentials.from_authorized_user_info(info, SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            if token_path:
                token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise RuntimeError("Token OAuth expirado sin refresh_token válido. Re-autentica con setup_oauth_local.py.")

    return discovery.build("youtube", "v3", credentials=creds)


def get_channel_history(youtube: Any, max_pages: int = 4) -> dict[str, Any]:
    """
    Lee videos ya subidos en el propio canal (solo ~2-5 unidades de cuota)
    para evitar duplicar publicaciones o reutilizar clips ya publicados.
    """
    ch_resp = youtube.channels().list(part="id,snippet,contentDetails", mine=True).execute()
    items = ch_resp.get("items", [])
    if not items:
        raise RuntimeError("No se encontró canal de YouTube para la cuenta autenticada.")

    ch = items[0]
    uploads_pl = ch["contentDetails"]["relatedPlaylists"]["uploads"]
    videos: list[dict[str, str]] = []
    used_hashes: set[str] = set()
    page_token: Optional[str] = None

    for _ in range(max_pages):
        pl_resp = youtube.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_pl,
            maxResults=50,
            pageToken=page_token,
        ).execute()
        for it in pl_resp.get("items", []):
            sn = it.get("snippet", {})
            desc = sn.get("description", "")
            vid = it.get("contentDetails", {}).get("videoId", "")
            videos.append({
                "video_id": vid,
                "title": sn.get("title", ""),
                "published_at": sn.get("publishedAt", ""),
            })
            for m in re.findall(r"\[clip:([a-zA-Z0-9_-]{6,32})\]", desc):
                used_hashes.add(m)
            for m in re.findall(r"\[batch:([a-zA-Z0-9_-]{6,32})\]", desc):
                used_hashes.add(m)

        page_token = pl_resp.get("nextPageToken")
        if not page_token:
            break

    return {
        "channel_id": ch["id"],
        "channel_title": ch["snippet"]["title"],
        "videos": videos,
        "used_hashes": used_hashes,
    }


def get_recent_videos_details(youtube: Any, video_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch live privacyStatus, uploadStatus, and publishAt for recent videos (1 quota unit)."""
    ids = [vid for vid in video_ids[:15] if vid]
    if not ids:
        return {}
    resp = youtube.videos().list(part="snippet,status", id=",".join(ids)).execute()
    details: dict[str, dict[str, Any]] = {}
    for item in resp.get("items", []):
        st = item.get("status", {})
        details[item["id"]] = {
            "privacy_status": st.get("privacyStatus", ""),
            "upload_status": st.get("uploadStatus", ""),
            "publish_at": st.get("publishAt", ""),
        }
    return details


def count_uploads_last_24h(videos: list[dict[str, str]]) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    cnt = 0
    for v in videos:
        ts = v.get("published_at")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt >= cutoff:
                cnt += 1
        except Exception:
            continue
    return cnt


def upload_video_with_thumbnail(
    youtube: Any,
    video_file: Path,
    title: str,
    description: str,
    tags: list[str],
    category_id: str = "23",
    privacy_status: str = "private",
    publish_at_iso: Optional[str] = None,
    contains_synthetic_media: bool = False,
    thumbnail_file: Optional[Path] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> dict[str, str]:
    """
    Sube video por protocolo resumable (chunks 4 MB).
    Respeta reglas nov 2026:
      - paidProductPlacementDetails.hasPaidProductPlacement = False explícito
      - Si publishAt está definido, privacyStatus DEBE ser 'private'
      - thumbnails.set funciona también para Shorts (nov 3, 2026)
    """
    status_obj: dict[str, Any] = {
        "privacyStatus": "private" if publish_at_iso else privacy_status,
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": bool(contains_synthetic_media),
    }
    description = str(description or "").replace("<", "").replace(">", "").strip()
    title = str(title or "Video").replace("<", "").replace(">", "").strip() or "Video"
    if len(description) > 4900:
        raise ValueError("La descripción original más los créditos supera el límite seguro; no se publicará recortada.")
    if publish_at_iso:
        status_obj["publishAt"] = publish_at_iso

    body = {
        "snippet": {
            "title": title[:99],
            "description": description,
            "tags": tags[:20],
            "categoryId": category_id,
        },
        "status": status_obj,
        "paidProductPlacementDetails": {
            "hasPaidProductPlacement": False,
        },
    }

    media = media_http.MediaFileUpload(
        str(video_file),
        mimetype="video/mp4",
        chunksize=4 * 1024 * 1024,
        resumable=True,
    )
    req = youtube.videos().insert(part="snippet,status,paidProductPlacementDetails", body=body, media_body=media)

    response = None
    retry = 0
    while response is None:
        try:
            status, response = req.next_chunk()
            if status:
                progress = status.progress() * 100.0
                logger.info("Subida YouTube %.1f%%", progress)
                if progress_callback:
                    progress_callback(progress)
        except errors.HttpError as err:
            if err.resp.status in RETRIABLE_STATUS and retry < 8:
                retry += 1
                time.sleep(random.random() * (2 ** retry))
            else:
                raise
        except (OSError, TimeoutError, ConnectionError, http.client.HTTPException, httplib2.HttpLib2Error):
            if retry >= 8:
                raise
            retry += 1
            time.sleep(random.random() * (2 ** retry))

    video_id = response["id"]
    logger.info("Video subido con éxito: https://youtu.be/%s", video_id)
    if progress_callback:
        progress_callback(100.0)

    thumb_ok = False
    if thumbnail_file and thumbnail_file.exists():
        # Breve espera para que YouTube registre el recurso antes de thumbnails.set
        time.sleep(3)
        for attempt in range(3):
            try:
                youtube.thumbnails().set(
                    videoId=video_id,
                    media_body=media_http.MediaFileUpload(str(thumbnail_file), mimetype="image/jpeg"),
                ).execute()
                thumb_ok = True
                break
            except Exception as exc:
                logger.warning("Intento %d de miniatura falló: %s", attempt + 1, exc)
                time.sleep(4)

    return {
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "thumbnail_applied": str(thumb_ok),
    }
