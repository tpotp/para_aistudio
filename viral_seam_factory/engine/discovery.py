from __future__ import annotations

import xml.etree.ElementTree as ET
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import requests


def fetch_reddit_trends(subreddits: list[str] | None = None, limit: int = 12) -> list[dict[str, Any]]:
    subs = subreddits or ["AnimalsBeingDerps", "ContagiousLaughter", "Unexpected", "abruptchaos"]
    items: list[dict[str, Any]] = []
    headers = {"User-Agent": "PuduEditorialRadar/1.0"}
    for sub in subs:
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}"
        try:
            resp = requests.get(url, headers=headers, timeout=12)
            if resp.status_code != 200:
                continue
            children = resp.json().get("data", {}).get("children", [])
            for ch in children:
                d = ch.get("data", {})
                if d.get("stickied"):
                    continue
                items.append({
                    "source": f"reddit:r/{sub}",
                    "title": d.get("title", ""),
                    "url": "https://www.reddit.com" + d.get("permalink", ""),
                    "media_url": d.get("url_overridden_by_dest", ""),
                    "score": int(d.get("score", 0)),
                    "is_video": bool(d.get("is_video", False)),
                })
        except Exception:
            continue
    items.sort(key=lambda x: x["score"], reverse=True)
    return items[:25]


def fetch_google_trends_rss(geo: str = "CL") -> list[dict[str, Any]]:
    url = f"https://trends.google.com/trending/rss?geo={geo}"
    results: list[dict[str, Any]] = []
    try:
        resp = requests.get(url, timeout=12)
        if resp.status_code != 200:
            return results
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[:15]:
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            results.append({"source": f"google_trends:{geo}", "title": title, "url": link, "score": 0})
    except Exception:
        pass
    return results


def fetch_youtube_most_popular(youtube_client: Any, region: str = "CL", max_results: int = 15) -> list[dict[str, Any]]:
    """
    Usa videos.list(chart='mostPopular') (solo 1 unidad de cuota, 100x más barato que search.list).
    """
    if youtube_client is None:
        return []
    req = youtube_client.videos().list(
        part="snippet,statistics",
        chart="mostPopular",
        regionCode=region,
        maxResults=max_results,
    )
    resp = req.execute()
    out: list[dict[str, Any]] = []
    for item in resp.get("items", []):
        sn = item.get("snippet", {})
        st = item.get("statistics", {})
        out.append({
            "source": f"youtube_popular:{region}",
            "video_id": item.get("id", ""),
            "title": sn.get("title", ""),
            "description": sn.get("description", ""),
            "url": f"https://www.youtube.com/watch?v={item.get('id', '')}",
            "score": int(st.get("viewCount", 0) or 0),
        })
    return out


def _duration_seconds(value: str) -> int:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value or "")
    if not match:
        return 0
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def search_youtube_candidates(
    youtube_client: Any,
    query: str,
    *,
    region: str = "CL",
    max_results: int = 25,
    famous_subscriber_limit: int | None = None,
    require_creative_commons: bool = False,
    horizontal_only: bool = True,
    minimum_seconds: int = 10,
    maximum_seconds: int | None = None,
) -> list[dict[str, Any]]:
    """Find YouTube candidates matching the query and duration, ranked by view velocity."""
    query = " ".join(query.split())
    if not query:
        return []
    if minimum_seconds < 0 or (maximum_seconds is not None and maximum_seconds < minimum_seconds):
        raise ValueError("La duración máxima debe ser mayor o igual a la mínima.")

    search_kwargs: dict[str, Any] = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "order": "relevance",
        "regionCode": region,
        "maxResults": max(1, min(max_results, 50)),
    }
    if horizontal_only and maximum_seconds is None:
        # Force 4-20+ minute videos in YouTube Search API so Shorts (< 3 min) never enter candidates.
        search_kwargs["videoDuration"] = "long" if minimum_seconds >= 1200 else "medium"
    if require_creative_commons:
        search_kwargs["videoLicense"] = "creativeCommon"
    response = youtube_client.search().list(**search_kwargs).execute()
    ids = [item.get("id", {}).get("videoId", "") for item in response.get("items", [])]
    ids = [video_id for video_id in ids if video_id]
    if not ids:
        return []

    video_response = youtube_client.videos().list(
        part="snippet,statistics,contentDetails,status",
        id=",".join(ids),
        maxResults=len(ids),
    ).execute()
    videos = video_response.get("items", [])
    channel_ids = list({item.get("snippet", {}).get("channelId", "") for item in videos})
    channel_ids = [channel_id for channel_id in channel_ids if channel_id]
    channel_response = youtube_client.channels().list(
        part="snippet,statistics",
        id=",".join(channel_ids),
        maxResults=len(channel_ids),
    ).execute() if channel_ids else {"items": []}
    channels = {item["id"]: item for item in channel_response.get("items", [])}

    now = datetime.now(timezone.utc)
    candidates: list[dict[str, Any]] = []
    for item in videos:
        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        license_name = item.get("status", {}).get("license", "")
        if require_creative_commons and license_name != "creativeCommon":
            continue
        channel = channels.get(snippet.get("channelId", ""), {})
        channel_stats = channel.get("statistics", {})
        if famous_subscriber_limit is not None:
            if "subscriberCount" not in channel_stats:
                continue
            subscribers = int(channel_stats.get("subscriberCount", 0) or 0)
            if subscribers >= famous_subscriber_limit:
                continue
        else:
            subscribers = int(channel_stats.get("subscriberCount", 0) or 0)
        duration = _duration_seconds(item.get("contentDetails", {}).get("duration", ""))
        effective_min = max(minimum_seconds, 185) if (horizontal_only and maximum_seconds is None) else minimum_seconds
        if duration < effective_min or (maximum_seconds is not None and duration > maximum_seconds):
            continue
        title_str = snippet.get("title", "")
        if horizontal_only and re.search(r"#shorts?\b|\bshorts\b", title_str, re.IGNORECASE):
            continue
        try:
            published = datetime.fromisoformat(snippet.get("publishedAt", "").replace("Z", "+00:00"))
            age_days = max(1.0, (now - published).total_seconds() / 86400)
        except (ValueError, TypeError):
            age_days = 90.0
        views = int(stats.get("viewCount", 0) or 0)
        candidates.append({
            "source": "youtube_search",
            "video_id": item.get("id", ""),
            "title": snippet.get("title", ""),
            "description": snippet.get("description", ""),
            "url": f"https://www.youtube.com/watch?v={item.get('id', '')}",
            "thumbnail": (snippet.get("thumbnails", {}).get("medium") or snippet.get("thumbnails", {}).get("default") or {}).get("url", ""),
            "channel_id": snippet.get("channelId", ""),
            "channel_name": snippet.get("channelTitle", ""),
            "subscriber_count": subscribers,
            "score": views,
            "views_per_day": round(views / age_days),
            "duration_seconds": duration,
            "published_at": snippet.get("publishedAt", ""),
            "license": "Creative Commons Attribution (CC BY)" if license_name == "creativeCommon" else "Standard YouTube",
        })
    candidates.sort(key=lambda item: (item["views_per_day"], item["score"]), reverse=True)
    return candidates
