from __future__ import annotations

import re


_PROCESSING_PREFIXES = (
    r"reeditado\s+con\s+seam\s+carving\s*:\s*",
    r"edited\s+with\s+seam\s+carving\s*:\s*",
    r"seam\s+carving\s+edit\s*:\s*",
)
_EXPLICIT = re.compile(
    r"\b(?:fuck(?:ing)?|shit|bitch(?:es)?|asshole|dick|pussy|porn|xxx|"
    r"puta(?:s)?|puto(?:s)?|mierda|ctm|conchetumare|culia(?:do|da|os|as)|"
    r"we[oó]n(?:es)?|hue[oó]n(?:es)?|pichula|chucha|follar|coger)\b",
    re.IGNORECASE,
)
_EVENT_WORDS = re.compile(r"\b(torneo|campeonato|evento|festival|concierto|championship|tournament)\b", re.I)
_MATCHUP = re.compile(r"\bvs\.?\b", re.I)
_REMOVE_TAGS = re.compile(r"\b(?:shuper\s+loco\s+edition|reeditado\s+con\s+seam\s+carving|seam\s+carving)\b", re.I)
_STOP_WORDS = {"de", "del", "en", "y", "el", "la", "los", "las", "con", "vs"}


def _readable(segment: str) -> str:
    segment = re.sub(r"\s+", " ", segment).strip(" -|:·")
    if segment.isupper() or segment.islower():
        words = segment.lower().split()
        segment = " ".join(word if word in _STOP_WORDS else word.capitalize() for word in words)
    segment = re.sub(r"\bvs\.?\b", "vs", segment, flags=re.I)
    segment = re.sub(r"\brene\b", "René", segment, flags=re.I)
    segment = re.sub(r"\bcell\b", "Cell", segment, flags=re.I)
    segment = re.sub(r"\bchile\b", "Chile", segment, flags=re.I)
    return segment


def make_sfw_title(title: str, *, is_short: bool = False, max_length: int = 99, variant_suffix: str = "") -> str:
    """Drop factory labels, censor explicit wording, and put event context first."""
    clean = str(title or "Video").strip()
    for prefix in _PROCESSING_PREFIXES:
        clean = re.sub(prefix, "", clean, flags=re.I)
    clean = _REMOVE_TAGS.sub("", clean)
    clean = _EXPLICIT.sub("", clean)
    clean = re.sub(r"\bpeleas?\s+completas?\b", "Combate completo", clean, flags=re.I)
    clean = re.sub(r"\bpeleas?\b", "Combate", clean, flags=re.I)
    clean = re.sub(r"[|–—]+", "|", clean)
    pieces = [_readable(p) for p in re.split(r"\s*(?:\||\s+-\s+)\s*", clean)]
    pieces = [re.sub(r"\s+", " ", p).strip(" -|:·") for p in pieces]
    pieces = [p for p in pieces if p]

    event = next((p for p in pieces if _EVENT_WORDS.search(p)), "")
    matchup = next((p for p in pieces if _MATCHUP.search(p)), "")
    if event and matchup and event != matchup:
        rest = [p for p in pieces if p not in {event, matchup}]
        ordered = [f"{event}: {matchup}", *rest]
    else:
        ordered = pieces or ["Video"]

    result = " | ".join(ordered)
    result = re.sub(r"\s*([,:])\s*", r"\1 ", result)
    result = re.sub(r"\s*\|\s*", " | ", result)
    result = re.sub(r"\s+", " ", result).strip(" -|:·")
    result = (result or "Video para toda la familia")[:max_length].rstrip(" -|:·")
    suffix = ""
    if variant_suffix and variant_suffix.strip().lower() not in result.lower():
        suffix += f" {variant_suffix.strip()}"
    if is_short:
        suffix += " #Shorts"
    if suffix:
        result = result[: max_length - len(suffix)].rstrip(" -|:·") + suffix
    return result
