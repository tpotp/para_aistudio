from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


async def _edge_tts_async(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_mp3))


def synthesize_narration(text: str, out_audio: Path, voice: str = "es-CL-LorenzoNeural", lang: str = "es") -> Path:
    """
    Genera locución original 100% gratis con Edge-TTS y fallback automático a gTTS.
    """
    clean = text.strip()
    if not clean:
        raise ValueError("Texto de narración vacío.")
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_edge_tts_async(clean, voice, out_audio))
        else:
            def run_in_thread() -> None:
                asyncio.run(_edge_tts_async(clean, voice, out_audio))

            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(run_in_thread).result()
        if out_audio.exists() and out_audio.stat().st_size > 500:
            return out_audio
    except Exception as exc:
        logger.warning("Edge-TTS falló (%s), usando fallback gTTS...", exc)

    from gtts import gTTS
    tts = gTTS(text=clean, lang=lang)
    tts.save(str(out_audio))
    return out_audio


def render_banner_overlay(
    width: int,
    height: int,
    title_text: str,
    subtitle_text: str,
    out_png: Path,
    is_short: bool = False,
) -> Path:
    """
    Genera overlay RGBA transparente con título de sección y comentario propio.
    Compatible al 100% en Windows y Kaggle sin fallas de fontconfig/drawtext.
    """
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    title_size = 56 if is_short else 44
    sub_size = 34 if is_short else 28
    font_title = _load_bold_font(title_size)
    font_sub = _load_bold_font(sub_size)

    y_top = int(height * 0.10) if is_short else int(height * 0.05)
    pad_x = 36
    pad_y = 18

    bbox_t = draw.textbbox((0, 0), title_text, font=font_title)
    tw = bbox_t[2] - bbox_t[0]
    th = bbox_t[3] - bbox_t[1]

    box_w = min(width - 60, tw + pad_x * 2)
    box_h = th + pad_y * 2 + (sub_size + 14 if subtitle_text else 0)
    x0 = (width - box_w) // 2

    draw.rounded_rectangle(
        [(x0, y_top), (x0 + box_w, y_top + box_h)],
        radius=18,
        fill=(14, 16, 28, 205),
        outline=(255, 196, 0, 235),
        width=4,
    )
    draw.text((x0 + pad_x, y_top + pad_y), title_text, font=font_title, fill=(255, 214, 10, 255))

    if subtitle_text:
        draw.text(
            (x0 + pad_x, y_top + pad_y + th + 12),
            subtitle_text,
            font=font_sub,
            fill=(245, 247, 255, 255),
        )

    img.save(str(out_png), format="PNG")
    return out_png
