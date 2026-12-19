from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _score_frame(frame_bgr: np.ndarray, face_cascade: cv2.CascadeClassifier | None) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())
    brightness = float(gray.mean())

    # Penalizar frames muy oscuros o quemados
    if brightness < 25 or brightness > 235:
        return 0.0

    face_bonus = 0.0
    if face_cascade is not None:
        small = cv2.resize(gray, (320, 180))
        faces = face_cascade.detectMultiScale(small, 1.2, 4, minSize=(20, 20))
        if len(faces) > 0:
            face_bonus = 180.0 * min(3, len(faces))

    return sharpness * 0.45 + contrast * 2.2 + saturation * 0.8 + face_bonus


def select_best_frame(video_path: Path, sample_count: int = 24) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise RuntimeError(f"No se pudo leer frames de {video_path}")

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        cascade = None

    indices = np.linspace(max(1, int(total * 0.08)), max(2, int(total * 0.92)), num=min(sample_count, total), dtype=int)
    best_score = -1.0
    best_frame: np.ndarray | None = None

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        sc = _score_frame(frame, cascade)
        if sc > best_score:
            best_score = sc
            best_frame = frame

    cap.release()
    if best_frame is None:
        raise RuntimeError("No se encontró un frame válido para miniatura.")
    return best_frame


def _load_impact_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _wrap_headline(draw: ImageDraw.ImageDraw, words: list[str], font: ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def generate_viral_thumbnail(
    video_path: Path,
    headline: str,
    out_jpg: Path,
    size: Tuple[int, int] = (1280, 720),
) -> Path:
    """
    Crea miniatura de alto contraste (< 2 MB) apta para Horizontal (1280x720) o Short (1080x1920).
    """
    frame = select_best_frame(video_path)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS).convert("RGBA")

    # Degradado inferior para legibilidad
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    w, h = size
    for y in range(int(h * 0.45), h):
        alpha = int(215 * ((y - h * 0.45) / max(1.0, h * 0.55)))
        odraw.line([(0, y), (w, y)], fill=(10, 10, 18, alpha))

    # Borde llamativo amarillo/magenta
    odraw.rectangle([(6, 6), (w - 7, h - 7)], outline=(255, 208, 0, 255), width=10)
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)
    words = headline.upper().strip().split()
    # Máximo 2 líneas cortas y gigantes
    vertical = h > w
    max_width = int(w * 0.90)
    max_lines = 4 if vertical else 3
    max_text_h = int(h * (0.24 if vertical else 0.34))
    font_size = int(h * 0.13) if not vertical else int(w * 0.11)
    line_gap = 8
    lines: list[str] = []
    while font_size >= 36:
        font = _load_impact_font(font_size)
        lines = _wrap_headline(draw, words, font, max_width)
        bbox = font.getbbox("Ag")
        line_height = max(1, bbox[3] - bbox[1])
        line_gap = max(6, font_size // 10)
        total_text_h = len(lines) * line_height + max(0, len(lines) - 1) * line_gap
        if len(lines) <= max_lines and total_text_h <= max_text_h:
            break
        font_size -= 2

    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and draw.textlength(last + "…", font=font) > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    bbox = font.getbbox("Ag")
    line_height = max(1, bbox[3] - bbox[1])
    total_text_h = len(lines) * line_height + max(0, len(lines) - 1) * line_gap
    y_cursor = h - total_text_h - int(h * 0.07)

    for line in lines:
        tw = draw.textlength(line, font=font)
        tx = max(0, (w - int(tw)) // 2)
        draw.text((tx, y_cursor), line, font=font, fill=(255, 224, 24, 255), stroke_width=4, stroke_fill=(0, 0, 0, 255))
        y_cursor += line_height + line_gap

    final_rgb = img.convert("RGB")
    quality = 94
    while quality >= 70:
        final_rgb.save(str(out_jpg), format="JPEG", quality=quality, optimize=True)
        if out_jpg.stat().st_size <= 1_900_000:
            break
        quality -= 6
    return out_jpg
