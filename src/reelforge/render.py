"""Draw the replacement name with the same size, colour and position."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import Box, Color

SUPERSAMPLE = 3

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


def default_font_path() -> str:
    """Return a bold sans font that exists on this machine."""
    for candidate in _FONT_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    found = shutil.which("fc-match")
    if found:
        try:
            out = subprocess.run([found, "-f", "%{file}", "sans:bold"], capture_output=True, text=True)
            path = out.stdout.strip()
            if path and os.path.exists(path):
                return path
        except OSError:
            pass
    raise FileNotFoundError(
        "no usable font found; pass --font /path/to/font.ttf"
    )


def _luminance(color: Color) -> float:
    return 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]


@dataclass
class TextStyle:
    font_path: Optional[str] = None
    color: Optional[Color] = None           # None -> use the detected colour
    stroke_width: Optional[float] = None    # None -> derived from glyph size
    stroke_color: Optional[Color] = None    # None -> opposite of the text colour
    size_scale: float = 1.0
    align: str = "center"                   # center | left | right
    dx: int = 0
    dy: int = 0
    max_width_ratio: float = 1.1            # allowed width relative to the old box


def _measure(font: ImageFont.FreeTypeFont, text: str) -> Tuple[int, int, int, int]:
    return font.getbbox(text)


def fit_font_size(text: str, target_height: int, font_path: str,
                  max_width: Optional[int] = None) -> int:
    """Pick a font size that matches the old glyph height without outgrowing ``max_width``."""
    size = max(8, int(round(target_height)))
    font = ImageFont.truetype(font_path, size)
    for _ in range(6):
        x0, y0, x1, y1 = _measure(font, text)
        height = max(1, y1 - y0)
        new_size = max(6, int(round(size * target_height / height)))
        if abs(new_size - size) <= 1:
            break
        size = new_size
        font = ImageFont.truetype(font_path, size)
    if max_width:
        for _ in range(3):
            x0, _, x1, _ = _measure(font, text)
            width = max(1, x1 - x0)
            if width <= max_width:
                break
            size = max(6, int(size * max_width / width))
            font = ImageFont.truetype(font_path, size)
    return size


def render_name(frame: np.ndarray, box: Box, text: str,
                style: Optional[TextStyle] = None,
                detected_color: Optional[Color] = None) -> np.ndarray:
    """Composite ``text`` onto ``frame`` where the old handle used to be."""
    style = style or TextStyle()
    font_path = style.font_path or default_font_path()
    color = style.color or detected_color or (255, 255, 255)
    height, width = frame.shape[:2]

    target_height = max(8, int(round(box.h * style.size_scale)))
    max_width = int(min(width * 0.95, max(box.w * style.max_width_ratio, box.w + 8)))
    size = fit_font_size(text, target_height, font_path, max_width)

    font = ImageFont.truetype(font_path, size * SUPERSAMPLE)
    x0, y0, x1, y1 = _measure(font, text)
    text_w, text_h = x1 - x0, y1 - y0

    if style.stroke_width is None:
        stroke = max(1, int(round(size * 0.045)))
    else:
        stroke = int(round(style.stroke_width))
    stroke_color = style.stroke_color
    if stroke_color is None:
        stroke_color = (0, 0, 0) if _luminance(color) > 128 else (255, 255, 255)

    text_width_px = text_w / float(SUPERSAMPLE)
    if style.align == "left":
        left = box.x
    elif style.align == "right":
        left = box.x2 - text_width_px
    else:
        left = box.cx - text_width_px / 2.0
    top = box.cy - (text_h / (2.0 * SUPERSAMPLE))

    left += style.dx
    top += style.dy

    # Keep the name inside the frame even when it is longer than the old handle.
    if left < 2:
        left = 2
    if left + text_width_px > width - 2:
        left = max(2, width - 2 - text_width_px)

    pad = int(stroke * SUPERSAMPLE + 4 * SUPERSAMPLE)
    crop_x = int(np.floor(left)) - pad
    crop_y = int(np.floor(top)) - pad
    crop_w = int(np.ceil(text_w / SUPERSAMPLE)) + 2 * pad + 2
    crop_h = int(np.ceil(text_h / SUPERSAMPLE)) + 2 * pad + 2

    # Clip the crop to the frame, keeping the glyph origin consistent.
    src_x1, src_y1 = min(width, crop_x + crop_w), min(height, crop_y + crop_h)
    crop_x, crop_y = max(0, crop_x), max(0, crop_y)
    if src_x1 <= crop_x or src_y1 <= crop_y:
        return frame
    region = frame[crop_y:src_y1, crop_x:src_x1]

    canvas_w = (src_x1 - crop_x) * SUPERSAMPLE
    canvas_h = (src_y1 - crop_y) * SUPERSAMPLE
    layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw_x = (left - crop_x) * SUPERSAMPLE - x0
    draw_y = (top - crop_y) * SUPERSAMPLE - y0
    draw.text((draw_x, draw_y), text, font=font, fill=color + (255,),
              stroke_width=int(stroke * SUPERSAMPLE),
              stroke_fill=stroke_color + (255,))

    layer = layer.resize((src_x1 - crop_x, src_y1 - crop_y), Image.LANCZOS)
    base = Image.fromarray(region).convert("RGBA")
    composed = Image.alpha_composite(base, layer).convert("RGB")

    out = frame.copy()
    out[crop_y:src_y1, crop_x:src_x1] = np.asarray(composed)
    return out


def style_to_dict(style: TextStyle, font_path: str, size_hint: Optional[int] = None) -> dict:
    return {
        "font": font_path,
        "color": list(style.color) if style.color else None,
        "stroke_width": style.stroke_width,
        "size_scale": style.size_scale,
        "align": style.align,
        "dx": style.dx,
        "dy": style.dy,
        "font_size_px": size_hint,
    }
