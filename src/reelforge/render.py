from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import ConfigError, Settings
from .detect import Box, compute_edge_density
from .inpaint import inpaint_frame_region
from .mask import TextMask, build_text_mask, crop_roi

RGB = tuple[int, int, int]


@dataclass
class RenderStyle:
    new_handle: str
    font_path: str | None
    font_size: int
    glyph_height: int
    stroke_width: int
    fill_color: RGB
    outline_color: RGB
    anchor_box: Box
    fill_luminance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "new_handle": self.new_handle,
            "font_path": self.font_path,
            "font_size": self.font_size,
            "glyph_height": self.glyph_height,
            "stroke_width": self.stroke_width,
            "fill_color": self.fill_color,
            "fill_hex": rgb_to_hex(self.fill_color),
            "outline_color": self.outline_color,
            "outline_hex": rgb_to_hex(self.outline_color),
            "anchor_box": self.anchor_box.to_dict(),
            "fill_luminance": round(self.fill_luminance, 2),
        }


@dataclass
class FrameProcessResult:
    frame: np.ndarray
    applied: bool
    edge_density: float
    mask: TextMask | None = None


def rgb_to_hex(color: RGB) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def resolve_font_path(settings: Settings) -> str | None:
    if settings.font_path:
        explicit = Path(settings.font_path).expanduser()
        if not explicit.is_file():
            raise ConfigError(f"Configured font was not found: {explicit}")
        return str(explicit)
    for candidate in settings.font_candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path)
    fc_match = shutil.which("fc-match")
    if fc_match:
        try:
            proc = subprocess.run(
                [fc_match, "-f", "%{file}", "sans:bold"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                matched = Path(proc.stdout.strip())
                if matched.is_file():
                    return str(matched)
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(1, int(size))
    if font_path:
        return ImageFont.truetype(font_path, size)
    return ImageFont.load_default(size=size)


def text_bbox(
    font_path: str | None,
    text: str,
    font_size: int,
    stroke_width: int = 0,
) -> tuple[int, int, int, int]:
    font = load_font(font_path, font_size)
    return tuple(int(value) for value in font.getbbox(text, stroke_width=stroke_width))


def measure_text_height(
    font_path: str | None,
    text: str,
    font_size: int,
    stroke_width: int = 0,
) -> int:
    left, top, right, bottom = text_bbox(font_path, text, font_size, stroke_width)
    return max(1, bottom - top)


def fit_font_size(
    font_path: str | None,
    text: str,
    target_height: int,
    stroke_width: int = 0,
    min_size: int = 8,
    max_size: int = 512,
) -> int:
    target = max(1, int(round(target_height)))
    heights: dict[int, int] = {}

    def height_at(size: int) -> int:
        if size not in heights:
            heights[size] = measure_text_height(font_path, text, size, stroke_width)
        return heights[size]

    if height_at(min_size) >= target:
        return min_size
    if height_at(max_size) <= target:
        return max_size
    low, high = min_size, max_size
    while low < high:
        mid = (low + high + 1) // 2
        if height_at(mid) <= target:
            low = mid
        else:
            high = mid - 1
    best = low
    if best < max_size and abs(height_at(best + 1) - target) < abs(height_at(best) - target):
        best += 1
    return best


def choose_colors(fill_luminance: float) -> tuple[RGB, RGB]:
    if fill_luminance >= 128.0:
        return (255, 255, 255), (0, 0, 0)
    return (0, 0, 0), (255, 255, 255)


def build_render_style(
    frame_bgr: np.ndarray,
    box: Box,
    new_handle: str,
    settings: Settings,
    widen_level: int = 0,
) -> RenderStyle:
    clipped = box.clip(frame_bgr.shape[1], frame_bgr.shape[0])
    if clipped is None:
        raise ValueError("Detection box does not overlap the frame.")
    roi, roi_box = crop_roi(frame_bgr, clipped, settings, widen_level)
    box_in_roi = Box(
        clipped.x - roi_box.x,
        clipped.y - roi_box.y,
        clipped.w,
        clipped.h,
    )
    text_mask = build_text_mask(roi, box_in_roi, settings, widen_level)
    glyph_height = max(6, int(text_mask.glyph_height))
    stroke_width = 0
    if settings.stroke_ratio > 0:
        stroke_width = max(1, int(round(glyph_height * settings.stroke_ratio)))
    font_path = resolve_font_path(settings)
    font_size = fit_font_size(font_path, new_handle, glyph_height, stroke_width)
    fill_color, outline_color = choose_colors(text_mask.fill_luminance)
    return RenderStyle(
        new_handle=new_handle,
        font_path=font_path,
        font_size=font_size,
        glyph_height=glyph_height,
        stroke_width=stroke_width,
        fill_color=fill_color,
        outline_color=outline_color,
        anchor_box=clipped,
        fill_luminance=text_mask.fill_luminance,
    )


def render_text_layer(frame_shape: tuple[int, ...], style: RenderStyle) -> np.ndarray:
    height, width = frame_shape[:2]
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = load_font(style.font_path, style.font_size)
    bbox = tuple(
        int(value) for value in font.getbbox(style.new_handle, stroke_width=style.stroke_width)
    )
    center_x = style.anchor_box.cx
    center_y = style.anchor_box.cy
    draw_x = center_x - (bbox[0] + bbox[2]) / 2.0
    draw_y = center_y - (bbox[1] + bbox[3]) / 2.0

    left_edge = draw_x + bbox[0]
    right_edge = draw_x + bbox[2]
    if left_edge < 0:
        draw_x -= left_edge
    if right_edge > width:
        draw_x -= right_edge - width
    top_edge = draw_y + bbox[1]
    bottom_edge = draw_y + bbox[3]
    if top_edge < 0:
        draw_y -= top_edge
    if bottom_edge > height:
        draw_y -= bottom_edge - height

    draw.text(
        (int(round(draw_x)), int(round(draw_y))),
        style.new_handle,
        font=font,
        fill=(*style.fill_color, 255),
        stroke_width=style.stroke_width,
        stroke_fill=(*style.outline_color, 255),
    )
    return np.array(layer, dtype=np.uint8)


def alpha_bbox(layer_rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    alpha = layer_rgba[..., 3]
    ys, xs = np.nonzero(alpha)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def draw_handle_on_frame(frame_bgr: np.ndarray, style: RenderStyle) -> np.ndarray:
    layer = render_text_layer(frame_bgr.shape, style)
    box = alpha_bbox(layer)
    if box is None:
        return frame_bgr.copy()
    x1, y1, x2, y2 = box
    output = frame_bgr.copy()
    region = output[y1:y2, x1:x2].astype(np.float32)
    overlay_rgb = layer[y1:y2, x1:x2, :3][..., ::-1].astype(np.float32)
    alpha = (layer[y1:y2, x1:x2, 3:4].astype(np.float32)) / 255.0
    blended = region * (1.0 - alpha) + overlay_rgb * alpha
    output[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return output


def process_frame(
    frame_bgr: np.ndarray,
    box: Box,
    style: RenderStyle,
    settings: Settings,
    widen_level: int = 0,
) -> FrameProcessResult:
    density = compute_edge_density(frame_bgr, box, settings)
    if density < settings.edge_density_threshold:
        return FrameProcessResult(
            frame=frame_bgr.copy(),
            applied=False,
            edge_density=density,
        )
    inpainted = inpaint_frame_region(frame_bgr, box, settings, widen_level)
    rendered = draw_handle_on_frame(inpainted.frame, style)
    return FrameProcessResult(
        frame=rendered,
        applied=True,
        edge_density=density,
        mask=inpainted.mask,
    )
