"""Estimate the text colour inside a detected box and build a pixel mask."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .models import Box, Color


@dataclass
class MaskSettings:
    color_tolerance: float = 70.0
    contrast_floor: float = 12.0
    dilate_px: int = 2
    outline_grow_px: int = 4
    outline_min_diff: float = 40.0
    min_component_px: int = 6
    fallback_fill_ratio: float = 0.55


def _median_color(pixels: np.ndarray) -> Color:
    med = np.median(pixels.reshape(-1, 3), axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def estimate_text_color(frame: np.ndarray, box: Box, ring_px: int = 8) -> Color:
    """Guess the glyph colour by comparing the box interior with a ring around it."""
    height, width = frame.shape[:2]
    outer = box.expand(ring_px, (width, height))
    crop = frame[box.y:box.y2, box.x:box.x2].astype(np.float32)
    if crop.size == 0:
        return (255, 255, 255)
    ring = frame[outer.y:outer.y2, outer.x:outer.x2].astype(np.float32)
    background = _median_color(ring)

    flat = crop.reshape(-1, 3)
    distance = np.linalg.norm(flat - np.array(background, dtype=np.float32), axis=1)
    if distance.size == 0:
        return (255, 255, 255)
    cutoff = np.percentile(distance, 90)
    candidates = flat[distance >= cutoff]
    if candidates.size == 0:
        return (255, 255, 255)
    text_color = _median_color(candidates)
    if np.linalg.norm(np.array(text_color, np.float32) - np.array(background, np.float32)) < 25:
        # The box interior is uniform: assume the usual caption style (white glyphs).
        luminance = 0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2]
        text_color = (255, 255, 255) if luminance < 128 else (0, 0, 0)
    return text_color


def build_mask(frame: np.ndarray, box: Box, text_color: Color,
               settings: Optional[MaskSettings] = None) -> np.ndarray:
    """Return a uint8 mask (255 = text pixel) covering the glyphs inside ``box``."""
    settings = settings or MaskSettings()
    height, width = frame.shape[:2]
    pad = max(settings.dilate_px, 0) + max(settings.outline_grow_px, 0) + 8
    area = box.expand(pad, (width, height))
    crop = frame[area.y:area.y2, area.x:area.x2]
    if crop.size == 0:
        return np.zeros((height, width), dtype=np.uint8)

    crop_f = crop.astype(np.float32)
    distance = np.linalg.norm(crop_f - np.array(text_color, dtype=np.float32), axis=2)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # The background estimate must be wider than the glyph stroke, otherwise the
    # inside of a thick letter looks like "background" and never gets masked.
    kernel = int(np.clip(round((box.h) * 0.6), 15, 51)) | 1
    local_bg = cv2.medianBlur(gray, kernel)
    contrast = np.abs(gray.astype(np.int16) - local_bg.astype(np.int16)).astype(np.float32)

    strong = distance < settings.color_tolerance * 0.6
    weak = (distance < settings.color_tolerance) & (contrast > settings.contrast_floor)
    core = (strong | weak).astype(np.uint8) * 255

    # Ignore glyph-like pixels far from the detected box (other words on the line).
    inside = np.zeros_like(core)
    local_box = Box(box.x - area.x, box.y - area.y, box.w, box.h).expand(4)
    inside[local_box.y:local_box.y2, local_box.x:local_box.x2] = 255
    core = cv2.bitwise_and(core, inside)
    core = _drop_specks(core, settings.min_component_px)

    # Captions are usually drawn with a dark outline or drop shadow. Leaving the
    # outline behind means inpainting pulls its colour into the hole, so find the
    # outline colour around the glyphs and mask it too.
    outline = _outline_mask(crop, core, area, box, settings)
    if outline is not None:
        core = cv2.bitwise_or(core, outline)

    mask = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if settings.dilate_px > 0:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=settings.dilate_px)

    full = np.zeros((height, width), dtype=np.uint8)
    full[area.y:area.y2, area.x:area.x2] = mask
    ratio = float((full > 0).mean())
    if ratio > settings.fallback_fill_ratio:
        # Mask swallowed the box (low-contrast or busy background): fill it all.
        full[:] = 0
        full[box.y:box.y2, box.x:box.x2] = 255
    return full


def _drop_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 0:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_px:
            keep[labels == label] = 255
    return keep


def _outline_mask(crop: np.ndarray, core: np.ndarray, area: Box, box: Box,
                  settings: "MaskSettings"):
    """Mask the stroke/shadow drawn around the glyphs, if there is one."""
    grow = max(1, settings.outline_grow_px)
    kernel = np.ones((3, 3), np.uint8)
    ring = cv2.dilate(core, kernel, iterations=grow) & cv2.bitwise_not(core)
    if int((ring > 0).sum()) < 20:
        return None
    ring_color = np.median(crop[ring > 0].reshape(-1, 3), axis=0)

    # Background sample: the outermost strip of the analysis area, which sits
    # well outside any outline the caption was drawn with.
    border = np.concatenate([
        crop[0:3].reshape(-1, 3), crop[-3:].reshape(-1, 3),
        crop[:, 0:3].reshape(-1, 3), crop[:, -3:].reshape(-1, 3),
    ])
    background = np.median(border, axis=0)
    if np.linalg.norm(ring_color - background) < settings.outline_min_diff:
        return None

    # Only the thin band right around the glyphs can be outline: anything further
    # out is background that happens to share the outline colour.
    distance = np.linalg.norm(crop.astype(np.float32) - ring_color.astype(np.float32), axis=2)
    outline = ((distance < settings.color_tolerance) & (ring > 0)).astype(np.uint8) * 255
    return _drop_specks(outline, settings.min_component_px)


def mask_coverage(mask: np.ndarray, box: Box) -> float:
    region = mask[box.y:box.y2, box.x:box.x2]
    if region.size == 0:
        return 0.0
    return float((region > 0).mean())
