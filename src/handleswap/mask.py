"""Build a pixel mask of the overlay text (glyphs plus their outline/shadow).

The mask is derived from how far each pixel inside the detected box sits from the
background just outside it. That works for white text on a bright wall, black
text on paper, and every caption that is drawn with a stroke: the stroke is high
contrast, and the glyph fill inside it is recovered by filling enclosed holes.
Picking a single "text colour" instead fails exactly in those cases, because the
same caption can be white-on-dark in one frame and white-on-white in the next.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .models import Box, Color


@dataclass
class MaskSettings:
    color_tolerance: float = 55.0   # distance from the background that counts as text
    contrast_floor: float = 12.0    # minimum local contrast, keeps flat areas out
    dilate_px: int = 3
    outline_grow_px: int = 4
    min_component_px: int = 6
    fallback_fill_ratio: float = 0.55


def _median_color(pixels: np.ndarray) -> Color:
    med = np.median(pixels.reshape(-1, 3), axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def estimate_text_color(frame: np.ndarray, box: Box, ring_px: int = 10) -> Color:
    """Guess the glyph colour: the cluster inside the box furthest from the ring."""
    height, width = frame.shape[:2]
    outer = box.expand(ring_px, (width, height))
    crop = frame[box.y:box.y2, box.x:box.x2].astype(np.float32)
    if crop.size == 0:
        return (255, 255, 255)
    ring = frame[outer.y:outer.y2, outer.x:outer.x2].astype(np.float32)
    background = _median_color(ring)
    flat = crop.reshape(-1, 3)
    distance = np.linalg.norm(flat - np.array(background, dtype=np.float32), axis=1)
    cutoff = np.percentile(distance, 85)
    candidates = flat[distance >= cutoff]
    if candidates.size == 0:
        return (255, 255, 255)
    return _median_color(candidates)


def build_mask(frame: np.ndarray, box: Box, text_color: Optional[Color] = None,
               settings: Optional[MaskSettings] = None) -> np.ndarray:
    """Return a uint8 mask (255 = overlay pixel) covering the text inside ``box``."""
    settings = settings or MaskSettings()
    height, width = frame.shape[:2]
    pad = max(settings.dilate_px, 0) + max(settings.outline_grow_px, 0) + 8
    area = box.expand(pad, (width, height))
    crop = frame[area.y:area.y2, area.x:area.x2]
    if crop.size == 0:
        return np.zeros((height, width), dtype=np.uint8)

    # Background colour: the strip of the analysis area that sits outside the box.
    inside = np.zeros(crop.shape[:2], dtype=np.uint8)
    local_box = Box(box.x - area.x, box.y - area.y, box.w, box.h).expand(2)
    inside[local_box.y:local_box.y2, local_box.x:local_box.x2] = 255
    ring_pixels = crop[inside == 0]
    if ring_pixels.size == 0:
        return np.zeros((height, width), dtype=np.uint8)
    background = np.median(ring_pixels.reshape(-1, 3).astype(np.float32), axis=0)

    crop_f = crop.astype(np.float32)
    distance = np.linalg.norm(crop_f - background, axis=2)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    kernel = int(np.clip(round(box.h * 0.6), 15, 51)) | 1
    local_bg = cv2.medianBlur(gray, kernel)
    contrast = np.abs(gray.astype(np.int16) - local_bg.astype(np.int16)).astype(np.float32)

    mask = (distance > settings.color_tolerance).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, np.where(contrast > settings.contrast_floor, 255, 0).astype(np.uint8))

    # Glyph fill inside a drawn outline is low contrast on a bright background;
    # recover it by filling holes enclosed by the high contrast stroke.
    filled = _fill_holes(mask)
    mask = cv2.bitwise_or(mask, filled)

    # Ignore anything far from the detected box (other words on the same line).
    limit = Box(box.x - area.x, box.y - area.y, box.w, box.h).expand(max(4, settings.dilate_px + 2))
    allowed = np.zeros_like(mask)
    allowed[limit.y:limit.y2, limit.x:limit.x2] = 255
    mask = cv2.bitwise_and(mask, allowed)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = _drop_specks(mask, settings.min_component_px)

    grow = max(0, settings.outline_grow_px) + max(0, settings.dilate_px)
    if grow > 0:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=grow)

    full = np.zeros((height, width), dtype=np.uint8)
    full[area.y:area.y2, area.x:area.x2] = mask

    box_area = float(box.w * box.h)
    covered = float((full[box.y:box.y2, box.x:box.x2] > 0).sum())
    if box_area > 0 and covered / box_area > settings.fallback_fill_ratio:
        # The mask swallowed the box (busy background): replace it as a block, with
        # the same growth as the normal path so strokes that poke outside the OCR
        # box (ascenders, descenders, the outline itself) go too.
        block = box.expand(grow + 2, (width, height))
        full[:] = 0
        full[block.y:block.y2, block.x:block.x2] = 255
    return full


def mask_fill_color(frame: np.ndarray, mask: np.ndarray, box: Box) -> Color:
    """Colour of the glyph fill, not its outline.

    Bold captions have more fill pixels than outline pixels, so between the
    bright and the dark side of the mask the bigger group is the fill.
    """
    height, width = frame.shape[:2]
    ring = box.expand(10, (width, height))
    ring_pixels = frame[ring.y:ring.y2, ring.x:ring.x2].reshape(-1, 3)
    background = np.median(ring_pixels.astype(np.float32), axis=0)
    bg_lum = float(0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2])

    pixels = frame[mask > 0].astype(np.float32)
    if pixels.size == 0:
        return (255, 255, 255)
    lum = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    bright = pixels[lum > bg_lum + 40]
    dark = pixels[lum < bg_lum - 40]
    if bright.size == 0 and dark.size == 0:
        return _median_color(pixels)
    if bright.shape[0] >= dark.shape[0]:
        return _median_color(bright)
    return _median_color(dark)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Return the holes enclosed by ``mask`` (flood fill from the border)."""
    height, width = mask.shape
    flood = mask.copy()
    scratch = np.zeros((height + 2, width + 2), np.uint8)
    cv2.floodFill(flood, scratch, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, holes)


def _drop_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 0:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_px:
            keep[labels == label] = 255
    return keep


def mask_coverage(mask: np.ndarray, box: Box) -> float:
    region = mask[box.y:box.y2, box.x:box.x2]
    if region.size == 0:
        return 0.0
    return float((region > 0).mean())
