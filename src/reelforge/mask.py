from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import Settings
from .detect import Box


@dataclass
class TextMask:
    binary: np.ndarray
    core: np.ndarray
    alpha: np.ndarray
    box: Box
    search_box: Box
    tight_box: Box | None
    glyph_height: int
    fill_luminance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": self.box.to_dict(),
            "search_box": self.search_box.to_dict(),
            "tight_box": self.tight_box.to_dict() if self.tight_box is not None else None,
            "glyph_height": self.glyph_height,
            "fill_luminance": round(self.fill_luminance, 2),
            "mask_pixels": int(np.count_nonzero(self.binary)),
        }


def estimate_background(roi_bgr: np.ndarray, kernel_size: int = 31) -> np.ndarray:
    if roi_bgr.size == 0:
        return roi_bgr.copy()
    height, width = roi_bgr.shape[:2]
    kernel = min(int(kernel_size), min(height, width))
    if kernel % 2 == 0:
        kernel -= 1
    if kernel < 3:
        return roi_bgr.copy()
    return cv2.medianBlur(roi_bgr, kernel)


def fill_glyph_holes(mask: np.ndarray) -> np.ndarray:
    if mask.size == 0 or not np.any(mask > 0):
        return np.zeros_like(mask, dtype=np.uint8)
    source = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(source, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(source, dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.where(mask > 0, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(np.where(mask > 0, 255, 0).astype(np.uint8), kernel)


def feather_alpha(mask: np.ndarray, sigma: float) -> np.ndarray:
    alpha = (mask > 0).astype(np.float32)
    if sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    return np.clip(alpha, 0.0, 1.0)


def tight_box_from_mask(mask: np.ndarray) -> Box | None:
    points = cv2.findNonZero(np.where(mask > 0, 255, 0).astype(np.uint8))
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return Box(int(x), int(y), int(width), int(height))


def mask_search_padding(box: Box, settings: Settings, widen_level: int = 0) -> tuple[int, int]:
    base = max(2, int(round(box.h * settings.mask_box_pad_ratio)))
    extra_x = int(round(box.w * settings.widen_x_ratio * widen_level))
    extra_y = int(round(box.h * settings.widen_y_ratio * widen_level))
    return base + extra_x, base + extra_y


def dilation_for_level(settings: Settings, widen_level: int = 0) -> int:
    return int(settings.mask_dilate_radius + settings.widen_dilation * widen_level)


def roi_padding(box: Box, settings: Settings, widen_level: int = 0) -> tuple[int, int]:
    base = max(settings.roi_padding_min, int(round(box.h * settings.roi_padding_ratio)))
    extra_x = int(round(box.w * settings.widen_x_ratio * widen_level))
    extra_y = int(round(box.h * settings.widen_y_ratio * widen_level))
    return base + extra_x, base + extra_y


def crop_roi(
    frame_bgr: np.ndarray,
    box: Box,
    settings: Settings,
    widen_level: int = 0,
) -> tuple[np.ndarray, Box]:
    height, width = frame_bgr.shape[:2]
    pad_x, pad_y = roi_padding(box, settings, widen_level)
    roi_box = box.expand(pad_x, pad_y, width, height)
    roi = frame_bgr[roi_box.y : roi_box.y2, roi_box.x : roi_box.x2].copy()
    return roi, roi_box


def background_difference_mask(
    roi_bgr: np.ndarray,
    search_box: Box,
    settings: Settings,
) -> np.ndarray:
    height, width = roi_bgr.shape[:2]
    clipped = search_box.clip(width, height)
    mask = np.zeros((height, width), dtype=np.uint8)
    if clipped is None:
        return mask
    background = estimate_background(roi_bgr, settings.mask_background_kernel)
    difference = np.max(cv2.absdiff(roi_bgr, background), axis=2)
    difference = cv2.GaussianBlur(difference, (3, 3), 0)
    crop = difference[clipped.y : clipped.y2, clipped.x : clipped.x2]
    if crop.size == 0 or int(crop.max()) == 0:
        return mask
    otsu_threshold, _ = cv2.threshold(
        crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = max(float(settings.mask_min_diff), float(otsu_threshold) * 0.55)
    raw_crop = np.where(crop >= threshold, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw_crop, connectivity=8)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) < 2:
            raw_crop[labels == label] = 0
    mask[clipped.y : clipped.y2, clipped.x : clipped.x2] = raw_crop
    return mask


def _core_luminance(roi_bgr: np.ndarray, core: np.ndarray, glyph_height: int) -> float:
    if not np.any(core > 0):
        return 255.0
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core_pixels = int(np.count_nonzero(core))
    preferred = max(1, int(round(glyph_height * 0.05)))
    sample = core
    for iterations in range(preferred, 0, -1):
        eroded = cv2.erode(core, kernel, iterations=iterations)
        if np.count_nonzero(eroded) >= max(20, core_pixels * 0.05):
            sample = eroded
            break
    return float(np.median(gray[sample > 0]))


def build_text_mask(
    roi_bgr: np.ndarray,
    box: Box,
    settings: Settings,
    widen_level: int = 0,
) -> TextMask:
    height, width = roi_bgr.shape[:2]
    clipped_box = box.clip(width, height)
    if clipped_box is None:
        raise ValueError("Detection box does not overlap the ROI.")
    pad_x, pad_y = mask_search_padding(clipped_box, settings, widen_level)
    search_box = clipped_box.expand(pad_x, pad_y, width, height)
    raw = background_difference_mask(roi_bgr, search_box, settings)
    filled = fill_glyph_holes(raw)
    dilation = dilation_for_level(settings, widen_level)
    binary = dilate_mask(filled, dilation)
    alpha = feather_alpha(binary, settings.mask_feather_sigma)
    tight_box = tight_box_from_mask(filled)
    glyph_height = tight_box.h if tight_box is not None else clipped_box.h
    return TextMask(
        binary=binary,
        core=filled,
        alpha=alpha,
        box=clipped_box,
        search_box=search_box,
        tight_box=tight_box,
        glyph_height=int(glyph_height),
        fill_luminance=_core_luminance(roi_bgr, filled, int(glyph_height)),
    )
