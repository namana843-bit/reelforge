"""Remove masked pixels: clean-plate copy first, spatial inpainting as fallback."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .models import Box


@dataclass
class InpaintSettings:
    method: str = "auto"          # auto | plate | cv2
    cv2_radius: int = 4
    feather_px: int = 2
    plate_max_diff: float = 14.0  # mean abs diff (0-255) allowed for a plate match


def _plate_is_usable(frame: np.ndarray, plate: np.ndarray, box: Box, mask: np.ndarray,
                     max_diff: float) -> bool:
    """Compare frame and plate on the *known* pixels around the text."""
    height, width = frame.shape[:2]
    outer = box.expand(6, (width, height))
    region_frame = frame[outer.y:outer.y2, outer.x:outer.x2].astype(np.float32)
    region_plate = plate[outer.y:outer.y2, outer.x:outer.x2].astype(np.float32)
    known = mask[outer.y:outer.y2, outer.x:outer.x2] == 0
    if known.sum() < 32:
        return False
    diff = np.abs(region_frame - region_plate).mean(axis=2)[known]
    return float(diff.mean()) < max_diff


def fill_region(frame: np.ndarray, mask: np.ndarray, box: Box,
                plate: Optional[np.ndarray] = None,
                settings: Optional[InpaintSettings] = None) -> tuple:
    """Return (repaired_frame, method_used).

    Work happens inside a small region of interest around ``box`` so long videos
    stay fast: inpainting and feathering a full 1080x1920 frame per frame is the
    single most expensive step otherwise.
    """
    settings = settings or InpaintSettings()
    height, width = frame.shape[:2]
    margin = settings.cv2_radius * 4 + 10
    roi = box.expand(margin, (width, height))
    roi_mask = np.ascontiguousarray(mask[roi.y:roi.y2, roi.x:roi.x2])
    if not roi_mask.any():
        return frame, "none"

    roi_frame = frame[roi.y:roi.y2, roi.x:roi.x2]
    use_plate = (settings.method in ("auto", "plate") and plate is not None
                 and _plate_is_usable(frame, plate, box, mask, settings.plate_max_diff))

    if use_plate:
        roi_plate = plate[roi.y:roi.y2, roi.x:roi.x2]
        repaired = roi_frame.copy()
        repaired[roi_mask > 0] = roi_plate[roi_mask > 0]
        method = "plate"
    elif settings.method == "plate":
        return frame, "skipped"
    else:
        bgr = cv2.cvtColor(roi_frame, cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, roi_mask, settings.cv2_radius, cv2.INPAINT_TELEA)
        repaired = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
        method = "inpaint"

    blended = _feather(original=roi_frame, repaired=repaired, mask=roi_mask,
                       feather_px=settings.feather_px)
    out = frame.copy()
    out[roi.y:roi.y2, roi.x:roi.x2] = blended
    return out, method


def _feather(original: np.ndarray, repaired: np.ndarray, mask: np.ndarray,
             feather_px: int) -> np.ndarray:
    """Blend the repair in softly so the patch edge does not show."""
    if feather_px <= 0:
        alpha = (mask > 0).astype(np.float32)
    else:
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0),
                                 sigmaX=max(1.0, feather_px))
        alpha = np.clip(alpha * 1.6, 0.0, 1.0)
    alpha = alpha[..., None]
    blended = repaired.astype(np.float32) * alpha + original.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)
