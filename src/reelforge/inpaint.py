from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings
from .detect import Box
from .mask import TextMask, build_text_mask, crop_roi, estimate_background


@dataclass
class InpaintResult:
    frame: np.ndarray
    mask: TextMask
    roi_box: Box
    box_in_roi: Box


def inpaint_roi(roi_bgr: np.ndarray, text_mask: TextMask, settings: Settings) -> np.ndarray:
    if settings.removal_method == "ns":
        inpainted = cv2.inpaint(
            roi_bgr,
            text_mask.binary,
            float(settings.inpaint_radius),
            cv2.INPAINT_NS,
        )
    elif settings.removal_method == "median":
        inpainted = estimate_background(roi_bgr, settings.mask_background_kernel)
    else:
        inpainted = cv2.inpaint(
            roi_bgr,
            text_mask.binary,
            float(settings.inpaint_radius),
            cv2.INPAINT_TELEA,
        )
    alpha = text_mask.alpha[..., None].astype(np.float32)
    blended = (
        roi_bgr.astype(np.float32) * (1.0 - alpha)
        + inpainted.astype(np.float32) * alpha
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def inpaint_frame_region(
    frame_bgr: np.ndarray,
    box: Box,
    settings: Settings,
    widen_level: int = 0,
) -> InpaintResult:
    height, width = frame_bgr.shape[:2]
    clipped = box.clip(width, height)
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
    inpainted_roi = inpaint_roi(roi, text_mask, settings)
    output = frame_bgr.copy()
    output[roi_box.y : roi_box.y2, roi_box.x : roi_box.x2] = inpainted_roi
    return InpaintResult(
        frame=output,
        mask=text_mask,
        roi_box=roi_box,
        box_in_roi=box_in_roi,
    )
