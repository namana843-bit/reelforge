from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from helpers import FONT_PATH, smooth_background
from reelforge.config import Settings
from reelforge.detect import Box
from reelforge.inpaint import inpaint_frame_region, inpaint_roi
from reelforge.mask import (
    background_difference_mask,
    build_text_mask,
    crop_roi,
    feather_alpha,
    fill_glyph_holes,
)


def make_roi_caption(
    width: int = 480,
    height: int = 180,
    font_size: int = 52,
    caption: str = "@oldhandle",
    fill: tuple[int, int, int] = (255, 255, 255),
    outline: tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 3,
) -> tuple[np.ndarray, np.ndarray, Box]:
    clean = smooth_background(width, height, 0.0)
    pil = Image.fromarray(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT_PATH, font_size)
    bbox = draw.textbbox((0, 0), caption, font=font, stroke_width=stroke_width)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (width - text_width) // 2 - bbox[0]
    y = (height - text_height) // 2 - bbox[1]
    draw.text(
        (x, y),
        caption,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=outline,
    )
    image = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    box = Box((width - text_width) // 2, (height - text_height) // 2, text_width, text_height)
    return clean, image, box


def test_background_difference_mask_covers_glyphs_and_ignores_clean_background() -> None:
    settings = Settings(_env_file=None)
    clean, image, box = make_roi_caption()
    search_box = box.expand(12, 12, image.shape[1], image.shape[0])
    raw = background_difference_mask(image, search_box, settings)
    text_pixels = np.max(np.abs(image.astype(np.int16) - clean.astype(np.int16)), axis=2) > 25
    assert np.count_nonzero(text_pixels) > 500
    coverage = np.count_nonzero((raw > 0) & text_pixels) / np.count_nonzero(text_pixels)
    assert coverage > 0.95
    assert np.count_nonzero(raw) < text_pixels.size * 0.25

    clean_mask = background_difference_mask(clean, search_box, settings)
    assert np.count_nonzero(clean_mask) == 0


def test_fill_glyph_holes_fills_ring_interior() -> None:
    raw = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(raw, (60, 60), 30, 255, thickness=6)
    assert raw[60, 60] == 0
    filled = fill_glyph_holes(raw)
    assert filled[60, 60] == 255
    assert filled[60, 31] == 255
    assert filled[5, 5] == 0
    assert np.count_nonzero(filled) > np.count_nonzero(raw)


def test_build_text_mask_dilates_covers_text_and_feathers_edges() -> None:
    settings = Settings(_env_file=None)
    clean, image, box = make_roi_caption()
    mask = build_text_mask(image, box, settings)

    text_pixels = np.max(np.abs(image.astype(np.int16) - clean.astype(np.int16)), axis=2) > 25
    covered = np.count_nonzero((mask.binary > 0) & text_pixels) / np.count_nonzero(text_pixels)
    assert covered > 0.99
    assert np.count_nonzero(mask.binary) > np.count_nonzero(mask.core)
    assert mask.binary.shape == image.shape[:2]
    assert mask.alpha.max() == pytest.approx(1.0)
    assert np.count_nonzero((mask.alpha > 0.05) & (mask.alpha < 0.95)) > 0
    assert mask.search_box.x <= box.x and mask.search_box.y <= box.y
    assert mask.search_box.x2 >= box.x2 and mask.search_box.y2 >= box.y2
    assert abs(mask.glyph_height - box.h) <= 5
    assert mask.fill_luminance > 200


def test_feather_alpha_is_soft_at_boundaries() -> None:
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[20:40, 20:40] = 255
    alpha = feather_alpha(mask, 2.0)
    assert alpha[30, 30] == pytest.approx(1.0)
    assert alpha[0, 0] == pytest.approx(0.0)
    assert np.count_nonzero((alpha > 0.02) & (alpha < 0.98)) > 0


@pytest.mark.parametrize("method", ["telea", "ns", "median"])
def test_inpaint_removes_old_text_on_roi(method: str) -> None:
    settings = Settings(_env_file=None, removal_method=method)
    clean, image, box = make_roi_caption()
    mask = build_text_mask(image, box, settings)
    inpainted = inpaint_roi(image, mask, settings)

    region = (slice(box.y, box.y2), slice(box.x, box.x2))
    before_error = np.mean(
        np.abs(image[region].astype(np.float32) - clean[region].astype(np.float32))
    )
    after_error = np.mean(
        np.abs(inpainted[region].astype(np.float32) - clean[region].astype(np.float32))
    )
    assert before_error > 40
    assert after_error < before_error * 0.4
    assert after_error < 25
    assert inpainted.shape == image.shape


def test_inpaint_frame_region_only_modifies_the_roi() -> None:
    settings = Settings(_env_file=None)
    clean, image, box = make_roi_caption()
    frame = smooth_background(540, 960, 0.0)
    frame[200:380, 30:510] = image
    box_in_frame = Box(box.x + 30, box.y + 200, box.w, box.h)

    result = inpaint_frame_region(frame, box_in_frame, settings)
    assert result.frame.shape == frame.shape
    outside = np.ones(frame.shape[:2], dtype=bool)
    outside[
        result.roi_box.y : result.roi_box.y2,
        result.roi_box.x : result.roi_box.x2,
    ] = False
    assert np.array_equal(result.frame[outside], frame[outside])

    region = (
        slice(box_in_frame.y, box_in_frame.y2),
        slice(box_in_frame.x, box_in_frame.x2),
    )
    before_error = np.mean(
        np.abs(frame[region].astype(np.float32) - clean[box.y : box.y2, box.x : box.x2].astype(np.float32))
    )
    after_error = np.mean(
        np.abs(
            result.frame[region].astype(np.float32)
            - clean[box.y : box.y2, box.x : box.x2].astype(np.float32)
        )
    )
    assert after_error < before_error * 0.4


def test_widen_level_expands_search_region_and_mask() -> None:
    settings = Settings(_env_file=None)
    _, image, box = make_roi_caption()
    base = build_text_mask(image, box, settings, widen_level=0)
    widened = build_text_mask(image, box, settings, widen_level=1)
    assert widened.search_box.area > base.search_box.area
    assert np.count_nonzero(widened.binary) > np.count_nonzero(base.binary)
    assert widened.binary.shape == base.binary.shape


def test_crop_roi_returns_expected_origin_and_shape() -> None:
    settings = Settings(_env_file=None)
    frame = smooth_background(540, 960, 0.0)
    box = Box(100, 200, 200, 40)
    roi, roi_box = crop_roi(frame, box, settings)
    assert roi_box.x <= box.x and roi_box.y <= box.y
    assert roi_box.x2 >= box.x2 and roi_box.y2 >= box.y2
    assert roi.shape == (roi_box.h, roi_box.w, 3)
    assert np.array_equal(roi, frame[roi_box.y : roi_box.y2, roi_box.x : roi_box.x2])
