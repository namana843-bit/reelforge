from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from helpers import FONT_PATH, make_frame, text_box
from reelforge.config import Settings
from reelforge.detect import Box
from reelforge.render import (
    alpha_bbox,
    build_render_style,
    choose_colors,
    draw_handle_on_frame,
    fit_font_size,
    measure_text_height,
    process_frame,
    render_text_layer,
)


def make_settings() -> Settings:
    return Settings(_env_file=None, font_path=FONT_PATH)


def caption_box(caption: str = "@oldhandle", font_size: int = 42, origin: tuple[int, int] = (60, 700)) -> Box:
    return Box(*text_box(caption, font_size, origin, frame_size=(540, 960)))


def test_choose_colors_by_brightness() -> None:
    assert choose_colors(255.0) == ((255, 255, 255), (0, 0, 0))
    assert choose_colors(128.0) == ((255, 255, 255), (0, 0, 0))
    assert choose_colors(127.9) == ((0, 0, 0), (255, 255, 255))
    assert choose_colors(0.0) == ((0, 0, 0), (255, 255, 255))


@pytest.mark.parametrize("text", ["@newhandle", "@reelforge", "@a.b_c"])
def test_fit_font_size_matches_measured_glyph_height(text: str) -> None:
    target_height = 64
    stroke_width = 4
    size = fit_font_size(FONT_PATH, text, target_height, stroke_width)
    measured = measure_text_height(FONT_PATH, text, size, stroke_width)
    assert abs(measured - target_height) <= 2
    assert size >= 8


def test_render_style_measures_bright_text_and_outline() -> None:
    settings = make_settings()
    frame = make_frame(540, 960, 0.0, "@oldhandle", font_size=42, origin=(60, 700))
    box = caption_box()
    style = build_render_style(frame, box, "@newhandle", settings)
    assert style.fill_color == (255, 255, 255)
    assert style.outline_color == (0, 0, 0)
    assert style.stroke_width >= 1
    assert abs(style.glyph_height - box.h) <= 6
    assert style.font_size >= 8
    assert style.anchor_box == box
    assert style.fill_luminance > 200


def test_render_style_switches_to_black_fill_on_light_background() -> None:
    settings = make_settings()
    base = np.full((960, 540, 3), 225, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT_PATH, 42)
    draw.text(
        (60, 700),
        "@oldhandle",
        font=font,
        fill=(0, 0, 0),
        stroke_width=3,
        stroke_fill=(255, 255, 255),
    )
    frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    box = caption_box()
    style = build_render_style(frame, box, "@newhandle", settings)
    assert style.fill_color == (0, 0, 0)
    assert style.outline_color == (255, 255, 255)
    assert style.fill_luminance < 80


def test_rendered_text_matches_glyph_height_center_and_colors() -> None:
    settings = make_settings()
    frame = make_frame(540, 960, 0.0, "@oldhandle", font_size=42, origin=(60, 700))
    box = caption_box()
    style = build_render_style(frame, box, "@newhandle", settings)
    layer = render_text_layer(frame.shape, style)
    bbox = alpha_bbox(layer)
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    rendered_height = y2 - y1
    assert abs(rendered_height - style.glyph_height) <= 2
    assert x2 > x1
    assert abs((x1 + x2) / 2.0 - box.cx) <= 1.5
    assert abs((y1 + y2) / 2.0 - box.cy) <= 1.5

    alpha = layer[..., 3]
    rgb = layer[..., :3]
    fill_pixels = np.all(rgb == np.array(style.fill_color), axis=2) & (alpha > 0)
    outline_pixels = np.all(rgb == np.array(style.outline_color), axis=2) & (alpha > 0)
    assert np.count_nonzero(fill_pixels) > 100
    assert np.count_nonzero(outline_pixels) > 100


def test_draw_handle_on_frame_centers_ink_and_preserves_far_pixels() -> None:
    settings = make_settings()
    caption = make_frame(540, 960, 0.0, "@oldhandle", font_size=42, origin=(60, 700))
    clean = make_frame(540, 960, 0.0, None)
    box = caption_box()
    style = build_render_style(caption, box, "@newhandle", settings)
    drawn = draw_handle_on_frame(clean, style)
    changed = np.any(drawn != clean, axis=2)
    ys, xs = np.nonzero(changed)
    assert xs.size > 100
    assert abs((xs.min() + xs.max()) / 2.0 - box.cx) <= 2.0
    assert abs((ys.min() + ys.max()) / 2.0 - box.cy) <= 2.0
    assert np.array_equal(drawn[:400, :], clean[:400, :])


def test_process_frame_edge_gate_leaves_empty_frame_untouched() -> None:
    settings = make_settings()
    caption_frame = make_frame(540, 960, 0.0, "@oldhandle", font_size=42, origin=(60, 700))
    empty_frame = make_frame(540, 960, 0.0, None)
    box = caption_box()
    style = build_render_style(caption_frame, box, "@newhandle", settings)

    skipped = process_frame(empty_frame, box, style, settings)
    assert skipped.applied is False
    assert skipped.edge_density < settings.edge_density_threshold
    assert np.array_equal(skipped.frame, empty_frame)

    rendered = process_frame(caption_frame, box, style, settings)
    assert rendered.applied is True
    assert rendered.edge_density > settings.edge_density_threshold
    assert rendered.mask is not None
    assert not np.array_equal(rendered.frame, caption_frame)
    assert rendered.frame.shape == caption_frame.shape
