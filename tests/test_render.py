import numpy as np
import pytest

from handleswap.models import Box
from handleswap.render import TextStyle, fit_font_size, render_name

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


@pytest.mark.skipif(not __import__("os").path.exists(FONT), reason="font missing")
def test_font_size_matches_height_and_respects_width():
    size = fit_font_size("@new", 80, FONT)
    assert 60 <= size <= 100
    squeezed = fit_font_size("@averylonghandlename", 80, FONT, max_width=200)
    assert squeezed < size


@pytest.mark.skipif(not __import__("os").path.exists(FONT), reason="font missing")
def test_render_writes_pixels_inside_the_box():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    box = Box(100, 180, 200, 60)
    out = render_name(frame, box, "@new", TextStyle(font_path=FONT))
    changed = (out != frame).any(axis=2)
    assert changed.sum() > 500
    ys, xs = np.where(changed)
    assert xs.min() >= 0 and xs.max() < 400
    assert 140 < ys.mean() < 260


@pytest.mark.skipif(not __import__("os").path.exists(FONT), reason="font missing")
def test_render_keeps_text_inside_frame_at_edges():
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    box = Box(2, 120, 60, 40)
    out = render_name(frame, box, "@averylonghandle", TextStyle(font_path=FONT))
    assert (out != frame).any()
