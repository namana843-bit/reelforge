import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handleswap.mask import MaskSettings, build_mask, estimate_text_color
from handleswap.models import Box


def _caption_frame():
    frame = np.full((240, 480, 3), 90, dtype=np.uint8)
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 56)
    draw.text((90, 90), "@oldtag", font=font, fill=(255, 255, 255),
              stroke_width=4, stroke_fill=(0, 0, 0))
    return np.asarray(image)


def test_estimates_white_text_colour():
    frame = _caption_frame()
    box = Box(88, 88, 260, 76)
    color = estimate_text_color(frame, box)
    assert min(color) > 200, color


def test_mask_covers_glyphs_but_not_background():
    frame = _caption_frame()
    box = Box(88, 88, 260, 76)
    color = estimate_text_color(frame, box)
    mask = build_mask(frame, box, color, MaskSettings(dilate_px=1))
    inside = mask[box.y:box.y2, box.x:box.x2] > 0
    assert inside.mean() > 0.15          # glyphs and their outline are covered
    assert mask[0:40, 0:40].sum() == 0   # far away from the text stays untouched


def test_fallback_fills_whole_box_when_mask_explodes():
    frame = np.full((200, 400, 3), 255, dtype=np.uint8)  # text colour == background
    box = Box(50, 50, 200, 60)
    mask = build_mask(frame, box, (255, 255, 255), MaskSettings(fallback_fill_ratio=0.1))
    assert (mask[box.y:box.y2, box.x:box.x2] > 0).all()
