import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handleswap.mask import MaskSettings, build_mask, estimate_text_color, mask_fill_color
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


def test_mask_covers_glyphs_on_a_bright_background():
    """White text on a near-white wall: the fill is low contrast, the stroke is not.

    Regression test: picking a single text colour left this case half masked and
    the old handle stayed visible under the new name.
    """
    frame = np.full((240, 480, 3), 226, dtype=np.uint8)  # bright wall
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 56)
    draw.text((90, 90), "@oldtag", font=font, fill=(255, 255, 255),
              stroke_width=4, stroke_fill=(0, 0, 0))
    frame = np.asarray(image)
    box = Box(88, 88, 260, 76)
    mask = build_mask(frame, box, None, MaskSettings())
    inside = mask[box.y:box.y2, box.x:box.x2] > 0
    assert inside.mean() > 0.35, inside.mean()
    # the middle of a glyph stem must be masked, not just its edge
    assert mask[120, 150] == 255


def test_fill_colour_is_the_glyph_colour():
    frame = _caption_frame()
    box = Box(88, 88, 260, 76)
    mask = build_mask(frame, box, None, MaskSettings())
    colour = mask_fill_color(frame, mask, box)
    assert min(colour) > 200, colour
