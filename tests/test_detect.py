import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handleswap.detect import _normalise, match_target, ocr_words

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _frame(text, size=(720, 320), origin=(40, 120), font_size=64):
    image = Image.new("RGB", size, (18, 18, 18))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, font_size)
    draw.text(origin, text, font=font, fill=(255, 255, 255))
    return np.asarray(image)


def test_normalise_strips_handle_punctuation():
    assert _normalise("@Film_Yard") == "filmyard"
    assert _normalise("@film yard") == "filmyard"


def test_ocr_finds_handle_in_a_sentence():
    words = ocr_words(_frame("follow @oldtag for more"))
    found = match_target(words, "@oldtag")
    assert found is not None
    text, conf, box = found
    assert "oldtag" in text.lower()
    assert box.w > 40 and box.h > 20


def test_ocr_ignores_unrelated_text():
    words = ocr_words(_frame("subscribe for more clips"))
    assert match_target(words, "@oldtag") is None


def test_handle_glued_to_next_word_still_matches():
    words = ocr_words(_frame("@oldtagformore"))
    assert match_target(words, "@oldtag") is not None
