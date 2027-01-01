from handleswap.models import Box


def test_expand_clips_to_frame():
    box = Box(10, 10, 20, 20)
    grown = box.expand(8, (100, 100))
    assert (grown.x, grown.y, grown.w, grown.h) == (2, 2, 36, 36)
    clipped = Box(2, 2, 10, 10).expand(8, (100, 100))
    assert (clipped.x, clipped.y) == (0, 0)


def test_iou_and_center_distance():
    a = Box(0, 0, 10, 10)
    b = Box(5, 5, 10, 10)
    assert 0.1 < a.iou(b) < 0.2
    assert a.iou(a) == 1.0
    assert a.iou(Box(100, 100, 10, 10)) == 0.0
    assert a.center_distance(Box(0, 20, 10, 10)) == 20.0


def test_roundtrip_dict():
    box = Box(1, 2, 3, 4)
    assert Box.from_dict(box.to_dict()) == box
