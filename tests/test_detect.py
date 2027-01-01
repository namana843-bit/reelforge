from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from helpers import make_frame, text_box
from reelforge.config import Settings
from reelforge.detect import (
    Box,
    SampleDetection,
    candidate_for_frame,
    compute_edge_density,
    match_handle_in_data,
    ocr_data_text,
    score_handle_candidate,
)
from reelforge.ffmpeg_io import VideoInfo


def make_ocr_data(words: list[tuple[Any, ...]]) -> dict[str, list[Any]]:
    keys = [
        "text",
        "conf",
        "left",
        "top",
        "width",
        "height",
        "block_num",
        "par_num",
        "line_num",
        "word_num",
    ]
    data: dict[str, list[Any]] = {key: [] for key in keys}
    for index, item in enumerate(words):
        text, conf, left, top, width, height = item[:6]
        line = item[6] if len(item) > 6 else 0
        block = item[7] if len(item) > 7 else 1
        par = item[8] if len(item) > 8 else 1
        data["text"].append(text)
        data["conf"].append(conf)
        data["left"].append(left)
        data["top"].append(top)
        data["width"].append(width)
        data["height"].append(height)
        data["block_num"].append(block)
        data["par_num"].append(par)
        data["line_num"].append(line)
        data["word_num"].append(index + 1)
    return data


def test_detects_single_token_and_records_box() -> None:
    data = make_ocr_data([("@oldhandle", 92, 63, 707, 271, 39)])
    match = match_handle_in_data(
        data,
        "@oldhandle",
        threshold=0.72,
        min_conf=15,
        frame_w=540,
        frame_h=960,
    )
    assert match is not None
    assert match.box == Box(63, 707, 271, 39)
    assert match.score == 1.0
    assert match.text == "@oldhandle"
    assert match.ocr_text == "@oldhandle"
    assert match.confidence == pytest.approx(92.0)


def test_fuzzy_match_accepts_ocr_typo() -> None:
    data = make_ocr_data([("@oldhand1e", 74, 63, 707, 271, 39)])
    match = match_handle_in_data(data, "oldhandle", threshold=0.72, min_conf=15)
    assert match is not None
    assert match.box == Box(63, 707, 271, 39)
    assert 0.72 <= match.score < 1.0


def test_split_tokens_are_joined_and_boxes_are_unioned() -> None:
    data = make_ocr_data(
        [
            ("@old", 34, 188, 696, 71, 27, 0),
            ("handle", 95, 274, 692, 121, 38, 0),
        ]
    )
    match = match_handle_in_data(data, "@old_handle", threshold=0.72, min_conf=15)
    assert match is not None
    assert match.score == 1.0
    assert match.text == "@old handle"
    assert match.box == Box(188, 692, 207, 38)
    assert "@old handle" in match.ocr_text


def test_underscore_handle_read_as_two_words_matches() -> None:
    data = make_ocr_data(
        [
            ("@old", 60, 100, 200, 60, 30, 0),
            ("handle", 90, 168, 200, 110, 30, 0),
        ]
    )
    match = match_handle_in_data(data, "@old_handle", threshold=0.72, min_conf=15)
    assert match is not None
    assert match.box == Box(100, 200, 178, 30)
    assert match.score == 1.0


def test_region_comes_from_the_matching_line_only() -> None:
    data = make_ocr_data(
        [
            ("Follow", 88, 62, 500, 120, 35, 0),
            ("@oldhandle", 91, 300, 800, 260, 38, 1),
        ]
    )
    match = match_handle_in_data(data, "@oldhandle", threshold=0.72, min_conf=15)
    assert match is not None
    assert match.box == Box(300, 800, 260, 38)
    assert match.ocr_text == "@oldhandle"


def test_unrelated_text_returns_no_match() -> None:
    data = make_ocr_data(
        [
            ("Follow", 88, 62, 500, 120, 35, 0),
            ("@someone_else", 91, 300, 800, 260, 38, 1),
        ]
    )
    assert match_handle_in_data(data, "@oldhandle", threshold=0.72, min_conf=15) is None
    assert score_handle_candidate("handle", "oldhandle") == pytest.approx(0.8)
    assert score_handle_candidate("old", "oldhandle") == 0.0


def test_low_confidence_fuzzy_token_is_rejected() -> None:
    data = make_ocr_data([("@oldhand1e", 5, 63, 707, 271, 39)])
    assert match_handle_in_data(data, "@oldhandle", threshold=0.72, min_conf=15) is None


def test_box_is_clipped_to_frame_bounds() -> None:
    data = make_ocr_data([("@oldhandle", 90, 500, 950, 100, 40)])
    match = match_handle_in_data(
        data,
        "@oldhandle",
        threshold=0.72,
        min_conf=15,
        frame_w=540,
        frame_h=960,
    )
    assert match is not None
    assert match.box == Box(500, 950, 40, 10)


def test_ocr_data_text_joins_non_empty_words() -> None:
    data = make_ocr_data([("Follow", 90, 0, 0, 10, 10), ("", 0, 0, 0, 0, 0), ("@oldhandle", 90, 0, 0, 10, 10)])
    assert ocr_data_text(data) == "Follow @oldhandle"


def test_edge_density_separates_caption_from_empty_frame() -> None:
    settings = Settings(_env_file=None)
    origin = (60, 700)
    caption_frame = make_frame(540, 960, 0.0, "@oldhandle", font_size=42, origin=origin)
    empty_frame = make_frame(540, 960, 0.0, None)
    box = Box(*text_box("@oldhandle", 42, origin, frame_size=(540, 960)))

    caption_density = compute_edge_density(caption_frame, box, settings)
    empty_density = compute_edge_density(empty_frame, box, settings)
    assert caption_density > settings.edge_density_threshold
    assert caption_density > 0.08
    assert empty_density < 0.005
    assert caption_density > empty_density * 20


def _video_info() -> VideoInfo:
    return VideoInfo(
        path=Path("synthetic.mp4"),
        width=540,
        height=960,
        fps_num=30,
        fps_den=1,
        fps=30.0,
        frame_count=30,
        duration=1.0,
        video_codec="h264",
        pix_fmt="yuv420p",
        has_audio=False,
        audio_codec=None,
    )


def _detection(index: int, present: bool, box: Box | None = None) -> SampleDetection:
    return SampleDetection(
        sample_index=index,
        frame_index=index * 8,
        timestamp=index / 4.0,
        present=present,
        box=box,
        score=1.0 if present else 0.0,
        matched_text="@oldhandle" if present else None,
        ocr_text="@oldhandle" if present else "",
        edge_density=0.15 if present else 0.0,
    )


def test_candidate_for_frame_falls_back_to_neighbor_until_edge_gate() -> None:
    box = Box(63, 707, 271, 39)
    detections = [
        _detection(0, False),
        _detection(1, True, box),
        _detection(2, False),
    ]
    info = _video_info()
    assert candidate_for_frame(detections, 0, info, 4.0) == detections[1]
    assert candidate_for_frame(detections, 3, info, 4.0) == detections[1]
    assert candidate_for_frame(detections, 8, info, 4.0) == detections[1]
    assert candidate_for_frame(detections, 29, info, 4.0) == detections[1]
    assert candidate_for_frame([_detection(0, False)], 0, info, 4.0) is None
    assert candidate_for_frame([], 0, info, 4.0) is None
