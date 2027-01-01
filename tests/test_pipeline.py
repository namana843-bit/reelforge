import json
import subprocess

import numpy as np
import pytest

from handleswap.config import load_settings
from handleswap.detect import detect_hits
from handleswap.ffmpeg_io import probe
from handleswap.pipeline import detect_regions, run_swap


def _streams(path):
    out = subprocess.run([
        "ffprobe", "-v", "error", "-print_format", "json", "-show_streams", path,
    ], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"]


def test_detect_reports_region(sample_video):
    settings = load_settings(None)
    settings.input = sample_video
    settings.old_text = "@oldtag"
    settings.new_text = "@newtag"
    result = detect_regions(settings)
    assert result.regions, "expected at least one region"
    region = result.regions[0]
    assert region.box.y > 300 and region.box.h > 20
    assert region.frame_count >= 10


def test_end_to_end_swap_removes_old_handle(sample_video, tmp_path):
    output = str(tmp_path / "out.mp4")
    settings = load_settings(None)
    settings.input = sample_video
    settings.old_text = "@oldtag"
    settings.new_text = "@newtag"
    settings.output = output
    settings.detect.fps = 4.0

    result = run_swap(settings)
    assert result.frames_modified > 0
    info = probe(output)
    assert info.width == 360 and info.height == 640

    # audio survives the re-encode
    kinds = [s["codec_type"] for s in _streams(output)]
    assert "audio" in kinds

    # the old handle is gone and the new one is there
    still_old = detect_hits(output, info, "@oldtag", sample_fps=4.0)
    assert still_old == []
    found_new = detect_hits(output, info, "@newtag", sample_fps=4.0)
    assert found_new, "new handle was not readable in the output"


def test_missing_text_raises(sample_video, tmp_path):
    settings = load_settings(None)
    settings.input = sample_video
    settings.old_text = "@notthere"
    settings.new_text = "@newtag"
    settings.output = str(tmp_path / "nope.mp4")
    with pytest.raises(RuntimeError, match="was not found"):
        run_swap(settings)
