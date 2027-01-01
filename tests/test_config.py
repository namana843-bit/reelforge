import json

import pytest

from handleswap.config import ConfigError, load_settings


def test_defaults_and_overrides(tmp_path):
    config = tmp_path / "c.json"
    config.write_text(json.dumps({
        "input": "in.mp4",
        "old_text": "@old",
        "new_text": "@new",
        "detect": {"fps": 4},
        "style": {"color": [255, 0, 0]},
        "encode": {"crf": 20},
    }))
    settings = load_settings(str(config))
    assert settings.detect.fps == 4
    assert settings.style.color == (255, 0, 0)
    assert settings.encode.crf == 20
    assert settings.inpaint.method == "auto"


def test_unknown_key_is_rejected(tmp_path):
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"nonsense": True}))
    with pytest.raises(ConfigError):
        load_settings(str(config))


def test_validation_messages(tmp_path):
    settings = load_settings(None)
    with pytest.raises(ConfigError, match="input video is required"):
        settings.validate()
    settings.input = str(tmp_path / "missing.mp4")
    with pytest.raises(ConfigError, match="not found"):
        settings.validate()


def test_resolved_output_name():
    settings = load_settings(None)
    settings.input = "/tmp/clip.mov"
    assert settings.resolved_output() == "/tmp/clip_swapped.mov"
    settings.output = "/tmp/out.mp4"
    assert settings.resolved_output() == "/tmp/out.mp4"
