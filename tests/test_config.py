from __future__ import annotations

import json
from pathlib import Path

import pytest

from reelforge.config import (
    ConfigError,
    Settings,
    handle_compact,
    load_settings,
    normalize_handle,
    validate_handle_pair,
)


def test_defaults_match_pipeline_spec() -> None:
    settings = Settings(_env_file=None)
    assert settings.sample_fps == 4.0
    assert settings.ocr_psm == 6
    assert settings.inpaint_radius == 6.0
    assert settings.removal_method == "telea"
    assert settings.edge_density_threshold == pytest.approx(0.035)
    assert settings.verify is True
    assert settings.max_widen_attempts == 1
    assert settings.stroke_ratio == pytest.approx(0.08)
    assert settings.port == 8000
    assert settings.max_parallel_jobs == 2
    assert settings.max_batch_files == 100
    assert settings.data_dir.parts[-2:] == ("reelforge", "jobs")


def test_normalize_handle_adds_at_and_preserves_valid_characters() -> None:
    assert normalize_handle("oldhandle") == "@oldhandle"
    assert normalize_handle("  @Old.Handle_1 ") == "@Old.Handle_1"
    assert handle_compact("@Old_Handle.1") == "oldhandle1"


@pytest.mark.parametrize(
    "value",
    ["", "   ", "@", "two words", "@@double", "bad/slash", "x" * 51],
)
def test_normalize_handle_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ConfigError):
        normalize_handle(value)


def test_validate_handle_pair_requires_different_handles() -> None:
    assert validate_handle_pair("old.handle", "new_handle") == (
        "@old.handle",
        "@new_handle",
    )
    with pytest.raises(ConfigError):
        validate_handle_pair("oldhandle", "@OLDHANDLE")
    with pytest.raises(ConfigError):
        validate_handle_pair("same", "same")


def test_json_config_overrides_defaults_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REELFORGE_INPAINT_RADIUS", "9")
    monkeypatch.setenv("REELFORGE_SAMPLE_FPS", "6")
    env_settings = Settings(_env_file=None)
    assert env_settings.inpaint_radius == 9.0
    assert env_settings.sample_fps == 6.0

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "inpaint_radius": 7.5,
                "sample_fps": 2.0,
                "removal_method": "ns",
                "fuzzy_threshold": 0.8,
                "unknown_key": "ignored",
            }
        ),
        encoding="utf-8",
    )
    settings = load_settings(config_path)
    assert settings.inpaint_radius == 7.5
    assert settings.sample_fps == 2.0
    assert settings.removal_method == "ns"
    assert settings.fuzzy_threshold == 0.8
    assert settings.verify is True
    assert settings.edge_density_threshold == pytest.approx(0.035)


def test_load_settings_applies_explicit_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"removal_method": "telea", "output_crf": 20}), encoding="utf-8")
    settings = load_settings(config_path, removal_method="median", sample_fps=8.0)
    assert settings.removal_method == "median"
    assert settings.sample_fps == 8.0
    assert settings.output_crf == 20


def test_load_settings_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config file not found"):
        load_settings(tmp_path / "missing.json")


def test_load_settings_invalid_json_raises_config_error(tmp_path: Path) -> None:
    config_path = tmp_path / "broken.json"
    config_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid JSON config"):
        load_settings(config_path)


def test_load_settings_rejects_non_object_json(tmp_path: Path) -> None:
    config_path = tmp_path / "list.json"
    config_path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON object"):
        load_settings(config_path)


def test_load_settings_validates_removal_method_and_sample_rate(tmp_path: Path) -> None:
    bad_method = tmp_path / "bad_method.json"
    bad_method.write_text(json.dumps({"removal_method": "magic"}), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(bad_method)

    bad_fps = tmp_path / "bad_fps.json"
    bad_fps.write_text(json.dumps({"sample_fps": 0.1}), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(bad_fps)


def test_parallel_job_and_batch_limits_are_configurable(tmp_path: Path) -> None:
    config_path = tmp_path / "batch.json"
    config_path.write_text(
        json.dumps({"max_parallel_jobs": 4, "max_batch_files": 500}),
        encoding="utf-8",
    )
    settings = load_settings(config_path)
    assert settings.max_parallel_jobs == 4
    assert settings.max_batch_files == 500

    for bad_config in (
        {"max_parallel_jobs": 0},
        {"max_parallel_jobs": 5},
        {"max_batch_files": 0},
        {"max_batch_files": 501},
    ):
        bad_path = tmp_path / "bad_batch.json"
        bad_path.write_text(json.dumps(bad_config), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_settings(bad_path)
