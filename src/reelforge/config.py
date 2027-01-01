from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

HANDLE_PATTERN = re.compile(r"^@[A-Za-z0-9._]{1,50}$")


class ReelForgeError(RuntimeError):
    """Base error for pipeline failures that should be shown to the user."""


class ConfigError(ReelForgeError):
    """Raised when configuration or handle input is invalid."""


def normalize_handle(value: str) -> str:
    raw = value.strip()
    if not raw:
        raise ConfigError("Handle cannot be empty.")
    if not raw.startswith("@"):
        raw = f"@{raw}"
    if not HANDLE_PATTERN.fullmatch(raw):
        raise ConfigError(
            "Handles must start with @ and contain only letters, numbers, dots, "
            "or underscores (1-50 characters)."
        )
    return raw


def handle_compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def validate_handle_pair(old_handle: str, new_handle: str) -> tuple[str, str]:
    old = normalize_handle(old_handle)
    new = normalize_handle(new_handle)
    if handle_compact(old) == handle_compact(new):
        raise ConfigError("The old and new handles must be different.")
    return old, new


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REELFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    sample_fps: float = Field(default=4.0, ge=0.5, le=30.0)
    ocr_psm: int = Field(default=6, ge=3, le=13)
    ocr_min_conf: float = Field(default=15.0, ge=0.0, le=100.0)
    ocr_upscale: float = Field(default=1.0, ge=0.5, le=4.0)
    fuzzy_threshold: float = Field(default=0.72, ge=0.0, le=1.0)

    edge_density_threshold: float = Field(default=0.035, ge=0.0, le=1.0)
    edge_canny_low: int = Field(default=60, ge=0, le=255)
    edge_canny_high: int = Field(default=160, ge=0, le=255)

    inpaint_radius: float = Field(default=6.0, gt=0.0, le=25.0)
    removal_method: str = Field(default="telea")
    mask_dilate_radius: int = Field(default=4, ge=0, le=40)
    mask_feather_sigma: float = Field(default=2.0, ge=0.0, le=20.0)
    mask_min_diff: int = Field(default=18, ge=0, le=255)
    mask_background_kernel: int = Field(default=31, ge=3, le=101)
    mask_box_pad_ratio: float = Field(default=0.08, ge=0.0, le=1.0)
    roi_padding_ratio: float = Field(default=0.35, ge=0.05, le=2.0)
    roi_padding_min: int = Field(default=16, ge=0, le=200)

    stroke_ratio: float = Field(default=0.08, ge=0.0, le=0.5)
    font_path: str | None = None
    font_candidates: list[str] = Field(
        default_factory=lambda: [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ]
    )

    verify: bool = True
    max_widen_attempts: int = Field(default=1, ge=0, le=3)
    widen_x_ratio: float = Field(default=0.12, ge=0.0, le=1.0)
    widen_y_ratio: float = Field(default=0.18, ge=0.0, le=1.0)
    widen_dilation: int = Field(default=3, ge=0, le=20)

    output_crf: int = Field(default=18, ge=0, le=51)
    output_preset: str = Field(default="medium")
    output_codec: str = "libx264"

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    tesseract_cmd: str | None = None

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    data_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "reelforge" / "jobs"
    )
    max_upload_mb: int = Field(default=300, ge=1, le=4096)
    max_batch_files: int = Field(default=100, ge=1, le=500)
    max_parallel_jobs: int = Field(default=2, ge=1, le=4)

    @field_validator("mask_background_kernel")
    @classmethod
    def _odd_background_kernel(cls, value: int) -> int:
        return value if value % 2 == 1 else value + 1

    @field_validator("output_preset")
    @classmethod
    def _valid_preset(cls, value: str) -> str:
        allowed = {
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
        }
        if value not in allowed:
            raise ValueError(f"output_preset must be one of: {', '.join(sorted(allowed))}")
        return value

    @field_validator("removal_method")
    @classmethod
    def _valid_removal_method(cls, value: str) -> str:
        allowed = {"telea", "ns", "median"}
        if value not in allowed:
            raise ValueError(f"removal_method must be one of: {', '.join(sorted(allowed))}")
        return value


def load_settings(
    config_path: str | Path | None = None,
    **overrides: Any,
) -> Settings:
    payload: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON config {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"Config file must contain a JSON object: {path}")
        payload.update(data)
    payload.update({key: value for key, value in overrides.items() if value is not None})
    try:
        return Settings(**payload)
    except Exception as exc:
        raise ConfigError(str(exc)) from exc
