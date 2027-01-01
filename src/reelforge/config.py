"""Configuration loading: JSON/YAML file plus CLI overrides."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional

from .inpaint import InpaintSettings
from .mask import MaskSettings
from .render import TextStyle


class ConfigError(ValueError):
    pass


@dataclass
class DetectSettings:
    fps: float = 2.0
    min_confidence: float = 40.0
    threshold: float = 0.72
    upscale: float = 2.0
    max_gap_seconds: float = 1.2
    pad_frames: int = 2
    presence_edge: float = 0.03   # edge density that means "the caption is here"
    region: Optional[list] = None      # [x, y, w, h] to restrict OCR


@dataclass
class EncodeConfig:
    crf: int = 18
    preset: str = "medium"
    audio: str = "copy"


@dataclass
class Settings:
    input: Optional[str] = None
    output: Optional[str] = None
    old_text: str = ""
    new_text: str = ""
    detect: DetectSettings = field(default_factory=DetectSettings)
    style: TextStyle = field(default_factory=TextStyle)
    mask: MaskSettings = field(default_factory=MaskSettings)
    inpaint: InpaintSettings = field(default_factory=InpaintSettings)
    encode: EncodeConfig = field(default_factory=EncodeConfig)
    verbose: bool = False

    def validate(self) -> None:
        if not self.input:
            raise ConfigError("input video is required (--input)")
        if not os.path.exists(self.input):
            raise ConfigError(f"input video not found: {self.input}")
        if not self.old_text:
            raise ConfigError("the handle to remove is required (--old)")
        if not self.new_text:
            raise ConfigError("the replacement name is required (--new)")
        if self.detect.fps <= 0:
            raise ConfigError("detect.fps must be positive")
        if self.encode.crf < 0 or self.encode.crf > 51:
            raise ConfigError("encode.crf must be between 0 and 51")
        if self.inpaint.method not in ("auto", "plate", "cv2"):
            raise ConfigError("inpaint.method must be auto, plate or cv2")
        if self.style.align not in ("center", "left", "right"):
            raise ConfigError("style.align must be center, left or right")
        if self.detect.region is not None and len(self.detect.region) != 4:
            raise ConfigError("detect.region must be [x, y, w, h]")

    def resolved_output(self) -> str:
        if self.output:
            return self.output
        root, ext = os.path.splitext(self.input)
        return f"{root}_swapped{ext or '.mp4'}"


def _apply_dataclass(target: Any, data: Dict[str, Any], prefix: str = "") -> None:
    known = {f.name: f for f in fields(target)}
    for key, value in data.items():
        if key not in known:
            raise ConfigError(f"unknown config key: {prefix}{key}")
        current = getattr(target, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _apply_dataclass(current, value, prefix=f"{prefix}{key}.")
        elif key in ("color", "stroke_color") and isinstance(value, (list, tuple)):
            setattr(target, key, tuple(int(v) for v in value))
        else:
            setattr(target, key, value)


def load_settings(path: Optional[str]) -> Settings:
    settings = Settings()
    if not path:
        return settings
    if not os.path.exists(path):
        raise ConfigError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = handle.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ConfigError("PyYAML is needed for YAML configs; use JSON instead") from exc
        data = yaml.safe_load(raw) or {}
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ConfigError("config root must be an object")
    _apply_dataclass(settings, data)
    return settings
