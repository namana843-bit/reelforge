"""Shared data types for the handle-swap pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

Color = Tuple[int, int, int]


@dataclass(frozen=True)
class Box:
    """Axis-aligned pixel rectangle."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def expand(self, px: int, bounds: Optional[Tuple[int, int]] = None) -> "Box":
        """Grow the box by ``px`` on every side, clipped to (width, height)."""
        x, y = self.x - px, self.y - px
        w, h = self.w + 2 * px, self.h + 2 * px
        if bounds is not None:
            width, height = bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)
        return Box(int(x), int(y), max(1, int(w)), max(1, int(h)))

    def iou(self, other: "Box") -> float:
        ix1, iy1 = max(self.x, other.x), max(self.y, other.y)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        union = self.w * self.h + other.w * other.h - inter
        return inter / float(union)

    def center_distance(self, other: "Box") -> float:
        return ((self.cx - other.cx) ** 2 + (self.cy - other.cy) ** 2) ** 0.5

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_dict(cls, data: dict) -> "Box":
        return cls(int(data["x"]), int(data["y"]), int(data["w"]), int(data["h"]))


@dataclass
class TextHit:
    """One OCR match of the target text on a single sampled frame."""

    frame_index: int
    time: float
    text: str
    confidence: float
    box: Box

    def to_dict(self) -> dict:
        return {
            "frame": self.frame_index,
            "time": round(self.time, 3),
            "text": self.text,
            "confidence": round(self.confidence, 1),
            "box": self.box.to_dict(),
        }


@dataclass
class Region:
    """A contiguous run of frames where the target text is on screen."""

    start_frame: int
    end_frame: int
    box: Box
    text: str
    hits: int
    confidence: float
    text_color: Optional[Color] = None
    hit_start: int = 0
    hit_end: int = 0
    frames_touched: int = 0
    method_counts: dict = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return max(0, self.end_frame - self.start_frame + 1)

    def to_dict(self) -> dict:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frames": self.frame_count,
            "box": self.box.to_dict(),
            "text": self.text,
            "hits": self.hits,
            "confidence": round(self.confidence, 1),
            "text_color": list(self.text_color) if self.text_color else None,
            "frames_touched": self.frames_touched,
            "methods": dict(self.method_counts),
        }


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    has_audio: bool

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 4),
            "frame_count": self.frame_count,
            "duration": round(self.duration, 3),
            "has_audio": self.has_audio,
        }


@dataclass
class SwapResult:
    input_path: str
    output_path: str
    video: VideoInfo
    old_text: str
    new_text: str
    regions: list
    frames_processed: int
    frames_modified: int
    elapsed_seconds: float
    style: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "input": self.input_path,
            "output": self.output_path,
            "video": self.video.to_dict(),
            "old_text": self.old_text,
            "new_text": self.new_text,
            "regions": [r.to_dict() for r in self.regions],
            "frames_processed": self.frames_processed,
            "frames_modified": self.frames_modified,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "style": self.style,
        }
