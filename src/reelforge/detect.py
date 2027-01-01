from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import pytesseract
from PIL import Image

from .config import ReelForgeError, Settings, handle_compact
from .ffmpeg_io import VideoInfo, sample_video_frames


class DetectError(ReelForgeError):
    """Raised when OCR cannot run or sampled frames cannot be read."""


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w <= 0 or self.h <= 0:
            raise ValueError("Box width and height must be positive.")

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    def clip(self, frame_w: int, frame_h: int) -> Box | None:
        x1 = max(0, min(self.x, frame_w))
        y1 = max(0, min(self.y, frame_h))
        x2 = max(0, min(self.x2, frame_w))
        y2 = max(0, min(self.y2, frame_h))
        if x2 <= x1 or y2 <= y1:
            return None
        return Box(x1, y1, x2 - x1, y2 - y1)

    def expand(
        self,
        dx: int,
        dy: int,
        frame_w: int | None = None,
        frame_h: int | None = None,
    ) -> Box:
        x1 = self.x - dx
        y1 = self.y - dy
        x2 = self.x2 + dx
        y2 = self.y2 + dy
        if frame_w is not None:
            x1 = max(0, x1)
            x2 = min(frame_w, x2)
        if frame_h is not None:
            y1 = max(0, y1)
            y2 = min(frame_h, y2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Expanded box is empty.")
        return Box(x1, y1, x2 - x1, y2 - y1)

    @classmethod
    def union(cls, boxes: Sequence[Box]) -> Box:
        if not boxes:
            raise ValueError("Cannot union an empty list of boxes.")
        x1 = min(box.x for box in boxes)
        y1 = min(box.y for box in boxes)
        x2 = max(box.x2 for box in boxes)
        y2 = max(box.y2 for box in boxes)
        return cls(x1, y1, x2 - x1, y2 - y1)

    @classmethod
    def from_xyxy(cls, x1: int, y1: int, x2: int, y2: int) -> Box:
        return cls(int(x1), int(y1), int(x2 - x1), int(y2 - y1))


@dataclass
class OcrWord:
    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int
    block: int = 0
    par: int = 0
    line: int = 0
    word: int = 0

    @property
    def box(self) -> Box | None:
        if self.width <= 0 or self.height <= 0:
            return None
        return Box(self.left, self.top, self.width, self.height)


@dataclass
class HandleMatch:
    box: Box
    score: float
    text: str
    ocr_text: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": self.box.to_dict(),
            "score": round(self.score, 4),
            "text": self.text,
            "ocr_text": self.ocr_text,
            "confidence": round(self.confidence, 2),
        }


@dataclass
class SampleDetection:
    sample_index: int
    frame_index: int
    timestamp: float
    present: bool
    box: Box | None
    score: float
    matched_text: str | None
    ocr_text: str
    edge_density: float
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "frame_index": self.frame_index,
            "timestamp": round(self.timestamp, 4),
            "present": self.present,
            "box": self.box.to_dict() if self.box is not None else None,
            "score": round(self.score, 4),
            "matched_text": self.matched_text,
            "ocr_text": self.ocr_text,
            "edge_density": round(self.edge_density, 5),
            "confidence": round(self.confidence, 2),
        }


@dataclass
class SampleScan:
    sample_index: int
    frame_index: int
    timestamp: float
    ocr_text: str
    matches: dict[str, HandleMatch | None]
    edge_densities: dict[str, float] = field(default_factory=dict)


@dataclass
class VerificationScan:
    sample_count: int
    old_handle: str
    new_handle: str
    old_matches: list[SampleDetection]
    new_matches: list[SampleDetection]

    @property
    def old_count(self) -> int:
        return len(self.old_matches)

    @property
    def new_count(self) -> int:
        return len(self.new_matches)

    @property
    def passed(self) -> bool:
        return self.old_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "old_handle": self.old_handle,
            "new_handle": self.new_handle,
            "old_handle_frames": self.old_count,
            "new_handle_frames": self.new_count,
            "passed": self.passed,
            "old_matches": [match.to_dict() for match in self.old_matches],
            "new_matches": [match.to_dict() for match in self.new_matches],
        }


def parse_ocr_data(data: dict[str, Sequence[Any]]) -> list[OcrWord]:
    texts = data.get("text") or []
    words: list[OcrWord] = []
    for index, raw_text in enumerate(texts):
        text = str(raw_text).strip()
        if not text:
            continue

        def numeric(key: str, default: float = 0.0) -> float:
            values = data.get(key)
            if values is None or index >= len(values):
                return default
            try:
                return float(values[index])
            except (TypeError, ValueError):
                return default

        def integer(key: str) -> int:
            return int(round(numeric(key, 0.0)))

        words.append(
            OcrWord(
                text=text,
                conf=numeric("conf", 0.0),
                left=integer("left"),
                top=integer("top"),
                width=integer("width"),
                height=integer("height"),
                block=integer("block_num"),
                par=integer("par_num"),
                line=integer("line_num"),
                word=integer("word_num"),
            )
        )
    return words


def group_ocr_lines(words: Sequence[OcrWord]) -> list[list[OcrWord]]:
    groups: dict[tuple[int, int, int], list[OcrWord]] = {}
    order: list[tuple[int, int, int]] = []
    for word in words:
        key = (word.block, word.par, word.line)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(word)
    return [sorted(groups[key], key=lambda item: (item.left, item.word)) for key in order]


def ocr_data_text(data: dict[str, Sequence[Any]]) -> str:
    return " ".join(str(text).strip() for text in (data.get("text") or []) if str(text).strip())


def score_handle_candidate(candidate: str, target_compact: str) -> float:
    compact = handle_compact(candidate)
    if not compact or not target_compact:
        return 0.0
    if compact == target_compact:
        return 1.0
    min_length = max(1, math.floor(len(target_compact) * 0.6))
    if len(compact) < min_length:
        return 0.0
    ratio = SequenceMatcher(None, target_compact, compact).ratio()
    if target_compact in compact and len(compact) <= len(target_compact) + 2:
        ratio = max(ratio, 0.92)
    return ratio


def match_handle_in_data(
    data: dict[str, Sequence[Any]],
    handle: str,
    threshold: float = 0.72,
    min_conf: float = 15.0,
    frame_w: int | None = None,
    frame_h: int | None = None,
    max_window: int = 4,
) -> HandleMatch | None:
    target_compact = handle_compact(handle)
    if not target_compact:
        return None
    lines = group_ocr_lines(parse_ocr_data(data))
    best_key: tuple[float, int, int, int, int] | None = None
    best_match: HandleMatch | None = None

    for line in lines:
        words = [word for word in line if word.box is not None]
        if not words:
            continue
        line_text = " ".join(word.text for word in words)
        count = len(words)
        for start in range(count):
            for size in range(1, min(max_window, count - start) + 1):
                window = words[start : start + size]
                candidate = " ".join(word.text for word in window)
                score = score_handle_candidate(candidate, target_compact)
                if score < threshold:
                    continue
                confidence = sum(word.conf for word in window) / size
                if confidence < min_conf and score < 0.999:
                    continue
                boxes = [word.box for word in window if word.box is not None]
                if not boxes:
                    continue
                box = Box.union(boxes)
                if frame_w is not None and frame_h is not None:
                    clipped = box.clip(frame_w, frame_h)
                    if clipped is None:
                        continue
                    box = clipped
                has_at = any(word.text.lstrip().startswith("@") for word in window)
                key = (
                    round(score, 4),
                    1 if has_at else 0,
                    box.area,
                    -size,
                    -start,
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_match = HandleMatch(
                        box=box,
                        score=score,
                        text=candidate,
                        ocr_text=line_text,
                        confidence=confidence,
                    )
    return best_match


def match_handles_in_data(
    data: dict[str, Sequence[Any]],
    handles: Sequence[str],
    settings: Settings,
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> dict[str, HandleMatch | None]:
    unique_handles = list(dict.fromkeys(handles))
    return {
        handle: match_handle_in_data(
            data,
            handle,
            threshold=settings.fuzzy_threshold,
            min_conf=settings.ocr_min_conf,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        for handle in unique_handles
    }


def configure_tesseract(settings: Settings) -> None:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    else:
        pytesseract.pytesseract.tesseract_cmd = "tesseract"
    if "TESSDATA_PREFIX" not in os.environ:
        local_tessdata = Path.home() / ".local/share/tesseract-ocr/5/tessdata"
        if (local_tessdata / "eng.traineddata").is_file():
            os.environ["TESSDATA_PREFIX"] = str(local_tessdata)


def ocr_image_to_data(image_bgr: np.ndarray, settings: Settings) -> dict[str, Sequence[Any]]:
    configure_tesseract(settings)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    scale = float(settings.ocr_upscale)
    if abs(scale - 1.0) > 1e-6:
        image = image.resize(
            (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    try:
        data = pytesseract.image_to_data(
            image,
            lang="eng",
            config=f"--psm {settings.ocr_psm}",
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise DetectError(
            "Tesseract executable was not found. Install tesseract-ocr or set "
            "REELFORGE_TESSERACT_CMD."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise DetectError(f"Tesseract OCR failed: {exc}") from exc

    if abs(scale - 1.0) > 1e-6:
        for key in ("left", "top", "width", "height"):
            if key in data:
                data[key] = [int(round(float(value) / scale)) for value in data[key]]
    return data


def detect_handle_in_image(
    image_bgr: np.ndarray,
    handle: str,
    settings: Settings,
) -> HandleMatch | None:
    data = ocr_image_to_data(image_bgr, settings)
    return match_handle_in_data(
        data,
        handle,
        threshold=settings.fuzzy_threshold,
        min_conf=settings.ocr_min_conf,
        frame_w=image_bgr.shape[1],
        frame_h=image_bgr.shape[0],
    )


def compute_edge_density(frame_bgr: np.ndarray, box: Box, settings: Settings) -> float:
    clipped = box.clip(frame_bgr.shape[1], frame_bgr.shape[0])
    if clipped is None:
        return 0.0
    roi = frame_bgr[clipped.y : clipped.y2, clipped.x : clipped.x2]
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, settings.edge_canny_low, settings.edge_canny_high)
    return float(np.count_nonzero(edges) / edges.size)


def sample_frame_index(timestamp: float, info: VideoInfo) -> int:
    index = int(round(timestamp * info.fps))
    if info.frame_count > 0:
        return max(0, min(index, info.frame_count - 1))
    return max(0, index)


def nearest_sample_index(frame_index: int, fps: float, sample_fps: float, sample_count: int) -> int:
    if sample_count <= 0:
        return 0
    index = int(round(frame_index * sample_fps / fps))
    return max(0, min(sample_count - 1, index))


def scan_video(
    video_path: str | Path,
    info: VideoInfo,
    handles: Sequence[str],
    settings: Settings,
    samples_dir: str | Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[SampleScan]:
    frames = sample_video_frames(video_path, samples_dir, settings)
    unique_handles = list(dict.fromkeys(handles))
    scans: list[SampleScan] = []
    total = len(frames)
    for index, frame_path in enumerate(frames):
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None:
            raise DetectError(f"Could not read sampled frame: {frame_path}")
        data = ocr_image_to_data(image, settings)
        matches = match_handles_in_data(
            data,
            unique_handles,
            settings,
            frame_w=image.shape[1],
            frame_h=image.shape[0],
        )
        edge_densities: dict[str, float] = {}
        for handle, match in matches.items():
            if match is not None:
                edge_densities[handle] = compute_edge_density(image, match.box, settings)
        timestamp = index / settings.sample_fps
        scans.append(
            SampleScan(
                sample_index=index,
                frame_index=sample_frame_index(timestamp, info),
                timestamp=timestamp,
                ocr_text=ocr_data_text(data),
                matches=matches,
                edge_densities=edge_densities,
            )
        )
        if progress_callback is not None:
            progress_callback(index + 1, total)
    return scans


def _detection_from_scan(scan: SampleScan, handle: str) -> SampleDetection:
    match = scan.matches.get(handle)
    if match is None:
        return SampleDetection(
            sample_index=scan.sample_index,
            frame_index=scan.frame_index,
            timestamp=scan.timestamp,
            present=False,
            box=None,
            score=0.0,
            matched_text=None,
            ocr_text=scan.ocr_text,
            edge_density=0.0,
        )
    return SampleDetection(
        sample_index=scan.sample_index,
        frame_index=scan.frame_index,
        timestamp=scan.timestamp,
        present=True,
        box=match.box,
        score=match.score,
        matched_text=match.text,
        ocr_text=match.ocr_text,
        edge_density=scan.edge_densities.get(handle, 0.0),
        confidence=match.confidence,
    )


def detect_video(
    video_path: str | Path,
    info: VideoInfo,
    handle: str,
    settings: Settings,
    samples_dir: str | Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[SampleDetection]:
    scans = scan_video(video_path, info, [handle], settings, samples_dir, progress_callback)
    return [_detection_from_scan(scan, handle) for scan in scans]


def verify_video(
    video_path: str | Path,
    info: VideoInfo,
    old_handle: str,
    new_handle: str,
    settings: Settings,
    samples_dir: str | Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> VerificationScan:
    scans = scan_video(
        video_path,
        info,
        [old_handle, new_handle],
        settings,
        samples_dir,
        progress_callback,
    )
    old_matches: list[SampleDetection] = []
    new_matches: list[SampleDetection] = []
    for scan in scans:
        old_detection = _detection_from_scan(scan, old_handle)
        if old_detection.present:
            old_matches.append(old_detection)
        new_detection = _detection_from_scan(scan, new_handle)
        if new_detection.present:
            new_matches.append(new_detection)
    return VerificationScan(
        sample_count=len(scans),
        old_handle=old_handle,
        new_handle=new_handle,
        old_matches=old_matches,
        new_matches=new_matches,
    )


def select_preview_detection(detections: Sequence[SampleDetection]) -> SampleDetection | None:
    present = [item for item in detections if item.present and item.box is not None]
    if not present:
        return None
    center = (present[0].sample_index + present[-1].sample_index) / 2.0

    def key(item: SampleDetection) -> tuple[float, float, int]:
        assert item.box is not None
        return (round(item.score, 4), -abs(item.sample_index - center), item.box.area)

    return max(present, key=key)


def candidate_for_frame(
    detections: Sequence[SampleDetection],
    frame_index: int,
    info: VideoInfo,
    sample_fps: float,
) -> SampleDetection | None:
    if not detections:
        return None
    index = nearest_sample_index(frame_index, info.fps, sample_fps, len(detections))
    detection = detections[index]
    if detection.present and detection.box is not None:
        return detection
    for neighbor in (index - 1, index + 1):
        if 0 <= neighbor < len(detections):
            candidate = detections[neighbor]
            if candidate.present and candidate.box is not None:
                return candidate
    return None
