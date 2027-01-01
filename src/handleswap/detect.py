"""Find burned-in overlay text with Tesseract and group hits into regions."""
from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .models import Box, Region, TextHit


class OcrUnavailable(RuntimeError):
    pass


def _tesseract_binary() -> str:
    path = shutil.which("tesseract")
    if not path:
        raise OcrUnavailable(
            "tesseract was not found on PATH. Install it (Debian/Ubuntu: "
            "apt install tesseract-ocr) or pass a different --ocr command."
        )
    return path


@dataclass
class OcrWord:
    text: str
    confidence: float
    box: Box
    line_id: Tuple[int, int, int]


def _normalise(text: str) -> str:
    """Lowercase and keep only alphanumerics so '@Foo_Bar' and 'foo bar' match."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def ocr_words(rgb: np.ndarray, upscale: float = 2.0, psm: int = 11) -> List[OcrWord]:
    """Run Tesseract over one RGB frame and return word boxes with line ids."""
    binary = _tesseract_binary()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if upscale and upscale != 1.0:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        return []
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        handle.write(encoded.tobytes())
        path = handle.name
    try:
        proc = subprocess.run(
            [binary, path, "stdout", "--psm", str(psm), "tsv"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    words: List[OcrWord] = []
    lines = proc.stdout.decode("utf-8", "replace").splitlines()
    for row in lines[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        try:
            level, page, block, par, line = (int(cols[0]), int(cols[1]), int(cols[2]),
                                             int(cols[3]), int(cols[4]))
            left, top, width, height = (int(cols[6]), int(cols[7]),
                                        int(cols[8]), int(cols[9]))
            conf = float(cols[10])
        except ValueError:
            continue
        text = cols[11].strip()
        if level != 5 or not text or conf < 0:
            continue
        box = Box(int(round(left / upscale)), int(round(top / upscale)),
                  max(1, int(round(width / upscale))), max(1, int(round(height / upscale))))
        words.append(OcrWord(text=text, confidence=conf, box=box,
                             line_id=(page, block, par, line)))
    return words


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_target(words: Sequence[OcrWord], target: str, threshold: float = 0.72
                 ) -> Optional[Tuple[str, float, Box]]:
    """Find ``target`` in OCR words, allowing small OCR noise.

    Works for single tokens ('@handle') and short phrases ('John Doe'): the
    matcher slides a window of the same word count across each OCR line.
    """
    wanted = target.split()
    if not wanted:
        return None
    norm_target = _normalise(target)
    if not norm_target:
        return None
    by_line: dict = {}
    for word in words:
        by_line.setdefault(word.line_id, []).append(word)
    best: Optional[Tuple[str, float, Box]] = None
    best_score = 0.0
    for line_words in by_line.values():
        line_words = sorted(line_words, key=lambda w: w.box.x)
        span = len(wanted)
        for start in range(0, max(1, len(line_words) - span + 1)):
            window = line_words[start:start + span]
            if not window:
                continue
            joined = " ".join(w.text for w in window)
            score = _similarity(_normalise(joined), norm_target)
            # A single-token handle inside a longer word list must also match when
            # OCR glued the '@' to the previous word, so compare token by token too.
            if score < threshold and span == 1:
                for word in line_words:
                    token_score = _similarity(_normalise(word.text), norm_target)
                    if token_score > score:
                        score = token_score
                        window = [word]
                        joined = word.text
            # Tesseract sometimes glues the handle to the next word
            # ('@handle for more' -> '@handleformore'); accept a containment hit.
            if score < threshold and norm_target in _normalise(joined):
                score = max(score, 0.9)
            if score > best_score:
                x1 = min(w.box.x for w in window)
                y1 = min(w.box.y for w in window)
                x2 = max(w.box.x2 for w in window)
                y2 = max(w.box.y2 for w in window)
                conf = min(w.confidence for w in window)
                best = (joined, conf, Box(x1, y1, x2 - x1, y2 - y1))
                best_score = score
    if best is None or best_score < threshold:
        return None
    return best


def detect_hits(path: str, info, target: str, sample_fps: float = 2.0,
                min_confidence: float = 40.0, region: Optional[tuple] = None,
                upscale: float = 2.0, threshold: float = 0.72,
                progress=None) -> List[TextHit]:
    """OCR sample frames and return every frame where ``target`` was read."""
    from .ffmpeg_io import sample_frames

    hits: List[TextHit] = []
    offset_x, offset_y = (region[0], region[1]) if region else (0, 0)
    for index, (time_s, frame) in enumerate(sample_frames(path, info, sample_fps, region)):
        words = ocr_words(frame, upscale=upscale)
        found = match_target(words, target, threshold=threshold)
        if found is None:
            continue
        text, conf, box = found
        if conf < min_confidence:
            continue
        box = Box(box.x + offset_x, box.y + offset_y, box.w, box.h)
        hits.append(TextHit(frame_index=int(round(time_s * info.fps)),
                            time=time_s, text=text, confidence=conf, box=box))
        if progress:
            progress(len(hits), index + 1)
    return hits


def group_hits(hits: Iterable[TextHit], info, sample_fps: float = 2.0,
               max_gap_seconds: float = 1.2, pad_frames: int = 2) -> List[Region]:
    """Merge per-frame hits into regions where the text stays on screen."""
    ordered = sorted(hits, key=lambda h: h.frame_index)
    if not ordered:
        return []
    sample_interval = 1.0 / sample_fps
    gap_frames = max(int(round(max_gap_seconds * info.fps)), int(round(sample_interval * info.fps)) + 1)
    regions: List[Region] = []
    current: List[TextHit] = [ordered[0]]
    for hit in ordered[1:]:
        prev = current[-1]
        if hit.frame_index - prev.frame_index <= gap_frames and hit.box.iou(prev.box) > 0.15:
            current.append(hit)
        else:
            regions.append(_region_from_hits(current, info, pad_frames))
            current = [hit]
    regions.append(_region_from_hits(current, info, pad_frames))
    # Drop overlaps produced by padding (keep the earlier region).
    merged: List[Region] = []
    for region in regions:
        if merged and region.start_frame <= merged[-1].end_frame:
            merged[-1].end_frame = max(merged[-1].end_frame, region.end_frame)
            continue
        merged.append(region)
    return merged


def _region_from_hits(hits: Sequence[TextHit], info, pad_frames: int) -> Region:
    # Drop outlier boxes (merged OCR tokens, misreads) before taking the median.
    widths = [h.box.w for h in hits]
    heights = [h.box.h for h in hits]
    mid_w = float(np.median(widths))
    mid_h = float(np.median(heights))
    ys = [h.box.cy for h in hits]
    mid_cy = float(np.median(ys))
    kept = [h for h in hits
            if 0.5 * mid_w <= h.box.w <= 1.9 * mid_w
            and 0.5 * mid_h <= h.box.h <= 1.9 * mid_h
            and abs(h.box.cy - mid_cy) <= max(mid_h, 1.0)]
    if kept:
        hits = kept
    xs = [h.box.x for h in hits]
    ys = [h.box.y for h in hits]
    x2s = [h.box.x2 for h in hits]
    y2s = [h.box.y2 for h in hits]
    # Median keeps one stray OCR box from stretching the region.
    box = Box(int(np.median(xs)), int(np.median(ys)),
              int(np.median(x2s)) - int(np.median(xs)),
              int(np.median(y2s)) - int(np.median(ys)))
    start = max(0, min(h.frame_index for h in hits) - pad_frames)
    end = min(info.frame_count - 1, max(h.frame_index for h in hits) + pad_frames)
    return Region(start_frame=start, end_frame=end, box=box,
                  text=hits[len(hits) // 2].text,
                  hits=len(hits),
                  confidence=float(np.mean([h.confidence for h in hits])))
