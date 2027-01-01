"""End-to-end orchestration: detect -> remove -> render -> encode."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import detect as detect_mod
from .config import Settings
from .ffmpeg_io import EncodeSettings, FrameWriter, iter_frames, probe
from .inpaint import fill_region
from .mask import build_mask, estimate_text_color
from .models import Region, SwapResult, TextHit, VideoInfo
from .render import default_font_path, fit_font_size, render_name


@dataclass
class DetectionResult:
    video: VideoInfo
    hits: List[TextHit]
    regions: List[Region]


def _log(settings: Settings, message: str) -> None:
    if settings.verbose:
        sys.stderr.write(message + "\n")
        sys.stderr.flush()


def detect_regions(settings: Settings, progress: Optional[Callable] = None) -> DetectionResult:
    """OCR the video and return the on-screen regions of the old handle."""
    info = probe(settings.input)
    _log(settings, f"video: {info.width}x{info.height} @ {info.fps:.2f}fps, "
                   f"{info.frame_count} frames, {info.duration:.2f}s, audio={info.has_audio}")
    hits = detect_mod.detect_hits(
        settings.input, info, settings.old_text,
        sample_fps=settings.detect.fps,
        min_confidence=settings.detect.min_confidence,
        region=settings.detect.region,
        upscale=settings.detect.upscale,
        threshold=settings.detect.threshold,
    )
    regions = detect_mod.group_hits(hits, info, sample_fps=settings.detect.fps,
                                    max_gap_seconds=settings.detect.max_gap_seconds,
                                    pad_frames=settings.detect.pad_frames)
    _log(settings, f"detected {len(hits)} hit(s) in {len(regions)} region(s)")
    return DetectionResult(video=info, hits=hits, regions=regions)


def run_swap(settings: Settings,
             progress: Optional[Callable[[int, int], None]] = None) -> SwapResult:
    """Process the whole video and write the re-encoded result."""
    started = time.time()
    detection = detect_regions(settings)
    info = detection.video
    if not detection.regions:
        raise RuntimeError(
            f"'{settings.old_text}' was not found in {settings.input}. "
            "Try --detect-fps 4, raise --threshold sensitivity or crop with detect.region."
        )

    font_path = settings.style.font_path or default_font_path()
    settings.style.font_path = font_path

    frame_size = (info.width, info.height)
    regions = detection.regions
    output = settings.resolved_output()
    encode = EncodeSettings(crf=settings.encode.crf, preset=settings.encode.preset,
                            audio=settings.encode.audio)

    def region_at(index: int) -> Optional[Region]:
        for region in regions:
            if region.start_frame <= index <= region.end_frame:
                return region
        return None

    previous_frame: Optional[np.ndarray] = None
    modified = 0
    processed = 0
    font_size_hint = None

    with FrameWriter(settings.input, info, output, encode) as writer:
        for index, frame in enumerate(iter_frames(settings.input, info)):
            processed += 1
            region = region_at(index)
            if region is None:
                writer.write(frame)
                previous_frame = frame
                if progress and processed % 30 == 0:
                    progress(processed, info.frame_count)
                continue

            if region.text_color is None:
                region.text_color = estimate_text_color(frame, region.box)

            mask = build_mask(frame, region.box, region.text_color, settings.mask)
            plate = previous_frame
            repaired, method = fill_region(frame, mask, region.box, plate, settings.inpaint)
            out_frame = render_name(repaired, region.box, settings.new_text,
                                    settings.style, detected_color=region.text_color)
            if font_size_hint is None:
                font_size_hint = fit_font_size(
                    settings.new_text,
                    max(8, int(round(region.box.h * settings.style.size_scale))),
                    font_path,
                )
            region.frames_touched += 1
            region.method_counts[method] = region.method_counts.get(method, 0) + 1
            modified += 1
            writer.write(out_frame)
            previous_frame = out_frame
            if progress and processed % 15 == 0:
                progress(processed, info.frame_count)

    elapsed = time.time() - started
    style_dict = {
        "font": font_path,
        "font_size_px": font_size_hint,
        "color": list(settings.style.color) if settings.style.color else None,
        "align": settings.style.align,
        "size_scale": settings.style.size_scale,
    }
    return SwapResult(
        input_path=settings.input,
        output_path=output,
        video=info,
        old_text=settings.old_text,
        new_text=settings.new_text,
        regions=regions,
        frames_processed=processed,
        frames_modified=modified,
        elapsed_seconds=elapsed,
        style=style_dict,
    )
