from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import ReelForgeError, Settings, validate_handle_pair
from .detect import (
    Box,
    SampleDetection,
    VerificationScan,
    candidate_for_frame,
    detect_video,
    select_preview_detection,
    verify_video,
)
from .ffmpeg_io import (
    FrameStreamStats,
    VideoInfo,
    extract_frame,
    probe_video,
    transform_video_frames,
    validate_output,
)
from .render import RenderStyle, build_render_style, process_frame

ProgressCallback = Callable[[str, float, str], None]


class PipelineError(ReelForgeError):
    """Raised when the pipeline cannot produce a verified result."""


@dataclass
class AttemptReport:
    attempt: int
    widen_level: int
    frames_processed: int
    frames_rendered: int
    verification: VerificationScan | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "widen_level": self.widen_level,
            "frames_processed": self.frames_processed,
            "frames_rendered": self.frames_rendered,
            "verification": (
                self.verification.to_dict() if self.verification is not None else None
            ),
        }


@dataclass
class PipelineResult:
    output_path: Path
    preview_before_path: Path
    preview_after_path: Path
    report_path: Path
    old_handle: str
    new_handle: str
    input_info: VideoInfo
    output_info: VideoInfo
    detections: list[SampleDetection]
    render_style: RenderStyle | None
    attempts: list[AttemptReport]
    preview_frame_index: int
    verification_passed: bool
    verification_ran: bool
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "preview_before_path": str(self.preview_before_path),
            "preview_after_path": str(self.preview_after_path),
            "report_path": str(self.report_path),
            "old_handle": self.old_handle,
            "new_handle": self.new_handle,
            "detections": len([item for item in self.detections if item.present]),
            "samples": len(self.detections),
            "preview_frame_index": self.preview_frame_index,
            "verification_passed": self.verification_passed,
            "verification_ran": self.verification_ran,
            "warning": self.warning,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }


def _emit(
    callback: ProgressCallback | None,
    stage: str,
    progress: float,
    message: str,
) -> None:
    if callback is None:
        return
    try:
        callback(stage, max(0.0, min(100.0, float(progress))), message)
    except Exception:
        pass


def _write_jpeg(path: Path, image_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise PipelineError(f"Could not write preview image: {path}")


def _compact_boxes(detections: list[SampleDetection]) -> list[dict[str, Any]]:
    return [
        {
            "sample_index": item.sample_index,
            "frame_index": item.frame_index,
            "timestamp": round(item.timestamp, 4),
            "present": item.present,
            "box": item.box.to_dict() if item.box is not None else None,
        }
        for item in detections
    ]


def _settings_report(settings: Settings) -> dict[str, Any]:
    return {
        "sample_fps": settings.sample_fps,
        "ocr_psm": settings.ocr_psm,
        "ocr_min_conf": settings.ocr_min_conf,
        "ocr_upscale": settings.ocr_upscale,
        "fuzzy_threshold": settings.fuzzy_threshold,
        "edge_density_threshold": settings.edge_density_threshold,
        "inpaint_radius": settings.inpaint_radius,
        "removal_method": settings.removal_method,
        "mask_dilate_radius": settings.mask_dilate_radius,
        "mask_feather_sigma": settings.mask_feather_sigma,
        "mask_min_diff": settings.mask_min_diff,
        "roi_padding_ratio": settings.roi_padding_ratio,
        "roi_padding_min": settings.roi_padding_min,
        "stroke_ratio": settings.stroke_ratio,
        "verify": settings.verify,
        "max_widen_attempts": settings.max_widen_attempts,
        "output_crf": settings.output_crf,
        "output_preset": settings.output_preset,
    }


def run_pipeline(
    input_path: str | Path,
    old_handle: str,
    new_handle: str,
    output_path: str | Path,
    settings: Settings | None = None,
    progress_callback: ProgressCallback | None = None,
    preview_before_path: str | Path | None = None,
    preview_after_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> PipelineResult:
    active_settings = settings or Settings()
    old, new = validate_handle_pair(old_handle, new_handle)
    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    before_path = (
        Path(preview_before_path)
        if preview_before_path is not None
        else target.parent / f"{target.stem}.before.jpg"
    )
    after_path = (
        Path(preview_after_path)
        if preview_after_path is not None
        else target.parent / f"{target.stem}.after.jpg"
    )
    report_file = (
        Path(report_path)
        if report_path is not None
        else target.parent / f"{target.stem}.report.json"
    )

    _emit(progress_callback, "probing", 1.0, "Reading video metadata")
    info = probe_video(source, active_settings.ffprobe_bin)
    if info.frame_count <= 0:
        raise PipelineError("The input video has no frames.")

    with tempfile.TemporaryDirectory(prefix=".reelforge-", dir=str(target.parent)) as tmp_name:
        work_dir = Path(tmp_name)
        _emit(
            progress_callback,
            "sampling",
            3.0,
            f"Sampling frames at {active_settings.sample_fps:g} fps",
        )
        last_detect_percent = -1

        def on_detect(done: int, total: int) -> None:
            nonlocal last_detect_percent
            percent = int(5 + 30 * done / max(1, total))
            if percent != last_detect_percent or done == total:
                last_detect_percent = percent
                _emit(
                    progress_callback,
                    "detecting",
                    float(percent),
                    f"OCR {done}/{total} sampled frames",
                )

        detections = detect_video(
            source,
            info,
            old,
            active_settings,
            work_dir / "samples",
            on_detect,
        )
        _emit(progress_callback, "detecting", 35.0, "Detection complete")

        preview_detection = select_preview_detection(detections)
        if preview_detection is not None and preview_detection.box is not None:
            preview_frame_index = preview_detection.frame_index
            preview_box: Box | None = preview_detection.box
        else:
            preview_frame_index = max(0, min(info.frame_count // 2, info.frame_count - 1))
            preview_box = None

        _emit(progress_callback, "styling", 37.0, "Preparing preview frame")
        preview_frame = extract_frame(source, preview_frame_index, info, active_settings)
        _write_jpeg(before_path, preview_frame)

        render_style: RenderStyle | None = None
        if preview_box is not None:
            render_style = build_render_style(
                preview_frame,
                preview_box,
                new,
                active_settings,
                widen_level=0,
            )

        def render_attempt(widen_level: int, attempt_number: int) -> FrameStreamStats:
            attempt_path = work_dir / f"attempt_{attempt_number}.mp4"
            stage = "rendering" if widen_level == 0 else "retrying"
            base = 40.0 if widen_level == 0 else 82.0
            span = 36.0 if widen_level == 0 else 8.0
            last_percent = -1

            def transform(frame: np.ndarray, frame_index: int) -> tuple[np.ndarray, bool]:
                if render_style is None:
                    return frame.copy(), False
                detection = candidate_for_frame(
                    detections,
                    frame_index,
                    info,
                    active_settings.sample_fps,
                )
                if detection is None or detection.box is None:
                    return frame.copy(), False
                result = process_frame(
                    frame,
                    detection.box,
                    render_style,
                    active_settings,
                    widen_level=widen_level,
                )
                return result.frame, result.applied

            def on_render(processed: int, total: int, applied: int) -> None:
                nonlocal last_percent
                total_frames = total if total > 0 else max(processed, info.frame_count, 1)
                percent = int(base + span * min(1.0, processed / max(1, total_frames)))
                if percent != last_percent or processed == total_frames:
                    last_percent = percent
                    _emit(
                        progress_callback,
                        stage,
                        float(percent),
                        f"Rendering frame {processed}/{total_frames} ({applied} captioned)",
                    )

            return transform_video_frames(
                source,
                attempt_path,
                info,
                transform,
                active_settings,
                on_render,
            )

        def run_verification(video_path: Path, attempt_number: int, base: float, span: float) -> VerificationScan:
            last_percent = -1

            def on_verify(done: int, total: int) -> None:
                nonlocal last_percent
                percent = int(base + span * done / max(1, total))
                if percent != last_percent or done == total:
                    last_percent = percent
                    _emit(
                        progress_callback,
                        "verifying",
                        float(percent),
                        f"Verifying output OCR {done}/{total}",
                    )

            return verify_video(
                video_path,
                info,
                old,
                new,
                active_settings,
                work_dir / f"verify_{attempt_number}",
                on_verify,
            )

        attempts: list[AttemptReport] = []
        current_output = work_dir / "attempt_1.mp4"
        _emit(progress_callback, "rendering", 40.0, "Rendering video frames")
        stats = render_attempt(0, 1)
        current_widen = 0
        verification: VerificationScan | None = None

        if active_settings.verify:
            _emit(
                progress_callback,
                "verifying",
                80.0,
                f"Verifying output at {active_settings.sample_fps:g} fps",
            )
            verification = run_verification(current_output, 1, 80.0, 10.0)
            attempts.append(
                AttemptReport(
                    attempt=1,
                    widen_level=0,
                    frames_processed=stats.frames_in,
                    frames_rendered=stats.applied_frames,
                    verification=verification,
                )
            )
            retries = 0
            while not verification.passed and retries < active_settings.max_widen_attempts:
                retries += 1
                current_widen = retries
                _emit(
                    progress_callback,
                    "retrying",
                    82.0,
                    f"Old handle still detected in {verification.old_count} sampled frame(s); "
                    "widening regions and re-rendering",
                )
                current_output = work_dir / f"attempt_{1 + retries}.mp4"
                stats = render_attempt(current_widen, 1 + retries)
                _emit(
                    progress_callback,
                    "verifying",
                    92.0,
                    f"Re-verifying widened output at {active_settings.sample_fps:g} fps",
                )
                verification = run_verification(
                    current_output,
                    1 + retries,
                    92.0,
                    5.0,
                )
                attempts.append(
                    AttemptReport(
                        attempt=1 + retries,
                        widen_level=current_widen,
                        frames_processed=stats.frames_in,
                        frames_rendered=stats.applied_frames,
                        verification=verification,
                    )
                )
        else:
            attempts.append(
                AttemptReport(
                    attempt=1,
                    widen_level=0,
                    frames_processed=stats.frames_in,
                    frames_rendered=stats.applied_frames,
                    verification=None,
                )
            )

        _emit(progress_callback, "finalizing", 98.0, "Validating output and writing previews")
        output_info = validate_output(
            info,
            current_output,
            active_settings,
            expected_frames=stats.frames_in,
        )
        if target.exists():
            target.unlink()
        shutil.move(str(current_output), str(target))

        if render_style is not None and preview_box is not None:
            preview_result = process_frame(
                preview_frame,
                preview_box,
                render_style,
                active_settings,
                widen_level=current_widen,
            )
            preview_after = preview_result.frame
        else:
            preview_after = preview_frame.copy()
        _write_jpeg(after_path, preview_after)

        verification_ran = verification is not None
        verification_passed = verification.passed if verification is not None else True
        present_count = sum(1 for item in detections if item.present)
        warning: str | None = None
        if present_count == 0:
            warning = (
                f"No sampled frames matched {old}; the output is a re-encoded copy "
                "with no handle changes."
            )
        elif verification is not None and not verification.passed:
            warning = (
                f"{old} was still detected in {verification.old_count} sampled frame(s) "
                f"after {len(attempts)} attempt(s)."
            )

        report_payload: dict[str, Any] = {
            "old_handle": old,
            "new_handle": new,
            "input": info.to_dict(),
            "output": output_info.to_dict(),
            "sample_fps": active_settings.sample_fps,
            "samples": [item.to_dict() for item in detections],
            "frame_boxes": _compact_boxes(detections),
            "preview_frame_index": preview_frame_index,
            "render_style": render_style.to_dict() if render_style is not None else None,
            "attempts": [attempt.to_dict() for attempt in attempts],
            "verification": verification.to_dict() if verification is not None else None,
            "verification_ran": verification_ran,
            "verification_passed": verification_passed,
            "rendered_frames": stats.applied_frames,
            "warning": warning,
            "settings": _settings_report(active_settings),
        }
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    _emit(progress_callback, "done", 100.0, "Finished")
    return PipelineResult(
        output_path=target,
        preview_before_path=before_path,
        preview_after_path=after_path,
        report_path=report_file,
        old_handle=old,
        new_handle=new,
        input_info=info,
        output_info=output_info,
        detections=detections,
        render_style=render_style,
        attempts=attempts,
        preview_frame_index=preview_frame_index,
        verification_passed=verification_passed,
        verification_ran=verification_ran,
        warning=warning,
    )
