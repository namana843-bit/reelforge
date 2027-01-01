from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from helpers import make_synthetic_video, resolve_tesseract
from reelforge.config import Settings
from reelforge.detect import Box, SampleDetection, VerificationScan
from reelforge.ffmpeg_io import extract_frame, probe_video
from reelforge.pipeline import run_pipeline

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or resolve_tesseract() is None,
    reason="ffmpeg and Tesseract are required for end-to-end pipeline tests",
)


def make_settings(**overrides: object) -> Settings:
    payload: dict[str, object] = {
        "output_preset": "ultrafast",
        "output_crf": 22,
    }
    tesseract = resolve_tesseract()
    if tesseract:
        payload["tesseract_cmd"] = tesseract
    payload.update(overrides)
    return Settings(_env_file=None, **payload)


def audio_md5(path: Path, ffmpeg_bin: str) -> str:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-f",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_pipeline_end_to_end_keeps_audio_and_verifies_output(
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    settings = make_settings()
    output = tmp_path / "out.mp4"
    before = tmp_path / "before.jpg"
    after = tmp_path / "after.jpg"
    report_path = tmp_path / "report.json"
    progress: list[tuple[str, float, str]] = []

    result = run_pipeline(
        synthetic_video,
        "oldhandle",
        "@newhandle",
        output,
        settings=settings,
        progress_callback=lambda stage, percent, message: progress.append((stage, percent, message)),
        preview_before_path=before,
        preview_after_path=after,
        report_path=report_path,
    )

    assert output.is_file() and output.stat().st_size > 0
    assert before.is_file() and before.stat().st_size > 0
    assert after.is_file() and after.stat().st_size > 0
    assert report_path.is_file()
    assert progress
    assert progress[-1][0] == "done"
    assert progress[-1][1] == pytest.approx(100.0)

    assert result.input_info.width == 540
    assert result.input_info.height == 960
    assert result.input_info.fps == pytest.approx(30.0)
    assert result.input_info.frame_count == 90
    assert result.input_info.has_audio is True
    assert result.input_info.audio_codec == "aac"

    assert result.output_info.width == 540
    assert result.output_info.height == 960
    assert result.output_info.fps == pytest.approx(30.0)
    assert result.output_info.frame_count == 90
    assert result.output_info.has_audio is True
    assert result.output_info.audio_codec == "aac"

    assert audio_md5(synthetic_video, settings.ffmpeg_bin) == audio_md5(
        output, settings.ffmpeg_bin
    )

    present = [item for item in result.detections if item.present]
    assert len(result.detections) == 12
    assert len(present) == 8
    assert all(item.box is not None for item in present)

    assert result.verification_ran is True
    assert result.verification_passed is True
    assert len(result.attempts) == 1
    assert result.attempts[0].frames_processed == 90
    assert result.attempts[0].frames_rendered == 60
    final_verification = result.attempts[-1].verification
    assert final_verification is not None
    assert final_verification.old_count == 0
    assert final_verification.new_count >= 4
    assert final_verification.passed is True
    assert result.warning is None

    assert result.render_style is not None
    assert result.render_style.fill_color == (255, 255, 255)
    assert result.render_style.outline_color == (0, 0, 0)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["old_handle"] == "@oldhandle"
    assert report["new_handle"] == "@newhandle"
    assert len(report["frame_boxes"]) == 12
    assert sum(1 for item in report["frame_boxes"] if item["present"]) == 8
    assert report["settings"]["inpaint_radius"] == pytest.approx(6.0)
    assert report["settings"]["removal_method"] == "telea"
    assert report["verification_passed"] is True
    assert report["render_style"]["new_handle"] == "@newhandle"
    assert report["output"]["width"] == 540
    assert report["output"]["height"] == 960

    input_info = probe_video(synthetic_video, settings.ffprobe_bin)
    empty_in = extract_frame(synthetic_video, 0, input_info, settings)
    empty_out = extract_frame(output, 0, input_info, settings)
    caption_in = extract_frame(synthetic_video, 30, input_info, settings)
    caption_out = extract_frame(output, 30, input_info, settings)
    box = present[0].box
    assert box is not None
    region = (slice(box.y, box.y2), slice(box.x, box.x2))
    empty_diff = float(
        np.mean(np.abs(empty_in[region].astype(np.float32) - empty_out[region].astype(np.float32)))
    )
    caption_diff = float(
        np.mean(np.abs(caption_in[region].astype(np.float32) - caption_out[region].astype(np.float32)))
    )
    assert empty_diff < 4.0
    assert caption_diff > 10.0
    assert caption_diff > empty_diff * 3.0


def test_pipeline_retries_once_with_widened_regions(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = make_settings()
    calls: list[int] = []

    def fake_verify(
        video_path: Path,
        info: object,
        old_handle: str,
        new_handle: str,
        active_settings: Settings,
        samples_dir: Path,
        progress_callback: object = None,
    ) -> VerificationScan:
        calls.append(1)
        if len(calls) == 1:
            old_match = SampleDetection(
                sample_index=0,
                frame_index=0,
                timestamp=0.0,
                present=True,
                box=Box(63, 707, 271, 39),
                score=1.0,
                matched_text=old_handle,
                ocr_text=old_handle,
                edge_density=0.2,
                confidence=90.0,
            )
            return VerificationScan(
                sample_count=1,
                old_handle=old_handle,
                new_handle=new_handle,
                old_matches=[old_match],
                new_matches=[],
            )
        return VerificationScan(
            sample_count=1,
            old_handle=old_handle,
            new_handle=new_handle,
            old_matches=[],
            new_matches=[],
        )

    monkeypatch.setattr("reelforge.pipeline.verify_video", fake_verify)

    result = run_pipeline(
        synthetic_video,
        "@oldhandle",
        "@newhandle",
        tmp_path / "retry.mp4",
        settings=settings,
    )

    assert len(calls) == 2
    assert len(result.attempts) == 2
    assert [attempt.widen_level for attempt in result.attempts] == [0, 1]
    assert result.attempts[0].verification is not None
    assert result.attempts[0].verification.passed is False
    assert result.attempts[1].verification is not None
    assert result.attempts[1].verification.passed is True
    assert result.verification_passed is True
    assert result.warning is None


def test_pipeline_without_caption_reencodes_clean_copy(tmp_path: Path) -> None:
    settings = make_settings()
    source = make_synthetic_video(
        tmp_path / "empty.mp4",
        caption_start=10.0,
        caption_end=11.0,
    )
    output = tmp_path / "empty-out.mp4"
    result = run_pipeline(source, "@oldhandle", "@newhandle", output, settings=settings)

    assert output.is_file()
    assert result.attempts[-1].frames_rendered == 0
    assert result.verification_ran is True
    assert result.verification_passed is True
    assert result.warning is not None
    assert "No sampled frames matched" in result.warning
    assert result.render_style is None
    assert result.preview_before_path.is_file()
    assert result.preview_after_path.is_file()
