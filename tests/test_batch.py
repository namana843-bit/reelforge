from __future__ import annotations

import io
import json
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as app_module
from app import create_app
from helpers import resolve_tesseract
from reelforge.config import Settings
from reelforge.ffmpeg_io import FFmpegError, probe_video

requires_ocr = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or resolve_tesseract() is None,
    reason="ffmpeg and Tesseract are required for the batch e2e test",
)

FAKE_OUTPUT = b"\x00\x00\x00\x18ftypmp42" + b"reelforge-batch-output"


def _write_fake_outputs(output_path: str, report_path: str, frames: int = 12) -> SimpleNamespace:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_bytes(FAKE_OUTPUT)
    report = {
        "output": {
            "width": 540,
            "height": 960,
            "fps": 30.0,
            "fps_str": "30/1",
            "frame_count": 66,
            "duration": 2.2,
            "video_codec": "h264",
            "audio_codec": "aac",
            "has_audio": True,
        },
        "verification": {
            "sample_count": 3,
            "old_handle_frames": 0,
            "new_handle_frames": 2,
            "passed": True,
        },
        "render_style": {"font_size": 42},
    }
    Path(report_path).write_text(json.dumps(report), encoding="utf-8")
    return SimpleNamespace(
        report_path=Path(report_path),
        detections=[SimpleNamespace(present=True), SimpleNamespace(present=True)],
        attempts=[SimpleNamespace(frames_rendered=frames)],
        warning=None,
        verification_passed=True,
        verification_ran=True,
    )


def _wait_for_batch(client: TestClient, batch_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        response = client.get(f"/api/batches/{batch_id}")
        assert response.status_code == 200
        last = response.json()
        if last["state"] in {"done", "partial", "failed"}:
            return last
        time.sleep(0.05)
    pytest.fail(f"Batch did not finish in {timeout}s: {last}")


def test_batch_validation_limits_and_all_failed(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "jobs",
        max_parallel_jobs=2,
        max_batch_files=3,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["max_parallel_jobs"] == 2
        assert payload["max_batch_files"] == 3

        base_data = {"old_handle": "@oldhandle", "new_handle": "@newhandle"}
        clip = ("files", ("clip.mp4", b"not a real video", "video/mp4"))

        missing_files = client.post("/api/batches", data=base_data)
        assert missing_files.status_code == 422

        invalid_handle = client.post(
            "/api/batches",
            files=[clip],
            data={**base_data, "old_handle": "bad handle"},
        )
        assert invalid_handle.status_code == 400

        same_handle = client.post(
            "/api/batches",
            files=[clip],
            data={"old_handle": "oldhandle", "new_handle": "@OLDHANDLE"},
        )
        assert same_handle.status_code == 400

        bad_fps = client.post(
            "/api/batches",
            files=[clip],
            data={**base_data, "sample_fps": "0.1"},
        )
        assert bad_fps.status_code == 400
        assert "samples per second" in bad_fps.json()["detail"]

        bad_method = client.post(
            "/api/batches",
            files=[clip],
            data={**base_data, "removal_method": "magic"},
        )
        assert bad_method.status_code == 400
        assert "removal_method" in bad_method.json()["detail"]

        too_many = client.post(
            "/api/batches",
            files=[
                ("files", (f"clip-{index}.mp4", b"not a real video", "video/mp4"))
                for index in range(4)
            ],
            data=base_data,
        )
        assert too_many.status_code == 400
        assert "at most 3" in too_many.json()["detail"]

        all_failed = client.post(
            "/api/batches",
            files=[
                ("files", ("notes.txt", b"hello", "text/plain")),
                ("files", ("empty.mp4", b"", "video/mp4")),
            ],
            data=base_data,
        )
        assert all_failed.status_code == 202, all_failed.text
        batch = all_failed.json()
        assert batch["total"] == 2
        assert batch["failed"] == 2
        assert batch["queued"] == 0
        batch_id = batch["id"]

        final = _wait_for_batch(client, batch_id)
        assert final["state"] == "failed"
        assert final["progress"] == pytest.approx(100.0)
        assert final["done"] == 0
        assert final["failed"] == 2
        assert final["zip_url"] is None
        errors = {item["filename"]: item["error"] for item in final["items"]}
        assert "Unsupported file type" in errors["notes.txt"]
        assert "empty" in errors["empty.mp4"]
        for item in final["items"]:
            assert item["state"] == "failed"
            assert item["progress"] == pytest.approx(100.0)
            assert item["download_url"] is None
            assert item["error"]

        zip_attempt = client.get(f"/api/batches/{batch_id}/download")
        assert zip_attempt.status_code == 409
        assert "No successful outputs" in zip_attempt.json()["detail"]
        failed_item = final["items"][0]
        item_attempt = client.get(
            f"/api/batches/{batch_id}/items/{failed_item['id']}/download"
        )
        assert item_attempt.status_code == 409
        assert item_attempt.json()["detail"]

        assert client.get("/api/batches/does-not-exist").status_code == 404
        assert client.get("/api/batches/does-not-exist/download").status_code == 404
        assert (
            client.get(f"/api/batches/{batch_id}/items/does-not-exist/download").status_code
            == 404
        )


def test_batch_isolates_failures_and_zips_successes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_probe(path: Path, ffprobe_bin: str | None = None) -> SimpleNamespace:
        if Path(path).read_bytes().startswith(b"BROKEN"):
            raise FFmpegError("Invalid data found when processing input")
        return SimpleNamespace(width=540, height=960)

    def fake_pipeline(
        *,
        input_path: Path,
        old_handle: str,
        new_handle: str,
        output_path: str,
        settings: Settings,
        progress_callback=None,
        preview_before_path: str | None = None,
        preview_after_path: str | None = None,
        report_path: str | None = None,
    ) -> SimpleNamespace:
        assert old_handle == "@oldhandle"
        assert new_handle == "@newhandle"
        assert Path(input_path).is_file()
        if progress_callback:
            progress_callback("rendering", 45.0, "Inpainting & rendering")
        time.sleep(0.1)
        return _write_fake_outputs(output_path, report_path or str(Path(output_path).with_suffix(".json")))

    monkeypatch.setattr(app_module, "probe_video", fake_probe)
    monkeypatch.setattr(app_module, "run_pipeline", fake_pipeline)

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "jobs",
        max_parallel_jobs=2,
        max_batch_files=10,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/batches",
            files=[
                ("files", ("good-one.mp4", b"good one", "video/mp4")),
                ("files", ("broken.mp4", b"BROKEN video bytes", "video/mp4")),
                ("files", ("notes.txt", b"hello", "text/plain")),
                ("files", ("empty.mp4", b"", "video/mp4")),
                ("files", ("good-two.mp4", b"good two", "video/mp4")),
            ],
            data={
                "old_handle": "oldhandle",
                "new_handle": "newhandle",
                "sample_fps": "4",
                "removal_method": "telea",
            },
        )
        assert response.status_code == 202, response.text
        created = response.json()
        assert created["total"] == 5
        assert created["old_handle"] == "@oldhandle"
        assert created["new_handle"] == "@newhandle"
        assert created["sample_fps"] == pytest.approx(4.0)
        assert created["removal_method"] == "telea"
        batch_id = created["id"]

        final = _wait_for_batch(client, batch_id)
        assert final["state"] == "partial"
        assert final["progress"] == pytest.approx(100.0)
        assert final["total"] == 5
        assert final["done"] == 2
        assert final["failed"] == 3
        assert final["processing"] == 0
        assert final["queued"] == 0
        assert final["completed"] == 5
        assert final["zip_url"] == f"/api/batches/{batch_id}/download"
        assert final["download_filename"] == "reelforge-batch-oldhandle-to-newhandle.zip"

        by_name = {item["filename"]: item for item in final["items"]}
        for name in ("good-one.mp4", "good-two.mp4"):
            item = by_name[name]
            assert item["state"] == "done"
            assert item["progress"] == pytest.approx(100.0)
            assert item["error"] is None
            assert item["download_url"] == (
                f"/api/batches/{batch_id}/items/{item['id']}/download"
            )
            assert item["download_filename"] == f"reelforge-{Path(name).stem}.mp4"
            assert item["verification_ran"] is True
            assert item["verification_passed"] is True
            assert item["rendered_frames"] == 12
            assert item["video"]["width"] == 540
            assert item["video"]["height"] == 960
            assert item["video"]["audio_codec"] == "aac"

        assert "Not a readable video" in by_name["broken.mp4"]["error"]
        assert "Unsupported file type" in by_name["notes.txt"]["error"]
        assert "empty" in by_name["empty.mp4"]["error"]
        for name in ("broken.mp4", "notes.txt", "empty.mp4"):
            assert by_name[name]["state"] == "failed"
            assert by_name[name]["progress"] == pytest.approx(100.0)
            assert by_name[name]["download_url"] is None

        zip_response = client.get(final["zip_url"])
        assert zip_response.status_code == 200
        assert zip_response.headers["content-type"].startswith("application/zip")
        assert "reelforge-batch-oldhandle-to-newhandle.zip" in zip_response.headers.get(
            "content-disposition", ""
        )
        with zipfile.ZipFile(io.BytesIO(zip_response.content)) as archive:
            assert set(archive.namelist()) == {
                "reelforge-good-one.mp4",
                "reelforge-good-two.mp4",
                "failed.txt",
            }
            assert archive.read("reelforge-good-one.mp4") == FAKE_OUTPUT
            assert archive.read("reelforge-good-two.mp4") == FAKE_OUTPUT
            failed_text = archive.read("failed.txt").decode("utf-8")
        assert "broken.mp4" in failed_text
        assert "notes.txt" in failed_text
        assert "empty.mp4" in failed_text
        assert "Not a readable video" in failed_text
        assert "Unsupported file type" in failed_text

        good_item = by_name["good-one.mp4"]
        item_download = client.get(good_item["download_url"])
        assert item_download.status_code == 200
        assert item_download.headers["content-type"].startswith("video/mp4")
        assert "reelforge-good-one.mp4" in item_download.headers.get(
            "content-disposition", ""
        )
        assert item_download.content == FAKE_OUTPUT

        failed_item = by_name["broken.mp4"]
        failed_download = client.get(
            f"/api/batches/{batch_id}/items/{failed_item['id']}/download"
        )
        assert failed_download.status_code == 409
        assert "Not a readable video" in failed_download.json()["detail"]


@pytest.mark.parametrize(
    ("workers", "count", "expected_peak"),
    [(2, 5, 2), (4, 4, 4)],
)
def test_batch_queue_respects_max_parallel_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    count: int,
    expected_peak: int,
) -> None:
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_probe(path: Path, ffprobe_bin: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(width=540, height=960)

    def fake_pipeline(
        *,
        input_path: Path,
        old_handle: str,
        new_handle: str,
        output_path: str,
        settings: Settings,
        progress_callback=None,
        preview_before_path: str | None = None,
        preview_after_path: str | None = None,
        report_path: str | None = None,
    ) -> SimpleNamespace:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.25)
            return _write_fake_outputs(
                output_path,
                report_path or str(Path(output_path).with_suffix(".json")),
                frames=5,
            )
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(app_module, "probe_video", fake_probe)
    monkeypatch.setattr(app_module, "run_pipeline", fake_pipeline)

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "jobs",
        max_parallel_jobs=workers,
        max_batch_files=10,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/batches",
            files=[
                ("files", (f"clip-{index:02d}.mp4", b"video bytes", "video/mp4"))
                for index in range(count)
            ],
            data={"old_handle": "oldhandle", "new_handle": "newhandle"},
        )
        assert response.status_code == 202, response.text
        final = _wait_for_batch(client, response.json()["id"])
        assert final["state"] == "done"
        assert final["progress"] == pytest.approx(100.0)
        assert final["total"] == count
        assert final["done"] == count
        assert final["failed"] == 0
        assert peak == expected_peak
        assert peak <= workers


@requires_ocr
def test_real_six_video_batch_with_corrupt_row_and_zip(tmp_path: Path) -> None:
    variants = sorted((ROOT / "examples" / "batch").glob("*.mp4"))
    if len(variants) != 6:
        pytest.skip("expected six example batch videos")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "jobs",
        output_preset="ultrafast",
        output_crf=23,
        max_parallel_jobs=2,
        tesseract_cmd=resolve_tesseract(),
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/batches",
            files=[
                ("files", (path.name, path.read_bytes(), "video/mp4"))
                for path in variants
            ]
            + [("files", ("corrupt-clip.mp4", b"not a real video", "video/mp4"))],
            data={
                "old_handle": "oldhandle",
                "new_handle": "newhandle",
                "sample_fps": "4",
                "removal_method": "telea",
            },
        )
        assert response.status_code == 202, response.text
        created = response.json()
        assert created["total"] == 7
        assert created["failed"] == 1
        assert created["done"] == 0
        assert created["queued"] + created["processing"] == 6
        batch_id = created["id"]

        final = _wait_for_batch(client, batch_id, timeout=180.0)
        assert final["state"] == "partial", final
        assert final["progress"] == pytest.approx(100.0)
        assert final["total"] == 7
        assert final["done"] == 6
        assert final["failed"] == 1
        assert final["processing"] == 0
        assert final["queued"] == 0
        assert final["completed"] == 7
        assert final["zip_url"] == f"/api/batches/{batch_id}/download"
        assert final["download_filename"] == "reelforge-batch-oldhandle-to-newhandle.zip"

        by_name = {item["filename"]: item for item in final["items"]}
        expected_names = {path.name for path in variants}
        assert expected_names.issubset(by_name)
        for name in sorted(expected_names):
            item = by_name[name]
            assert item["state"] == "done", item
            assert item["progress"] == pytest.approx(100.0)
            assert item["error"] is None
            assert item["download_url"]
            assert item["download_filename"] == f"reelforge-{Path(name).stem}.mp4"
            assert item["verification_ran"] is True
            assert item["verification_passed"] is True, item
            assert item["samples_matched"] and item["samples_matched"] > 0
            assert item["rendered_frames"] and item["rendered_frames"] > 0
            assert item["video"]["width"] == 540
            assert item["video"]["height"] == 960
            assert item["video"]["audio_codec"] == "aac"
            assert item["video"]["has_audio"] is True

        corrupt = by_name["corrupt-clip.mp4"]
        assert corrupt["state"] == "failed"
        assert corrupt["progress"] == pytest.approx(100.0)
        assert corrupt["download_url"] is None
        assert "Not a readable video" in corrupt["error"]

        zip_response = client.get(final["zip_url"])
        assert zip_response.status_code == 200
        assert zip_response.headers["content-type"].startswith("application/zip")
        assert "reelforge-batch-oldhandle-to-newhandle.zip" in zip_response.headers.get(
            "content-disposition", ""
        )
        expected_zip_names = {
            f"reelforge-{path.stem}.mp4" for path in variants
        } | {"failed.txt"}
        with zipfile.ZipFile(io.BytesIO(zip_response.content)) as archive:
            assert set(archive.namelist()) == expected_zip_names
            for name in expected_zip_names - {"failed.txt"}:
                content = archive.read(name)
                assert len(content) > 10000
                assert content[4:8] == b"ftyp"
            failed_text = archive.read("failed.txt").decode("utf-8")
        assert "corrupt-clip.mp4" in failed_text
        assert "Not a readable video" in failed_text

        first_name = sorted(expected_names)[0]
        first_item = by_name[first_name]
        item_download = client.get(first_item["download_url"])
        assert item_download.status_code == 200
        assert item_download.headers["content-type"].startswith("video/mp4")
        assert first_item["download_filename"] in item_download.headers.get(
            "content-disposition", ""
        )
        assert len(item_download.content) > 10000
        downloaded_path = tmp_path / "downloaded.mp4"
        downloaded_path.write_bytes(item_download.content)
        info = probe_video(downloaded_path, "ffprobe")
        assert info.width == 540
        assert info.height == 960
        assert info.has_audio is True
        assert info.audio_codec == "aac"
