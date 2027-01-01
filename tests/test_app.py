from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app
from helpers import resolve_tesseract
from reelforge.config import Settings

requires_ocr = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or resolve_tesseract() is None,
    reason="ffmpeg and Tesseract are required for the web job flow test",
)


def test_index_is_reelforge_editor_and_health_endpoint(tmp_path: Path) -> None:
    app = create_app(Settings(_env_file=None, data_dir=tmp_path / "jobs"))
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        html = response.text
        assert "ReelForge" in html
        assert "Drop your Reels or Shorts here" in html
        assert "Choose folder" in html
        assert "batchPanel" in html
        assert "batchZipBtn" in html
        assert "Samples per second" in html
        assert "Removal method" in html
        assert "Download MP4" in html
        assert "progressBar" in html
        assert "ReelForge — AI video editor" in html

        health = client.get("/api/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["product"] == "ReelForge"
        assert "ffmpeg" in payload and "tesseract" in payload
        assert payload["max_parallel_jobs"] == 2
        assert payload["max_batch_files"] == 100


def test_job_creation_validation(tmp_path: Path) -> None:
    app = create_app(Settings(_env_file=None, data_dir=tmp_path / "jobs"))
    with TestClient(app) as client:
        base_data = {"old_handle": "@oldhandle", "new_handle": "@newhandle"}
        fake_file = {"file": ("clip.mp4", b"not a real video", "video/mp4")}

        missing_file = client.post("/api/jobs", data=base_data)
        assert missing_file.status_code == 422

        invalid_handle = client.post(
            "/api/jobs",
            files=fake_file,
            data={**base_data, "old_handle": "bad handle"},
        )
        assert invalid_handle.status_code == 400

        same_handle = client.post(
            "/api/jobs",
            files=fake_file,
            data={"old_handle": "oldhandle", "new_handle": "@OLDHANDLE"},
        )
        assert same_handle.status_code == 400

        bad_fps = client.post(
            "/api/jobs",
            files=fake_file,
            data={**base_data, "sample_fps": "0.1"},
        )
        assert bad_fps.status_code == 400
        assert "samples per second" in bad_fps.json()["detail"]

        bad_method = client.post(
            "/api/jobs",
            files=fake_file,
            data={**base_data, "removal_method": "magic"},
        )
        assert bad_method.status_code == 400
        assert "removal_method" in bad_method.json()["detail"]

        bad_extension = client.post(
            "/api/jobs",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data=base_data,
        )
        assert bad_extension.status_code == 400

        fake_video = client.post("/api/jobs", files=fake_file, data=base_data)
        assert fake_video.status_code == 400
        assert "not a readable video" in fake_video.json()["detail"]

        if (tmp_path / "jobs").exists():
            assert not any((tmp_path / "jobs").iterdir())


@requires_ocr
def test_web_job_flow_upload_poll_preview_download(
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "jobs",
        output_preset="ultrafast",
        output_crf=23,
        max_parallel_jobs=1,
        tesseract_cmd=resolve_tesseract(),
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs",
            files={"file": ("my reel.mp4", synthetic_video.read_bytes(), "video/mp4")},
            data={
                "old_handle": "oldhandle",
                "new_handle": "newhandle",
                "sample_fps": "4",
                "removal_method": "ns",
            },
        )
        assert response.status_code == 202, response.text
        job = response.json()
        assert job["old_handle"] == "@oldhandle"
        assert job["new_handle"] == "@newhandle"
        assert job["sample_fps"] == pytest.approx(4.0)
        assert job["removal_method"] == "ns"
        job_id = job["id"]

        final_job = job
        for _ in range(160):
            status_response = client.get(f"/api/jobs/{job_id}")
            assert status_response.status_code == 200
            final_job = status_response.json()
            if final_job["state"] in {"done", "error"}:
                break
            time.sleep(0.25)

        assert final_job["state"] == "done", final_job.get("error")
        assert final_job["progress"] == pytest.approx(100.0)
        assert final_job["verification_ran"] is True
        assert final_job["verification_passed"] is True
        assert final_job["samples_matched"] == 8
        assert final_job["samples_total"] == 12
        assert final_job["rendered_frames"] == 60
        assert final_job["attempts"] == 1
        assert final_job["video"]["width"] == 540
        assert final_job["video"]["height"] == 960
        assert final_job["video"]["audio_codec"] == "aac"
        assert final_job["download_filename"] == "reelforge-my-reel.mp4"
        assert final_job["download_url"]
        assert final_job["stream_url"]
        assert final_job["preview_before_url"]
        assert final_job["preview_after_url"]

        for key in ("preview_before_url", "preview_after_url"):
            preview = client.get(final_job[key])
            assert preview.status_code == 200
            assert preview.headers["content-type"].startswith("image/jpeg")
            assert len(preview.content) > 1000

        download = client.get(final_job["download_url"])
        assert download.status_code == 200
        assert download.headers["content-type"].startswith("video/mp4")
        assert "attachment" in download.headers.get("content-disposition", "")
        assert "reelforge-my-reel.mp4" in download.headers.get("content-disposition", "")
        assert len(download.content) > 10000
        assert download.content[4:8] == b"ftyp"

        stream = client.get(final_job["stream_url"])
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("video/mp4")
        assert "attachment" not in stream.headers.get("content-disposition", "")
        assert stream.content[4:8] == b"ftyp"
