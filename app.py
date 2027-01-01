from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from reelforge.config import ConfigError, ReelForgeError, Settings, load_settings, validate_handle_pair
from reelforge.ffmpeg_io import FFmpegError, probe_video
from reelforge.pipeline import run_pipeline

LOGGER = logging.getLogger("reelforge.app")
UI_PATH = ROOT_DIR / "ui" / "index.html"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
ALLOWED_REMOVAL_METHODS = {"telea", "ns", "median"}
CHUNK_SIZE = 1024 * 1024


def _job_public(job: dict[str, Any]) -> dict[str, Any]:
    job_id = job["id"]
    version = int(job.get("created_at", 0) * 1000)
    before_exists = Path(job["preview_before_path"]).is_file()
    after_exists = Path(job["preview_after_path"]).is_file()
    output_exists = Path(job["output_path"]).is_file()
    ready = job["state"] == "done" and output_exists
    return {
        "id": job_id,
        "state": job["state"],
        "stage": job["stage"],
        "progress": job["progress"],
        "message": job["message"],
        "old_handle": job["old_handle"],
        "new_handle": job["new_handle"],
        "sample_fps": job.get("sample_fps"),
        "removal_method": job.get("removal_method"),
        "original_filename": job["original_filename"],
        "error": job.get("error"),
        "warning": job.get("warning"),
        "preview_before_url": (
            f"/api/jobs/{job_id}/preview/before?v={version}" if before_exists else None
        ),
        "preview_after_url": (
            f"/api/jobs/{job_id}/preview/after?v={version}" if after_exists else None
        ),
        "stream_url": f"/api/jobs/{job_id}/stream" if ready else None,
        "download_url": f"/api/jobs/{job_id}/download" if ready else None,
        "download_filename": job.get("download_filename"),
        "verification_passed": job.get("verification_passed"),
        "verification_ran": job.get("verification_ran"),
        "samples_matched": job.get("samples_matched"),
        "samples_total": job.get("samples_total"),
        "rendered_frames": job.get("rendered_frames"),
        "attempts": job.get("attempts"),
        "video": job.get("video"),
        "render_style": job.get("render_style"),
        "verification": job.get("verification"),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
    }


def _update_job(app: FastAPI, job_id: str, **fields: Any) -> None:
    with app.state.jobs_lock:
        job = app.state.jobs.get(job_id)
        if job is None:
            return
        job.update(fields)
        job["updated_at"] = time.time()


def _video_summary(report: dict[str, Any]) -> dict[str, Any] | None:
    output = report.get("output")
    if not isinstance(output, dict):
        return None
    return {
        "width": output.get("width"),
        "height": output.get("height"),
        "fps": output.get("fps"),
        "fps_str": output.get("fps_str"),
        "frame_count": output.get("frame_count"),
        "duration": output.get("duration"),
        "video_codec": output.get("video_codec"),
        "audio_codec": output.get("audio_codec"),
        "has_audio": output.get("has_audio"),
    }


def _verification_summary(report: dict[str, Any]) -> dict[str, Any] | None:
    verification = report.get("verification")
    if not isinstance(verification, dict):
        return None
    return {
        "sample_count": verification.get("sample_count"),
        "old_handle_frames": verification.get("old_handle_frames"),
        "new_handle_frames": verification.get("new_handle_frames"),
        "passed": verification.get("passed"),
    }


def _job_settings(base: Settings, sample_fps: float, removal_method: str) -> Settings:
    if not 0.5 <= float(sample_fps) <= 30.0:
        raise ConfigError("samples per second must be between 0.5 and 30.")
    if removal_method not in ALLOWED_REMOVAL_METHODS:
        allowed = ", ".join(sorted(ALLOWED_REMOVAL_METHODS))
        raise ConfigError(f"removal_method must be one of: {allowed}.")
    payload = base.model_dump()
    payload["sample_fps"] = float(sample_fps)
    payload["removal_method"] = removal_method
    return Settings(**payload)


def _run_job(app: FastAPI, job_id: str) -> None:
    with app.state.jobs_lock:
        job = dict(app.state.jobs[job_id])
    settings: Settings = job["settings"]
    _update_job(
        app,
        job_id,
        state="running",
        stage="starting",
        progress=1.0,
        message="Starting pipeline",
        error=None,
    )

    def on_progress(stage: str, percent: float, message: str) -> None:
        _update_job(
            app,
            job_id,
            stage=stage,
            progress=round(float(percent), 1),
            message=message,
        )

    try:
        result = run_pipeline(
            input_path=job["input_path"],
            old_handle=job["old_handle"],
            new_handle=job["new_handle"],
            output_path=job["output_path"],
            settings=settings,
            progress_callback=on_progress,
            preview_before_path=job["preview_before_path"],
            preview_after_path=job["preview_after_path"],
            report_path=job["report_path"],
        )
        report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
        present_count = sum(1 for item in result.detections if item.present)
        _update_job(
            app,
            job_id,
            state="done",
            stage="done",
            progress=100.0,
            message="Finished",
            warning=result.warning,
            error=None,
            verification_passed=result.verification_passed,
            verification_ran=result.verification_ran,
            samples_matched=present_count,
            samples_total=len(result.detections),
            rendered_frames=result.attempts[-1].frames_rendered if result.attempts else 0,
            attempts=len(result.attempts),
            video=_video_summary(report),
            render_style=report.get("render_style"),
            verification=_verification_summary(report),
        )
    except ReelForgeError as exc:
        LOGGER.warning("Job %s failed: %s", job_id, exc)
        _update_job(
            app,
            job_id,
            state="error",
            stage="error",
            message="Processing failed",
            error=str(exc),
        )
    except Exception as exc:
        LOGGER.exception("Job %s failed unexpectedly", job_id)
        _update_job(
            app,
            job_id,
            state="error",
            stage="error",
            message="Processing failed",
            error=f"Unexpected error: {exc}",
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or load_settings(os.getenv("REELFORGE_CONFIG"))
    jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    executor = ThreadPoolExecutor(
        max_workers=active_settings.job_workers,
        thread_name_prefix="reelforge-job",
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="ReelForge",
        description="Local AI video editor — handle replacement, inpainting, and audio-preserving export.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = active_settings
    app.state.jobs = jobs
    app.state.jobs_lock = jobs_lock
    app.state.executor = executor

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        if not UI_PATH.is_file():
            raise HTTPException(status_code=500, detail="UI file is missing.")
        return FileResponse(UI_PATH, media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "product": "ReelForge",
            "ffmpeg": shutil.which(active_settings.ffmpeg_bin) is not None,
            "tesseract": (
                Path(active_settings.tesseract_cmd).is_file()
                if active_settings.tesseract_cmd
                else shutil.which("tesseract") is not None
            ),
        }

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        request: Request,
        file: UploadFile = File(...),
        old_handle: str = Form(...),
        new_handle: str = Form(...),
        sample_fps: float = Form(4.0),
        removal_method: str = Form("telea"),
    ) -> dict[str, Any]:
        try:
            old, new = validate_handle_pair(old_handle, new_handle)
            job_settings = _job_settings(active_settings, sample_fps, removal_method)
        except (ConfigError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        original_name = file.filename or "upload.mp4"
        extension = Path(original_name).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{extension or 'none'}'. Allowed: {allowed}.",
            )

        job_id = uuid.uuid4().hex
        job_dir = job_settings.data_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / f"input{extension}"
        max_bytes = job_settings.max_upload_mb * 1024 * 1024
        total_bytes = 0
        try:
            with input_path.open("wb") as handle:
                while True:
                    chunk = await file.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds the {job_settings.max_upload_mb} MB limit.",
                        )
                    handle.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="The uploaded file is empty.")
            await run_in_threadpool(
                probe_video,
                input_path,
                job_settings.ffprobe_bin,
            )
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except FFmpegError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=400,
                detail=f"The uploaded file is not a readable video: {exc}",
            ) from exc
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=f"Could not store upload: {exc}") from exc
        finally:
            await file.close()

        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(original_name).stem).strip("-._")
        download_filename = f"reelforge-{safe_stem or 'video'}.mp4"
        now = time.time()
        job: dict[str, Any] = {
            "id": job_id,
            "state": "queued",
            "stage": "queued",
            "progress": 0.0,
            "message": "Queued",
            "old_handle": old,
            "new_handle": new,
            "sample_fps": job_settings.sample_fps,
            "removal_method": job_settings.removal_method,
            "original_filename": original_name,
            "input_path": str(input_path),
            "output_path": str(job_dir / "output.mp4"),
            "preview_before_path": str(job_dir / "preview_before.jpg"),
            "preview_after_path": str(job_dir / "preview_after.jpg"),
            "report_path": str(job_dir / "report.json"),
            "download_filename": download_filename,
            "settings": job_settings,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "warning": None,
        }
        with jobs_lock:
            jobs[job_id] = job
        executor.submit(_run_job, app, job_id)
        with jobs_lock:
            public = _job_public(jobs[job_id])
        return public

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found.")
            return _job_public(job)

    @app.get("/api/jobs/{job_id}/preview/{kind}")
    async def get_preview(job_id: str, kind: str) -> FileResponse:
        if kind not in {"before", "after"}:
            raise HTTPException(status_code=404, detail="Preview not found.")
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found.")
            path = Path(
                job["preview_before_path"] if kind == "before" else job["preview_after_path"]
            )
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Preview is not ready yet.")
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/jobs/{job_id}/stream")
    async def stream(job_id: str) -> FileResponse:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found.")
            state = job["state"]
            output_path = Path(job["output_path"])
            error = job.get("error")
        if state != "done" or not output_path.is_file():
            raise HTTPException(status_code=409, detail=error or "The processed video is not ready.")
        return FileResponse(
            output_path,
            media_type="video/mp4",
            headers={"Cache-Control": "no-store", "Accept-Ranges": "bytes"},
        )

    @app.get("/api/jobs/{job_id}/download")
    async def download(job_id: str) -> FileResponse:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found.")
            state = job["state"]
            output_path = Path(job["output_path"])
            filename = job["download_filename"]
            error = job.get("error")
        if state != "done" or not output_path.is_file():
            detail = error or "The processed video is not ready."
            raise HTTPException(status_code=409, detail=detail)
        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename=filename,
        )

    @app.exception_handler(ReelForgeError)
    async def reelforge_error_handler(_: Request, exc: ReelForgeError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    return app


app = create_app()


if __name__ == "__main__":
    active = app.state.settings
    uvicorn.run(app, host=active.host, port=active.port, log_level="info")
