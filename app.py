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
import zipfile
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

from reelforge.config import (
    ConfigError,
    ReelForgeError,
    Settings,
    handle_compact,
    load_settings,
    validate_handle_pair,
)
from reelforge.ffmpeg_io import FFmpegError, probe_video
from reelforge.pipeline import run_pipeline

LOGGER = logging.getLogger("reelforge.app")
UI_PATH = ROOT_DIR / "ui" / "index.html"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
ALLOWED_REMOVAL_METHODS = {"telea", "ns", "median"}
CHUNK_SIZE = 1024 * 1024
TERMINAL_ITEM_STATES = {"done", "failed"}
TERMINAL_BATCH_STATES = {"done", "partial", "failed"}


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


def _display_filename(raw_name: str | None) -> str:
    normalized = (raw_name or "upload.mp4").replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    parts = [part.replace("..", "_") for part in parts]
    return "/".join(parts) or "upload.mp4"


def _unique_zip_name(filename: str, used: set[str]) -> str:
    if filename not in used:
        used.add(filename)
        return filename
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 2
    candidate = f"{stem}-{counter}{suffix}"
    while candidate in used:
        counter += 1
        candidate = f"{stem}-{counter}{suffix}"
    used.add(candidate)
    return candidate


def _short_error(message: str, limit: int = 600) -> str:
    text = " ".join(message.strip().splitlines())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _base_batch_item(item_id: str, filename: str, now: float) -> dict[str, Any]:
    return {
        "id": item_id,
        "filename": filename,
        "state": "queued",
        "progress": 0.0,
        "stage": "queued",
        "message": "Waiting in queue",
        "error": None,
        "input_path": None,
        "output_path": None,
        "preview_before_path": None,
        "preview_after_path": None,
        "report_path": None,
        "download_filename": None,
        "zip_name": None,
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "finished_at": None,
        "warning": None,
        "verification_passed": None,
        "verification_ran": None,
        "samples_matched": None,
        "samples_total": None,
        "rendered_frames": None,
        "attempts": None,
        "video": None,
        "render_style": None,
        "verification": None,
    }


def _batch_public(batch: dict[str, Any]) -> dict[str, Any]:
    batch_id = batch["id"]
    items = batch["items"]
    total = len(items)
    done = sum(1 for item in items if item["state"] == "done")
    failed = sum(1 for item in items if item["state"] == "failed")
    processing = sum(1 for item in items if item["state"] == "processing")
    queued = sum(1 for item in items if item["state"] == "queued")
    completed = done + failed
    if total == 0:
        state = "failed"
        progress = 0.0
    elif queued or processing:
        started = processing > 0 or completed > 0
        state = "running" if started else "queued"
        progress = sum(
            100.0 if item["state"] in TERMINAL_ITEM_STATES else float(item["progress"])
            for item in items
        ) / total
    elif failed == 0:
        state = "done"
        progress = 100.0
    elif done == 0:
        state = "failed"
        progress = 100.0
    else:
        state = "partial"
        progress = 100.0

    if state == "queued":
        message = "Waiting for a worker"
    elif state == "running":
        message = f"{completed} of {total} finished · {processing} processing · {queued} queued"
        if failed:
            message += f" · {failed} failed"
    elif state == "done":
        message = f"All {total} videos finished"
    elif state == "partial":
        message = f"{done} of {total} videos finished · {failed} failed"
    else:
        message = f"All {total} videos failed"
    terminal = state in TERMINAL_BATCH_STATES
    zip_ready = terminal and done > 0

    public_items = []
    for item in items:
        output_exists = bool(item.get("output_path")) and Path(item["output_path"]).is_file()
        public_items.append(
            {
                "id": item["id"],
                "filename": item["filename"],
                "state": item["state"],
                "progress": round(float(item["progress"]), 1),
                "stage": item["stage"],
                "message": item["message"],
                "error": item.get("error"),
                "download_url": (
                    f"/api/batches/{batch_id}/items/{item['id']}/download"
                    if item["state"] == "done" and output_exists
                    else None
                ),
                "download_filename": item.get("download_filename"),
                "verification_passed": item.get("verification_passed"),
                "verification_ran": item.get("verification_ran"),
                "samples_matched": item.get("samples_matched"),
                "samples_total": item.get("samples_total"),
                "rendered_frames": item.get("rendered_frames"),
                "attempts": item.get("attempts"),
                "video": item.get("video"),
                "warning": item.get("warning"),
            }
        )

    return {
        "id": batch_id,
        "state": state,
        "progress": round(float(progress), 1),
        "message": message,
        "old_handle": batch["old_handle"],
        "new_handle": batch["new_handle"],
        "sample_fps": batch.get("sample_fps"),
        "removal_method": batch.get("removal_method"),
        "total": total,
        "done": done,
        "failed": failed,
        "processing": processing,
        "queued": queued,
        "completed": completed,
        "zip_url": f"/api/batches/{batch_id}/download" if zip_ready else None,
        "download_filename": batch.get("download_filename"),
        "items": public_items,
        "created_at": batch.get("created_at"),
        "updated_at": batch.get("updated_at"),
    }


def _update_batch_item(app: FastAPI, batch_id: str, item_id: str, **fields: Any) -> None:
    with app.state.jobs_lock:
        batch = app.state.batches.get(batch_id)
        if batch is None:
            return
        item = next((entry for entry in batch["items"] if entry["id"] == item_id), None)
        if item is None:
            return
        item.update(fields)
        now = time.time()
        item["updated_at"] = now
        batch["updated_at"] = now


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


def _run_batch_item(app: FastAPI, batch_id: str, item_id: str) -> None:
    with app.state.jobs_lock:
        batch = app.state.batches.get(batch_id)
        if batch is None:
            return
        settings: Settings = batch["settings"]
        old_handle = batch["old_handle"]
        new_handle = batch["new_handle"]
        item = next((entry for entry in batch["items"] if entry["id"] == item_id), None)
        if item is None:
            return
        snapshot = dict(item)

    _update_batch_item(
        app,
        batch_id,
        item_id,
        state="processing",
        stage="starting",
        progress=1.0,
        message="Starting pipeline",
        started_at=time.time(),
        error=None,
    )

    def on_progress(stage: str, percent: float, message: str) -> None:
        _update_batch_item(
            app,
            batch_id,
            item_id,
            stage=stage,
            progress=round(float(percent), 1),
            message=message,
        )

    try:
        result = run_pipeline(
            input_path=snapshot["input_path"],
            old_handle=old_handle,
            new_handle=new_handle,
            output_path=snapshot["output_path"],
            settings=settings,
            progress_callback=on_progress,
            preview_before_path=snapshot["preview_before_path"],
            preview_after_path=snapshot["preview_after_path"],
            report_path=snapshot["report_path"],
        )
        report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
        present_count = sum(1 for detection in result.detections if detection.present)
        _update_batch_item(
            app,
            batch_id,
            item_id,
            state="done",
            stage="done",
            progress=100.0,
            message="Finished",
            error=None,
            warning=result.warning,
            verification_passed=result.verification_passed,
            verification_ran=result.verification_ran,
            samples_matched=present_count,
            samples_total=len(result.detections),
            rendered_frames=result.attempts[-1].frames_rendered if result.attempts else 0,
            attempts=len(result.attempts),
            video=_video_summary(report),
            render_style=report.get("render_style"),
            verification=_verification_summary(report),
            finished_at=time.time(),
        )
    except ReelForgeError as exc:
        LOGGER.warning("Batch %s item %s failed: %s", batch_id, item_id, exc)
        _update_batch_item(
            app,
            batch_id,
            item_id,
            state="failed",
            stage="failed",
            progress=100.0,
            message="Failed",
            error=_short_error(str(exc)),
            finished_at=time.time(),
        )
    except Exception as exc:
        LOGGER.exception("Batch %s item %s failed unexpectedly", batch_id, item_id)
        _update_batch_item(
            app,
            batch_id,
            item_id,
            state="failed",
            stage="failed",
            progress=100.0,
            message="Failed",
            error=_short_error(f"Unexpected error: {exc}"),
            finished_at=time.time(),
        )


def _build_batch_zip(app: FastAPI, batch_id: str) -> Path | None:
    with app.state.jobs_lock:
        batch = app.state.batches.get(batch_id)
        if batch is None:
            return None
        batch_dir = Path(batch["dir"])
        items = [dict(item) for item in batch["items"]]
    zip_path = batch_dir / "outputs.zip"
    if zip_path.is_file():
        return zip_path
    temp_path = batch_dir / f"outputs-{uuid.uuid4().hex}.zip"
    failed_lines: list[str] = []
    try:
        with zipfile.ZipFile(
            temp_path,
            "w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            for item in items:
                if item["state"] == "done":
                    output = Path(item["output_path"])
                    if output.is_file():
                        archive.write(output, arcname=item["zip_name"])
                elif item["state"] == "failed":
                    failed_lines.append(f"{item['filename']}: {item.get('error') or 'failed'}")
            if failed_lines:
                archive.writestr("failed.txt", "\n".join(failed_lines) + "\n")
        os.replace(temp_path, zip_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return zip_path


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or load_settings(os.getenv("REELFORGE_CONFIG"))
    jobs: dict[str, dict[str, Any]] = {}
    batches: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    executor = ThreadPoolExecutor(
        max_workers=active_settings.max_parallel_jobs,
        thread_name_prefix="reelforge-job",
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="ReelForge",
        description="Local AI video editor — handle replacement, batch processing, inpainting, and audio-preserving export.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = active_settings
    app.state.jobs = jobs
    app.state.batches = batches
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
            "max_parallel_jobs": active_settings.max_parallel_jobs,
            "max_batch_files": active_settings.max_batch_files,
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

    @app.post("/api/batches", status_code=202)
    async def create_batch(
        request: Request,
        files: list[UploadFile] = File(...),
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

        if not files:
            raise HTTPException(status_code=400, detail="At least one video is required.")
        if len(files) > job_settings.max_batch_files:
            raise HTTPException(
                status_code=400,
                detail=f"A batch can contain at most {job_settings.max_batch_files} videos.",
            )

        batch_id = uuid.uuid4().hex
        batch_dir = job_settings.data_dir / "batches" / batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)
        max_bytes = job_settings.max_upload_mb * 1024 * 1024
        used_names: set[str] = set()
        items: list[dict[str, Any]] = []
        queued_item_ids: list[str] = []

        for upload in files:
            raw_name = upload.filename or "upload.mp4"
            display_name = _display_filename(raw_name)
            base_name = Path(display_name).name
            extension = Path(base_name).suffix.lower()
            item_id = uuid.uuid4().hex
            now_item = time.time()
            item = _base_batch_item(item_id, display_name, now_item)
            item_dir = batch_dir / "items" / item_id
            try:
                if extension not in ALLOWED_EXTENSIONS:
                    allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
                    item.update(
                        state="failed",
                        stage="failed",
                        progress=100.0,
                        message="Failed",
                        error=f"Unsupported file type '{extension or 'none'}'. Allowed: {allowed}.",
                        started_at=now_item,
                        finished_at=now_item,
                    )
                    items.append(item)
                    continue

                item_dir.mkdir(parents=True, exist_ok=True)
                input_path = item_dir / f"input{extension}"
                total_bytes = 0
                too_large = False
                with input_path.open("wb") as handle:
                    while True:
                        chunk = await upload.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            too_large = True
                            break
                        handle.write(chunk)
                if too_large:
                    shutil.rmtree(item_dir, ignore_errors=True)
                    item.update(
                        state="failed",
                        stage="failed",
                        progress=100.0,
                        message="Failed",
                        error=f"Exceeds the {job_settings.max_upload_mb} MB per-video limit.",
                        started_at=now_item,
                        finished_at=now_item,
                    )
                    items.append(item)
                    continue
                if total_bytes == 0:
                    shutil.rmtree(item_dir, ignore_errors=True)
                    item.update(
                        state="failed",
                        stage="failed",
                        progress=100.0,
                        message="Failed",
                        error="The uploaded file is empty.",
                        started_at=now_item,
                        finished_at=now_item,
                    )
                    items.append(item)
                    continue

                await run_in_threadpool(probe_video, input_path, job_settings.ffprobe_bin)
                safe_stem = (
                    re.sub(r"[^A-Za-z0-9._-]+", "-", Path(base_name).stem).strip("-._")
                    or "video"
                )
                download_filename = _unique_zip_name(f"reelforge-{safe_stem}.mp4", used_names)
                item.update(
                    input_path=str(input_path),
                    output_path=str(item_dir / "output.mp4"),
                    preview_before_path=str(item_dir / "preview_before.jpg"),
                    preview_after_path=str(item_dir / "preview_after.jpg"),
                    report_path=str(item_dir / "report.json"),
                    download_filename=download_filename,
                    zip_name=download_filename,
                )
                items.append(item)
                queued_item_ids.append(item_id)
            except FFmpegError as exc:
                shutil.rmtree(item_dir, ignore_errors=True)
                item.update(
                    state="failed",
                    stage="failed",
                    progress=100.0,
                    message="Failed",
                    error=_short_error(f"Not a readable video: {exc}"),
                    started_at=now_item,
                    finished_at=now_item,
                )
                items.append(item)
            except Exception as exc:
                LOGGER.exception("Could not prepare batch upload %s", display_name)
                shutil.rmtree(item_dir, ignore_errors=True)
                item.update(
                    state="failed",
                    stage="failed",
                    progress=100.0,
                    message="Failed",
                    error=_short_error(f"Could not read upload: {exc}"),
                    started_at=now_item,
                    finished_at=now_item,
                )
                items.append(item)
            finally:
                await upload.close()

        now = time.time()
        old_slug = handle_compact(old)[:20] or "batch"
        new_slug = handle_compact(new)[:20] or "new"
        batch: dict[str, Any] = {
            "id": batch_id,
            "dir": str(batch_dir),
            "old_handle": old,
            "new_handle": new,
            "sample_fps": job_settings.sample_fps,
            "removal_method": job_settings.removal_method,
            "settings": job_settings,
            "items": items,
            "download_filename": f"reelforge-batch-{old_slug}-to-{new_slug}.zip",
            "created_at": now,
            "updated_at": now,
        }
        with jobs_lock:
            batches[batch_id] = batch
        for item_id in queued_item_ids:
            executor.submit(_run_batch_item, app, batch_id, item_id)
        with jobs_lock:
            return _batch_public(batches[batch_id])

    @app.get("/api/batches/{batch_id}")
    async def get_batch(batch_id: str) -> dict[str, Any]:
        with jobs_lock:
            batch = batches.get(batch_id)
            if batch is None:
                raise HTTPException(status_code=404, detail="Batch not found.")
            return _batch_public(batch)

    @app.get("/api/batches/{batch_id}/download")
    async def download_batch(batch_id: str) -> FileResponse:
        with jobs_lock:
            batch = batches.get(batch_id)
            if batch is None:
                raise HTTPException(status_code=404, detail="Batch not found.")
            public = _batch_public(batch)
            filename = batch["download_filename"]
        if not public["zip_url"]:
            detail = (
                "The batch is still processing."
                if public["state"] not in TERMINAL_BATCH_STATES
                else "No successful outputs are available to zip."
            )
            raise HTTPException(status_code=409, detail=detail)
        zip_path = await run_in_threadpool(_build_batch_zip, app, batch_id)
        if zip_path is None or not zip_path.is_file():
            raise HTTPException(status_code=409, detail="The batch ZIP is not ready.")
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=filename,
        )

    @app.get("/api/batches/{batch_id}/items/{item_id}/download")
    async def download_batch_item(batch_id: str, item_id: str) -> FileResponse:
        with jobs_lock:
            batch = batches.get(batch_id)
            if batch is None:
                raise HTTPException(status_code=404, detail="Batch not found.")
            item = next((entry for entry in batch["items"] if entry["id"] == item_id), None)
            if item is None:
                raise HTTPException(status_code=404, detail="Batch item not found.")
            state = item["state"]
            output_path = Path(item["output_path"]) if item.get("output_path") else None
            filename = item.get("download_filename")
            error = item.get("error")
        if state != "done" or output_path is None or not output_path.is_file():
            raise HTTPException(status_code=409, detail=error or "This video is not ready.")
        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename=filename or "reelforge-video.mp4",
        )

    @app.exception_handler(ReelForgeError)
    async def reelforge_error_handler(_: Request, exc: ReelForgeError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    return app


app = create_app()


if __name__ == "__main__":
    active = app.state.settings
    uvicorn.run(app, host=active.host, port=active.port, log_level="info")
