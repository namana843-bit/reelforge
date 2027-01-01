"""Local web UI for handle-swap.

Run it with::

    pip install -r requirements.txt
    python -m app            # http://127.0.0.1:8000

The page lets you drop a vertical video, type the old and the new handle,
preview before/after frames and download the processed mp4. Every job runs the
same pipeline the CLI uses (``handleswap.pipeline.run_swap``), so both front
ends behave identically.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from handleswap.config import Settings
from handleswap.ffmpeg_io import frame_at, probe
from handleswap.pipeline import run_swap

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
WORK_DIR = Path(os.environ.get("HANDLESWAP_WORKDIR", ROOT / "work"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="handle-swap", version="1.0.0")

# job id -> state dict. Small local app: one process, in-memory is enough.
JOBS: Dict[str, dict] = {}
_LOCK = threading.Lock()


def _job_dir(job_id: str) -> Path:
    return WORK_DIR / job_id


def _set(job_id: str, **fields) -> None:
    with _LOCK:
        JOBS.setdefault(job_id, {}).update(fields)


def _run_job(job_id: str, settings: Settings, src: Path) -> None:
    """Worker thread: detect, remove, render, encode."""
    out = _job_dir(job_id) / "out.mp4"
    settings.input = str(src)
    settings.output = str(out)
    settings.verbose = True

    def progress(done: int, total: int) -> None:
        pct = 0 if not total else min(99, int(done * 100 / total))
        _set(job_id, progress=pct, frame=done, total=total)

    try:
        _set(job_id, stage="detecting", progress=2)
        result = run_swap(settings, progress=progress)
        _set(
            job_id,
            stage="done",
            progress=100,
            regions=len(getattr(result, "regions", []) or []),
            elapsed=round(time.time() - getattr(result, "started", time.time()), 2)
            if hasattr(result, "started")
            else None,
        )
    except Exception as exc:  # surfaced to the page, not swallowed
        _set(job_id, stage="error", error=str(exc),
             detail=traceback.format_exc(limit=4))
        return
    if not out.exists():
        _set(job_id, stage="error", error="pipeline finished but no output file was written")
        return
    _set(job_id, stage="done", progress=100, output=str(out),
         size_bytes=out.stat().st_size)


def _preview_png(src: Path, dst: Path, seconds: float) -> bool:
    """Grab one frame as PNG so the page can show it without ffmpeg on the client."""
    try:
        frame = frame_at(str(src), probe(str(src)), seconds)
    except Exception:
        return False
    if frame is None:
        return False
    try:
        from PIL import Image

        Image.fromarray(frame).save(dst, format="PNG")
        return True
    except Exception:
        return False


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/jobs")
async def create_job(
    video: UploadFile = File(...),
    old_handle: str = Form(...),
    new_handle: str = Form(...),
    detect_fps: float = Form(4.0),
    method: str = Form("auto"),
) -> JSONResponse:
    old_handle = old_handle.strip()
    new_handle = new_handle.strip()
    if not old_handle or not new_handle:
        raise HTTPException(400, "both handles are required")

    job_id = uuid.uuid4().hex[:12]
    jdir = _job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)

    suffix = Path(video.filename or "input.mp4").suffix or ".mp4"
    src = jdir / f"input{suffix}"
    with src.open("wb") as fh:
        shutil.copyfileobj(video.file, fh)

    try:
        info = probe(str(src))
    except Exception as exc:
        raise HTTPException(400, f"could not read the video: {exc}") from exc

    settings = Settings(input=str(src), output=str(jdir / "out.mp4"))
    settings.old_text = old_handle
    settings.new_text = new_handle
    settings.detect.fps = float(detect_fps)
    settings.inpaint.method = method

    _set(job_id, stage="queued", progress=0, error=None,
         old_handle=old_handle, new_handle=new_handle,
         video={"width": info.width, "height": info.height,
                "fps": round(info.fps, 3), "duration": round(info.duration, 2),
                "frames": info.frame_count, "audio": info.has_audio})

    threading.Thread(target=_run_job, args=(job_id, settings, src), daemon=True).start()
    return JSONResponse({"job_id": job_id, "video": JOBS[job_id]["video"]})


@app.get("/api/jobs/{job_id}")
def job_state(job_id: str) -> JSONResponse:
    state = JOBS.get(job_id)
    if not state:
        raise HTTPException(404, "unknown job")
    return JSONResponse({k: v for k, v in state.items() if k != "detail"})


@app.get("/api/jobs/{job_id}/preview/{kind}")
def job_preview(job_id: str, kind: str, t: float = 0.0):
    state = JOBS.get(job_id)
    if not state:
        raise HTTPException(404, "unknown job")
    jdir = _job_dir(job_id)
    src = jdir / ("out.mp4" if kind == "after" else "input.mp4")
    if not src.exists():
        for cand in jdir.glob("input.*"):
            src = cand
            break
    if not src.exists():
        raise HTTPException(404, "no video for that side yet")
    png = jdir / f"{kind}_{int(t * 1000)}.png"
    if not png.exists() and not _preview_png(src, png, t):
        raise HTTPException(500, "could not read a frame")
    return FileResponse(png, media_type="image/png")


@app.get("/api/jobs/{job_id}/download")
def job_download(job_id: str):
    state = JOBS.get(job_id)
    if not state:
        raise HTTPException(404, "unknown job")
    out = Path(state.get("output") or "")
    if not out.exists():
        raise HTTPException(409, "the video is not ready yet")
    name = f"{state.get('new_handle', 'output').lstrip('@')}_swapped.mp4"
    return FileResponse(out, media_type="video/mp4", filename=name)


def main() -> None:
    import uvicorn

    host = os.environ.get("HANDLESWAP_HOST", "127.0.0.1")
    port = int(os.environ.get("HANDLESWAP_PORT", "8000"))
    print(f"handle-swap UI on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
