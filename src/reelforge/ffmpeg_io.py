"""ffmpeg/ffprobe plumbing: probing, frame streaming and encoding."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator, Optional

import numpy as np

from .models import VideoInfo


class FFmpegError(RuntimeError):
    pass


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegError(
            f"'{name}' was not found on PATH. Install ffmpeg (it ships ffprobe too) "
            "and make sure both are callable."
        )
    return path


def _run(cmd: list, stdin_bytes: Optional[bytes] = None) -> bytes:
    proc = subprocess.run(cmd, input=stdin_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise FFmpegError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr.decode('utf-8', 'replace')[-2000:]}"
        )
    return proc.stdout


def _parse_rate(value: str) -> float:
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 30.0


def probe(path: str) -> VideoInfo:
    """Return decoded size, fps, frame count and audio presence for ``path``."""
    ffprobe = require_tool("ffprobe")
    raw = _run([
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ])
    data = json.loads(raw.decode("utf-8", "replace"))
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise FFmpegError(f"no video stream found in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    fps = _parse_rate(video.get("avg_frame_rate") or video.get("r_frame_rate") or "30")
    if fps <= 0:
        fps = _parse_rate(video.get("r_frame_rate") or "30")

    duration = 0.0
    for candidate in (video.get("duration"), data.get("format", {}).get("duration")):
        try:
            duration = float(candidate)
            if duration > 0:
                break
        except (TypeError, ValueError):
            continue

    # Decode one frame to get the *displayed* size (phones store rotation metadata).
    png = _run([require_tool("ffmpeg"), "-v", "error", "-i", path, "-frames:v", "1",
                "-f", "image2", "-c:v", "png", "-"])
    from io import BytesIO
    from PIL import Image

    with Image.open(BytesIO(png)) as img:
        width, height = img.size

    frame_count = int(video.get("nb_frames") or 0)
    if frame_count <= 0 and duration > 0:
        frame_count = int(round(duration * fps))
    if frame_count <= 0:
        raise FFmpegError(f"could not determine frame count for {path}")

    return VideoInfo(path=path, width=width, height=height, fps=fps,
                     frame_count=frame_count, duration=duration, has_audio=has_audio)


def iter_frames(path: str, info: VideoInfo) -> Iterator[np.ndarray]:
    """Yield every decoded frame as an HxWx3 uint8 RGB array."""
    cmd = [require_tool("ffmpeg"), "-v", "error", "-i", path,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = info.width * info.height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf or len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(info.height, info.width, 3)
    finally:
        proc.stdout.close()
        err = proc.stderr.read()
        proc.stderr.close()
        proc.wait()
        if proc.returncode not in (0, None) and err:
            sys.stderr.write(err.decode("utf-8", "replace")[-1000:])


def sample_frames(path: str, info: VideoInfo, fps: float,
                  region: Optional[tuple] = None,
                  start: Optional[float] = None,
                  duration: Optional[float] = None) -> Iterator[tuple]:
    """Yield (time_seconds, rgb_array) at ``fps`` samples per second.

    ``region`` is an optional (x, y, w, h) crop applied before yielding, which
    keeps OCR fast when the caption zone is known. ``start``/``duration`` limit
    the read to a window of the file.
    """
    if fps <= 0:
        raise ValueError("sample fps must be positive")
    cmd = [require_tool("ffmpeg"), "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = info.width * info.height * 3
    index = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf or len(buf) < size:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(info.height, info.width, 3)
            if region is not None:
                x, y, w, h = region
                frame = frame[y:y + h, x:x + w]
            yield (start or 0.0) + index / fps, frame
            index += 1
    finally:
        proc.stdout.close()
        proc.stderr.close()
        proc.wait()


@dataclass
class EncodeSettings:
    crf: int = 18
    preset: str = "medium"
    audio: str = "copy"
    pixel_format: str = "yuv420p"
    extra_args: tuple = ()


class FrameWriter:
    """Stream raw RGB frames into ffmpeg and mux the source audio back in."""

    def __init__(self, source: str, info: VideoInfo, output: str, settings: EncodeSettings):
        self.settings = settings
        cmd = [
            require_tool("ffmpeg"), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{info.width}x{info.height}",
            "-r", f"{info.fps:.6f}",
            "-i", "-",
            "-i", source,
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", settings.preset,
            "-crf", str(settings.crf), "-pix_fmt", settings.pixel_format,
            "-movflags", "+faststart",
        ]
        if info.has_audio and settings.audio != "none":
            cmd += ["-c:a", settings.audio]
        else:
            cmd += ["-an"]
        cmd += list(settings.extra_args)
        cmd += [output]
        self.output = output
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            self._proc.stdin.close()
        err = self._proc.stderr.read()
        self._proc.stderr.close()
        self._proc.wait()
        if self._proc.returncode != 0:
            raise FFmpegError(
                "encoding failed:\n" + err.decode("utf-8", "replace")[-2000:]
            )

    def __enter__(self) -> "FrameWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            try:
                self._proc.kill()
            except Exception:  # pragma: no cover - best effort cleanup
                pass
            return
        self.close()


def frame_at(path: str, info: VideoInfo, time_s: float) -> Optional[np.ndarray]:
    """Decode exactly one frame at ``time_s`` (seek is accurate, not keyframe-only)."""
    cmd = [require_tool("ffmpeg"), "-v", "error", "-ss", f"{max(0.0, time_s):.3f}",
           "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = info.width * info.height * 3
    if len(proc.stdout) < size:
        return None
    return np.frombuffer(proc.stdout[:size], dtype=np.uint8).reshape(info.height, info.width, 3)
