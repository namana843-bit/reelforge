from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from .config import ReelForgeError, Settings


class FFmpegError(ReelForgeError):
    """Raised when ffmpeg or ffprobe fails or output validation does not pass."""


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps_num: int
    fps_den: int
    fps: float
    frame_count: int
    duration: float
    video_codec: str
    pix_fmt: str
    has_audio: bool
    audio_codec: str | None
    rotation: int = 0

    @property
    def fps_str(self) -> str:
        return f"{self.fps_num}/{self.fps_den}"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["path"] = str(self.path)
        data["fps_str"] = self.fps_str
        return data


@dataclass
class FrameStreamStats:
    frames_in: int
    applied_frames: int


def _run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise FFmpegError(f"Required executable not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"Command timed out after {timeout}s: {cmd[0]}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise FFmpegError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{detail}")
    return proc


def _parse_fraction(value: str | None) -> Fraction | None:
    if not value:
        return None
    try:
        fraction = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return None
    if fraction.numerator <= 0 or fraction.denominator <= 0:
        return None
    return fraction


def _rotation_from_stream(stream: dict) -> int:
    rotation = 0
    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            try:
                rotation = int(round(float(side_data["rotation"])))
            except (TypeError, ValueError):
                pass
    if rotation == 0:
        tags = stream.get("tags") or {}
        if "rotate" in tags:
            try:
                rotation = int(round(float(tags["rotate"])))
            except (TypeError, ValueError):
                rotation = 0
    return rotation % 360


def probe_video(path: str | Path, ffprobe_bin: str = "ffprobe") -> VideoInfo:
    video_path = Path(path)
    if not video_path.is_file():
        raise FFmpegError(f"Video not found: {video_path}")
    proc = _run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
    )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"ffprobe returned invalid JSON for {video_path}") from exc

    streams = payload.get("streams") or []
    video_stream = next(
        (
            stream
            for stream in streams
            if stream.get("codec_type") == "video"
            and not (stream.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video_stream is None:
        raise FFmpegError(f"No video stream found in {video_path}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fps_fraction = _parse_fraction(video_stream.get("avg_frame_rate"))
    if fps_fraction is None:
        fps_fraction = _parse_fraction(video_stream.get("r_frame_rate"))
    if fps_fraction is None:
        raise FFmpegError(f"Could not determine frame rate for {video_path}")

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    rotation = _rotation_from_stream(video_stream)
    if rotation in (90, 270):
        width, height = height, width

    format_info = payload.get("format") or {}
    duration_raw = format_info.get("duration") or video_stream.get("duration")
    try:
        duration = float(duration_raw) if duration_raw not in (None, "N/A") else 0.0
    except (TypeError, ValueError):
        duration = 0.0

    frame_count = 0
    nb_frames = video_stream.get("nb_frames")
    if nb_frames not in (None, "N/A"):
        try:
            frame_count = int(nb_frames)
        except (TypeError, ValueError):
            frame_count = 0
    fps = float(fps_fraction)
    if frame_count <= 0 and duration > 0:
        frame_count = int(round(duration * fps))
    if frame_count <= 0:
        counted = _run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(video_path),
            ]
        )
        try:
            frame_count = int((counted.stdout or "").strip().splitlines()[0])
        except (ValueError, IndexError):
            frame_count = 0
    if duration <= 0 and frame_count > 0:
        duration = frame_count / fps

    return VideoInfo(
        path=video_path,
        width=width,
        height=height,
        fps_num=fps_fraction.numerator,
        fps_den=fps_fraction.denominator,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
        video_codec=str(video_stream.get("codec_name") or ""),
        pix_fmt=str(video_stream.get("pix_fmt") or ""),
        has_audio=audio_stream is not None,
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream is not None else None,
        rotation=rotation,
    )


def sample_video_frames(video_path: str | Path, out_dir: str | Path, settings: Settings) -> list[Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for old_frame in directory.glob("sample_*.jpg"):
        old_frame.unlink()
    pattern = str(directory / "sample_%06d.jpg")
    cmd = [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        f"fps={settings.sample_fps:g}",
        "-q:v",
        "2",
        "-start_number",
        "1",
        pattern,
    ]
    _run(cmd)
    frames = sorted(directory.glob("sample_*.jpg"))
    if not frames:
        raise FFmpegError(f"No frames could be sampled from {video_path}")
    return frames


def extract_frame(
    video_path: str | Path,
    frame_index: int,
    info: VideoInfo,
    settings: Settings,
) -> np.ndarray:
    if frame_index < 0:
        frame_index = 0
    if info.frame_count > 0:
        frame_index = min(frame_index, info.frame_count - 1)
    cmd = [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise FFmpegError(f"Required executable not found: {cmd[0]}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()[-2000:]
        raise FFmpegError(f"Could not extract frame {frame_index} from {video_path}: {detail}")
    expected = info.width * info.height * 3
    if len(proc.stdout) != expected:
        raise FFmpegError(
            f"Frame {frame_index} had {len(proc.stdout)} bytes, expected {expected} "
            f"for {info.width}x{info.height}"
        )
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(info.height, info.width, 3).copy()


def _read_exact(stream, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_error_file(handle) -> str:
    try:
        handle.seek(0)
        return handle.read().decode("utf-8", errors="replace").strip()[-2000:]
    except Exception:
        return ""


def _kill(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass


def transform_video_frames(
    input_path: str | Path,
    output_path: str | Path,
    info: VideoInfo,
    transform: Callable[[np.ndarray, int], tuple[np.ndarray, bool]],
    settings: Settings,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> FrameStreamStats:
    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    frame_bytes = info.width * info.height * 3
    output_pix_fmt = "yuv420p" if info.width % 2 == 0 and info.height % 2 == 0 else "yuv444p"
    decode_cmd = [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    encode_cmd = [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{info.width}x{info.height}",
        "-framerate",
        info.fps_str,
        "-i",
        "-",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        settings.output_codec,
        "-preset",
        settings.output_preset,
        "-crf",
        str(settings.output_crf),
        "-pix_fmt",
        output_pix_fmt,
        "-c:a",
        "copy",
        "-r",
        info.fps_str,
        "-movflags",
        "+faststart",
        str(target),
    ]

    decoder: subprocess.Popen | None = None
    encoder: subprocess.Popen | None = None
    processed = 0
    applied = 0

    with tempfile.TemporaryFile() as decode_err, tempfile.TemporaryFile() as encode_err:
        try:
            decoder = subprocess.Popen(
                decode_cmd,
                stdout=subprocess.PIPE,
                stderr=decode_err,
            )
            encoder = subprocess.Popen(
                encode_cmd,
                stdin=subprocess.PIPE,
                stderr=encode_err,
            )
            assert decoder.stdout is not None
            assert encoder.stdin is not None

            while True:
                raw = _read_exact(decoder.stdout, frame_bytes)
                if not raw:
                    break
                if len(raw) != frame_bytes:
                    raise FFmpegError(
                        f"Truncated frame from decoder: got {len(raw)} of {frame_bytes} bytes"
                    )
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(info.height, info.width, 3)
                output_frame, was_applied = transform(frame, processed)
                if output_frame.shape != (info.height, info.width, 3):
                    raise FFmpegError(
                        f"Transform returned shape {output_frame.shape}, expected "
                        f"{(info.height, info.width, 3)}"
                    )
                if output_frame.dtype != np.uint8:
                    raise FFmpegError(f"Transform returned dtype {output_frame.dtype}, expected uint8")
                try:
                    encoder.stdin.write(np.ascontiguousarray(output_frame).tobytes())
                except BrokenPipeError as exc:
                    raise FFmpegError("ffmpeg encoder closed its input unexpectedly.") from exc
                processed += 1
                if was_applied:
                    applied += 1
                if progress_callback is not None:
                    progress_callback(processed, info.frame_count, applied)

            encoder.stdin.close()
            decoder_rc = decoder.wait()
            encoder_rc = encoder.wait()
            if decoder_rc != 0:
                raise FFmpegError(
                    f"ffmpeg decode failed ({decoder_rc}): {_read_error_file(decode_err)}"
                )
            if encoder_rc != 0:
                raise FFmpegError(
                    f"ffmpeg encode failed ({encoder_rc}): {_read_error_file(encode_err)}"
                )
            if processed == 0:
                raise FFmpegError("No frames were decoded from the input video.")
            if not target.is_file() or target.stat().st_size == 0:
                raise FFmpegError("ffmpeg did not produce an output file.")
        except Exception:
            _kill(encoder)
            _kill(decoder)
            for proc in (decoder, encoder):
                if proc is not None:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            if target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass
            raise

    return FrameStreamStats(frames_in=processed, applied_frames=applied)


def validate_output(
    source: VideoInfo,
    output_path: str | Path,
    settings: Settings,
    expected_frames: int | None = None,
) -> VideoInfo:
    output = probe_video(output_path, settings.ffprobe_bin)
    problems: list[str] = []
    if (output.width, output.height) != (source.width, source.height):
        problems.append(
            f"resolution changed from {source.width}x{source.height} to "
            f"{output.width}x{output.height}"
        )
    if abs(output.fps - source.fps) > 0.01:
        problems.append(f"frame rate changed from {source.fps:.3f} to {output.fps:.3f}")
    if source.has_audio:
        if not output.has_audio:
            problems.append("audio stream is missing from the output")
        elif output.audio_codec != source.audio_codec:
            problems.append(
                f"audio codec changed from {source.audio_codec} to {output.audio_codec}"
            )
    elif output.has_audio:
        problems.append("output unexpectedly contains an audio stream")
    if expected_frames is not None and expected_frames > 0 and output.frame_count != expected_frames:
        problems.append(
            f"frame count changed from {expected_frames} processed frames to {output.frame_count}"
        )
    if problems:
        raise FFmpegError("Output validation failed: " + "; ".join(problems))
    return output
