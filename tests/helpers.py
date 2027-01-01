from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _find_font() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


FONT_PATH = _find_font()


def resolve_tesseract() -> str | None:
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    local_wrapper = Path.home() / ".local/bin/tesseract"
    if local_wrapper.is_file():
        return str(local_wrapper)
    return None


def smooth_background(width: int, height: int, t: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(1, width - 1)
    yn = yy / max(1, height - 1)
    wave = 0.5 + 0.5 * np.sin(2 * np.pi * (xn * 1.1 + t * 0.22))
    glow = np.exp(
        -(
            ((xn - 0.72) ** 2) / 0.09
            + ((yn - 0.32 - 0.03 * np.sin(t * 1.7)) ** 2) / 0.055
        )
    )
    blue = 82.0 + 34.0 * yn + 24.0 * wave + 30.0 * glow
    green = 56.0 + 30.0 * xn + 20.0 * (1.0 - yn) + 20.0 * glow
    red = 35.0 + 26.0 * (1.0 - yn) + 14.0 * wave + 18.0 * glow
    frame = np.stack([blue, green, red], axis=2)
    return np.clip(frame, 0, 255).astype(np.uint8)


def make_frame(
    width: int,
    height: int,
    t: float = 0.0,
    caption: str | None = None,
    font_size: int = 42,
    origin: tuple[int, int] = (60, 700),
    fill: tuple[int, int, int] = (255, 255, 255),
    outline: tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 3,
) -> np.ndarray:
    frame = smooth_background(width, height, t)
    if caption:
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        font = ImageFont.truetype(FONT_PATH, font_size)
        draw.text(
            origin,
            caption,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=outline,
        )
        frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return frame


def text_box(
    text: str,
    font_size: int,
    origin: tuple[int, int],
    stroke_width: int = 3,
    frame_size: tuple[int, int] = (540, 960),
) -> tuple[int, int, int, int]:
    mask = Image.new("L", frame_size, 0)
    draw = ImageDraw.Draw(mask)
    font = ImageFont.truetype(FONT_PATH, font_size)
    draw.text(
        origin,
        text,
        font=font,
        fill=255,
        stroke_width=stroke_width,
        stroke_fill=255,
    )
    bbox = mask.getbbox()
    assert bbox is not None
    return bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]


def make_synthetic_video(
    path: str | Path,
    width: int = 540,
    height: int = 960,
    fps: int = 30,
    duration: float = 3.0,
    caption: str = "@oldhandle",
    caption_start: float = 0.5,
    caption_end: float = 2.5,
    font_size: int = 42,
    origin: tuple[int, int] = (60, 700),
    with_audio: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame_count = int(round(duration * fps))
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "-",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration}",
            ]
        )
    cmd.extend(["-map", "0:v:0"])
    if with_audio:
        cmd.extend(["-map", "1:a:0"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "96k"])
    cmd.extend(["-movflags", "+faststart", str(target)])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for index in range(frame_count):
            timestamp = index / fps
            active_caption = caption if caption_start <= timestamp < caption_end else None
            frame = make_frame(
                width,
                height,
                timestamp,
                active_caption,
                font_size=font_size,
                origin=origin,
            )
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed creating synthetic video: {stderr}")
    return target
