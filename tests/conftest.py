import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

from handleswap.ffmpeg_io import require_tool  # noqa: E402


@pytest.fixture(scope="session")
def tools_available():
    for name in ("ffmpeg", "ffprobe", "tesseract"):
        try:
            require_tool(name)
        except Exception:  # pragma: no cover
            pytest.skip(f"{name} is not installed", allow_module_level=True)


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory, tools_available):
    """A short vertical clip with a burned-in handle, built with ffmpeg drawtext."""
    path = tmp_path_factory.mktemp("media") / "sample.mp4"
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if not os.path.exists(font):
        pytest.skip("DejaVu font missing")
    vf = (
        "drawtext=fontfile={font}:text='@oldtag':fontcolor=white:fontsize=54:"
        "borderw=4:bordercolor=black:x=(w-text_w)/2:y=380:enable='between(t,0.2,1.0)'"
    ).format(font=font)
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=20:duration=1.4",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.4",
        "-vf", vf, "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path),
    ], check=True)
    return str(path)
