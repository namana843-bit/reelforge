"""Command line entry point for handle-swap."""
from __future__ import annotations

import argparse
import json
import shutil
import sys

from .config import ConfigError, Settings, load_settings
from .ffmpeg_io import FFmpegError, probe
from .pipeline import detect_regions, run_swap


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="handleswap",
        description="Replace a burned-in @handle in a vertical video with a new name.",
    )
    parser.add_argument("--version", action="version", version="handleswap 1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="detect the old handle, remove it and render the new name")
    run.add_argument("--input", "-i", required=True, help="source video (mp4/mov)")
    run.add_argument("--old", required=True, help="text to remove, e.g. '@oldhandle'")
    run.add_argument("--new", required=True, help="replacement text, e.g. '@yourname'")
    run.add_argument("--output", "-o", help="output path (default: <input>_swapped.mp4)")
    run.add_argument("--config", help="JSON or YAML config file")
    run.add_argument("--font", help="TTF/OTF font for the new name")
    run.add_argument("--color", help="text colour as #rrggbb (default: sampled from the old text)")
    run.add_argument("--stroke-width", type=float, help="outline width in px (default: automatic)")
    run.add_argument("--stroke-color", help="outline colour as #rrggbb")
    run.add_argument("--size-scale", type=float, help="multiply the detected glyph height")
    run.add_argument("--align", choices=["center", "left", "right"], help="alignment inside the old box")
    run.add_argument("--offset", nargs=2, type=int, metavar=("DX", "DY"), help="nudge the new text")
    run.add_argument("--detect-fps", type=float, help="OCR sample rate (default 2.0)")
    run.add_argument("--detect-region", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                     help="only OCR this area (faster on fixed caption zones)")
    run.add_argument("--method", choices=["auto", "plate", "cv2"], help="removal strategy")
    run.add_argument("--crf", type=int, help="x264 quality, lower is better (default 18)")
    run.add_argument("--preset", help="x264 preset (default medium)")
    run.add_argument("--verbose", "-v", action="store_true", help="progress on stderr")
    run.add_argument("--json", action="store_true", help="print the result as JSON")

    det = sub.add_parser("detect", help="report where the old handle appears (no encoding)")
    det.add_argument("--input", "-i", required=True)
    det.add_argument("--old", required=True)
    det.add_argument("--config")
    det.add_argument("--detect-fps", type=float)
    det.add_argument("--detect-region", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    det.add_argument("--json", action="store_true", help="machine-readable output")

    doc = sub.add_parser("doctor", help="check that ffmpeg, tesseract, opencv and a font exist")
    doc.add_argument("--json", action="store_true")
    return parser


def _hex_to_rgb(value: str):
    value = value.strip().lstrip("#")
    if len(value) != 6:
        raise ConfigError(f"colour must be #rrggbb, got {value!r}")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def _apply_overrides(settings: Settings, args) -> Settings:
    if getattr(args, "input", None):
        settings.input = args.input
    if getattr(args, "old", None):
        settings.old_text = args.old
    if getattr(args, "new", None):
        settings.new_text = args.new
    if getattr(args, "output", None):
        settings.output = args.output
    if getattr(args, "font", None):
        settings.style.font_path = args.font
    if getattr(args, "color", None):
        settings.style.color = _hex_to_rgb(args.color)
    if getattr(args, "stroke_width", None) is not None:
        settings.style.stroke_width = args.stroke_width
    if getattr(args, "stroke_color", None):
        settings.style.stroke_color = _hex_to_rgb(args.stroke_color)
    if getattr(args, "size_scale", None):
        settings.style.size_scale = args.size_scale
    if getattr(args, "align", None):
        settings.style.align = args.align
    if getattr(args, "offset", None):
        settings.style.dx, settings.style.dy = args.offset
    if getattr(args, "detect_fps", None):
        settings.detect.fps = args.detect_fps
    if getattr(args, "detect_region", None):
        settings.detect.region = list(args.detect_region)
    if getattr(args, "method", None):
        settings.inpaint.method = args.method
    if getattr(args, "crf", None) is not None:
        settings.encode.crf = args.crf
    if getattr(args, "preset", None):
        settings.encode.preset = args.preset
    if getattr(args, "verbose", False):
        settings.verbose = True
    return settings


def _doctor(as_json: bool) -> int:
    import cv2
    from .render import default_font_path

    report = {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "tesseract": shutil.which("tesseract"),
        "opencv": cv2.__version__,
        "font": None,
        "ok": True,
    }
    try:
        report["font"] = default_font_path()
    except FileNotFoundError:
        pass
    report["ok"] = all(report[k] for k in ("ffmpeg", "ffprobe", "tesseract", "font"))
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            print(f"{key:10} {value}")
    return 0 if report["ok"] else 1


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor(args.json)

    try:
        settings = load_settings(getattr(args, "config", None))
        _apply_overrides(settings, args)
        if args.command == "detect":
            settings.new_text = settings.new_text or "_"
            settings.validate()
            result = detect_regions(settings)
            payload = {
                "video": result.video.to_dict(),
                "hits": [h.to_dict() for h in result.hits],
                "regions": [r.to_dict() for r in result.regions],
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"{result.video.width}x{result.video.height}, {result.video.frame_count} frames")
                if not result.regions:
                    print(f"'{settings.old_text}' not found")
                for region in result.regions:
                    box = region.box
                    print(f"  frames {region.start_frame}-{region.end_frame} "
                          f"({region.frame_count} fr) at {box.x},{box.y} {box.w}x{box.h} "
                          f"conf {region.confidence:.0f}")
            return 0 if result.regions else 2

        settings.validate()
        result = run_swap(settings)
        payload = result.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"wrote {result.output_path}")
            print(f"regions: {len(result.regions)}, frames modified: {result.frames_modified}, "
                  f"{result.elapsed_seconds:.1f}s")
        return 0
    except (ConfigError, FFmpegError, RuntimeError, FileNotFoundError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
