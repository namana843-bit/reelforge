from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .config import ReelForgeError, Settings, load_settings
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reelforge",
        description="ReelForge: replace a burned-in @handle in a vertical video using OCR, inpainting, and PIL.",
    )
    parser.add_argument("--input", "-i", required=True, help="Input video (mp4/mov/m4v).")
    parser.add_argument("--output", "-o", required=True, help="Output mp4 path.")
    parser.add_argument("--old-handle", required=True, help="Handle to remove, e.g. @oldhandle.")
    parser.add_argument("--new-handle", required=True, help="Replacement handle, e.g. @newhandle.")
    parser.add_argument("--config", help="JSON config file (see config.example.json).")
    parser.add_argument("--sample-fps", type=float, help="OCR samples per second (default 4).")
    parser.add_argument("--inpaint-radius", type=float, help="cv2.inpaint radius (default 6).")
    parser.add_argument(
        "--removal-method",
        choices=["telea", "ns", "median"],
        help="Text removal method: Telea inpaint (default), Navier-Stokes inpaint, or median fill.",
    )
    parser.add_argument("--font-path", help="Bold TTF/OTF font for the replacement handle.")
    parser.add_argument("--crf", type=int, help="libx264 CRF quality (default 18).")
    parser.add_argument("--no-verify", action="store_true", help="Skip the output OCR verification pass.")
    parser.add_argument("--report", help="Report JSON path (default next to output).")
    parser.add_argument("--json", action="store_true", help="Print the result summary as JSON.")
    return parser


def _resolve_settings(args: argparse.Namespace) -> Settings:
    overrides: dict[str, object] = {}
    if args.sample_fps is not None:
        overrides["sample_fps"] = args.sample_fps
    if args.inpaint_radius is not None:
        overrides["inpaint_radius"] = args.inpaint_radius
    if args.removal_method:
        overrides["removal_method"] = args.removal_method
    if args.font_path:
        overrides["font_path"] = args.font_path
    if args.crf is not None:
        overrides["output_crf"] = args.crf
    if args.no_verify:
        overrides["verify"] = False
    return load_settings(args.config, **overrides)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = _resolve_settings(args)
    except ReelForgeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    last_percent = -1
    last_stage = ""

    def on_progress(stage: str, percent: float, message: str) -> None:
        nonlocal last_percent, last_stage
        rounded = int(round(percent))
        if rounded != last_percent or stage != last_stage or rounded >= 100:
            last_percent = rounded
            last_stage = stage
            print(f"[{percent:5.1f}%] {stage}: {message}", file=sys.stderr, flush=True)

    try:
        result = run_pipeline(
            input_path=Path(args.input),
            old_handle=args.old_handle,
            new_handle=args.new_handle,
            output_path=Path(args.output),
            settings=settings,
            progress_callback=on_progress,
            report_path=Path(args.report) if args.report else None,
        )
    except ReelForgeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130

    verification_label = "skipped"
    if result.verification_ran:
        verification_label = "passed" if result.verification_passed else "failed"
    summary = {
        "output": str(result.output_path),
        "preview_before": str(result.preview_before_path),
        "preview_after": str(result.preview_after_path),
        "report": str(result.report_path),
        "old_handle": result.old_handle,
        "new_handle": result.new_handle,
        "resolution": f"{result.output_info.width}x{result.output_info.height}",
        "fps": round(result.output_info.fps, 3),
        "audio_codec": result.output_info.audio_codec,
        "samples_matched": sum(1 for item in result.detections if item.present),
        "samples_total": len(result.detections),
        "attempts": len(result.attempts),
        "rendered_frames": result.attempts[-1].frames_rendered if result.attempts else 0,
        "verification": verification_label,
        "warning": result.warning,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Output: {result.output_path}")
        print(
            f"Video: {summary['resolution']} @ {summary['fps']:g} fps, "
            f"audio: {summary['audio_codec'] or 'none'} (copied)"
        )
        print(
            f"Detected: {summary['samples_matched']}/{summary['samples_total']} sampled frames, "
            f"rendered {summary['rendered_frames']} frames in {summary['attempts']} attempt(s)"
        )
        print(f"Verification: {verification_label}")
        print(f"Preview: {result.preview_before_path} -> {result.preview_after_path}")
        print(f"Report: {result.report_path}")
        if result.warning:
            print(f"Warning: {result.warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
