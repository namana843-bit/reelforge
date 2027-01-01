# ReelForge

An AI video editor for vertical video. Its first job: replace a burned-in `@handle` (or a name)
in a Reel or Short with your own, keeping the same position, size, colour and outline. Built for
the case where the caption was baked into the pixels by the original creator.

![before and after](examples/before_after/side_by_side.jpg)

Top row: the handle alone. Bottom row: the handle inside a sentence, where the rest of the
sentence stays untouched. Both frames come from the same 8 second test clip, one `reelforge run`.

## The handle replacement feature

1. Reads the video and finds the text you want to replace (Tesseract OCR, sampled a few times a second).
2. Builds a pixel mask of the glyphs and their outline or drop shadow.
3. Removes the text: a clean plate from just before the caption appears when the camera allows it,
   otherwise OpenCV inpainting, then a feathered blend so no rectangle edge shows.
4. Draws your name at the detected position, matching the old glyph height, colour and stroke.
5. Re-encodes with the original audio stream copied through untouched.

## Requirements

- Python 3.9+
- `ffmpeg` and `ffprobe` on `PATH`
- `tesseract` on `PATH` (Debian/Ubuntu: `sudo apt install tesseract-ocr`)
- A bold sans font; DejaVu Sans Bold is used by default

## Install

```bash
git clone https://github.com/namana843-bit/reelforge.git
cd reelforge
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
reelforge doctor          # checks ffmpeg, tesseract, opencv and the font
```

## Quick start

```bash
reelforge run \
  --input reel.mp4 \
  --old "@theirhandle" \
  --new "@yourhandle" \
  --output reel_clean.mp4
```

Output defaults to `<input>_swapped.mp4`. Progress and the detection report go to stderr with
`--verbose`; add `--json` for a machine-readable result.

### Or use the web UI

The same pipeline runs behind a local web page: drop a video, type the old and the new
handle, watch the progress, preview a before/after frame and download the result.

```bash
pip install -r requirements.txt
python -m app            # http://127.0.0.1:8000
```

The page is one HTML file with no build step; the backend is FastAPI and calls
`reelforge.pipeline.run_swap`, so the CLI and the UI behave the same. Uploads and
renders live under `work/<job-id>/` on your machine.

### Check detection before encoding

```bash
reelforge detect --input reel.mp4 --old "@theirhandle"
```

Prints every frame range where the handle was read, with the box it will replace. If the box is
wrong, nothing else will be right, so start here.

### Config file

```bash
cp config.example.json my-reel.json
reelforge run --config my-reel.json
```

CLI flags override the config file. Any key in `config.example.json` can also be passed as a flag;
`--config` is only a way to keep a recipe for a series of videos.

## Common options

| Flag | What it does |
| --- | --- |
| `--old` / `--new` | The text to remove and the text to draw |
| `--font` | TTF/OTF for the new name (default: DejaVu Sans Bold) |
| `--color` | Text colour as `#rrggbb` (default: sampled from the old text) |
| `--stroke-width`, `--stroke-color` | Outline; automatic when omitted |
| `--size-scale` | Multiply the detected glyph height |
| `--align` | `center` (default), `left`, `right` inside the old box |
| `--offset DX DY` | Nudge the new name in pixels |
| `--detect-fps` | OCR samples per second (default 2.0) |
| `--detect-region X Y W H` | Only OCR this area. Big speedup on fixed caption zones |
| `--method` | `auto` (default), `plate`, or `cv2` |
| `--crf`, `--preset` | x264 quality and speed (default 18 / medium) |

## How it decides what to remove

The old handle's box comes from OCR, so the tool only touches the words it actually read. In
`follow @theirhandle for more` it replaces the handle and leaves the other words alone. The mask
covers the glyph pixels plus the thin ring around them, which is where captions keep their dark
outline; leaving that ring behind is what makes inpainting smear black into the hole.

See [docs/how-it-works.md](docs/how-it-works.md) for the full pipeline.

## Limits

These are real, not disclaimers:

- **The caption must be readable by Tesseract.** Small, low contrast, or heavily stylised fonts
  fail detection. Fix with `--detect-region`, a higher `--detect-fps`, or a lower `--threshold`.
- **The box is treated as fixed within a region.** Animated captions that slide or pop per word are
  detected per frame but replaced at the median position of the region. Keep `--detect-fps` high on
  those and expect some drift.
- **Removal quality depends on the background.** On a flat or slowly changing background the fill
  is invisible. Over a busy, fast moving texture the inpainted area is a soft smudge. It sits behind
  the new name, but it is a reconstruction, not the real background.
- **A longer new name has to shrink** to stay inside the space the old one occupied
  (`max_width_ratio`, default 1.1). Text is not re-wrapped.
- **Vertical video is the target.** Nothing breaks on other aspect ratios, but caption layouts and
  safe areas were tuned for 9:16.
- **Re-encoding is lossy.** CRF 18 keeps it close; the source is not preserved bit for bit.

## Performance

Measured on a 6 vCPU box, 1080x1920, 30 fps:

- detection: about 1 second per OCR sample at `--detect-fps 2`
- swap + encode: about 4x realtime (a 7.5 s clip takes ~31 s)

The encode dominates. `--preset veryfast` roughly halves it.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

20 tests cover box maths, config parsing, mask building, text matching, rendering, and one full
end-to-end swap on a generated clip that checks the old handle is gone, the new one is readable, and
the audio stream survives.

## Project layout

```
src/reelforge/
  cli.py         argument parsing and the run/detect/doctor commands
  config.py      settings dataclasses, JSON/YAML loading, validation
  ffmpeg_io.py   probing, frame streaming, encoding with the original audio
  detect.py      OCR, fuzzy handle matching, grouping hits into regions
  mask.py        background-difference mask, glyph-hole filling, outline coverage
  inpaint.py     clean-plate fill, OpenCV inpainting, feathering
  render.py      font sizing, text drawing, alpha compositing
  pipeline.py    detect -> remove -> render -> encode
  models.py      Box, TextHit, Region, VideoInfo, SwapResult
app.py           FastAPI server for the local web UI
web/index.html   single-page UI (vanilla JS, no build step)
```

## License

MIT. See [LICENSE](LICENSE).

## Credits

The demo clip in `examples/` is "Walk behind street sweeper" from Wikimedia Commons (CC BY-SA);
the caption was burned in for the test. Details in [examples/README.md](examples/README.md).
