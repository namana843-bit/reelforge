# ReelForge

**ReelForge is a local AI video editor.** Its first tool replaces a burned-in `@handle` in a vertical Reel or Short: OCR finds the old handle, OpenCV removes it by inpainting the background, and PIL draws a new handle in the same place with matching glyph height, fill colour, and outline. The original audio is copied with ffmpeg, and the output keeps the source resolution and frame rate. The web editor works on one clip or a whole batch: multi-select files, drop several clips, or pick a folder, apply one old → new handle to every video, watch per-video and overall progress, and download every successful output as a ZIP.

Everything runs on your machine. No API keys, no cloud uploads.

![ReelForge editor after a successful handle replacement](assets/reelforge-ui.jpg)

*The ReelForge single-video editor: large stage/drop zone, side-panel controls, synced before/after preview player, timeline scrub, split-compare divider, progress bar, verification summary, and download.*

![ReelForge batch queue with six videos done and a ZIP download](assets/reelforge-batch.jpg)

*Batch mode: one old → new handle across six videos, per-video status rows (queued, processing, done, failed), overall progress and counts, verified outputs, individual MP4 links, and a combined ZIP download.*

![Before and after a handle replacement](assets/before-after.jpg)

*Real frames from the included demo clip (`examples/demo.mp4` → `examples/demo-output.mp4`): `@oldhandle` is removed by inpainting and `@reelforge` is redrawn at the same size and position.*

## Quick start

### Requirements

- Python **3.11+**
- `ffmpeg` and `ffprobe` with `libx264` and AAC support
- Tesseract OCR 5 with English training data (`tesseract-ocr` + `tesseract-ocr-eng` on Debian/Ubuntu)
- A bold sans-serif font (ReelForge auto-detects DejaVu Sans Bold, Liberation Sans Bold, Noto Sans Bold, Arial Bold, and `fc-match sans:bold`; set `font_path` to use a specific brand font)

Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv ffmpeg tesseract-ocr tesseract-ocr-eng fonts-dejavu-core
```

macOS (Homebrew):

```bash
brew install python@3.11 ffmpeg tesseract
```

### Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the runtime dependencies and the package in editable mode (`-e .`), which also provides the `reelforge` CLI entry point.

### Run the web editor

```bash
python -m app
```

Open **http://127.0.0.1:8000**. The server binds to localhost on port 8000 by default. Use `REELFORGE_PORT`, `REELFORGE_HOST`, or `REELFORGE_CONFIG` to change that.

```bash
REELFORGE_PORT=8010 python -m app
REELFORGE_CONFIG=/path/to/config.json python -m app
```

If Tesseract is not on `PATH`, point ReelForge at it explicitly:

```bash
REELFORGE_TESSERACT_CMD=/usr/bin/tesseract python -m app
```

### CLI

```bash
reelforge \
  --input examples/demo.mp4 \
  --output out/demo-forged.mp4 \
  --old-handle @oldhandle \
  --new-handle @reelforge
```

Or run the module directly:

```bash
python -m reelforge.cli \
  --input examples/demo.mp4 \
  --output out/demo-forged.mp4 \
  --old-handle @oldhandle \
  --new-handle @reelforge
```

Useful options:

| Option | Purpose |
| --- | --- |
| `--config config.example.json` | Load pipeline settings from JSON |
| `--sample-fps 4` | OCR samples per second (default 4) |
| `--removal-method telea` | `telea` (default), `ns`, or `median` |
| `--inpaint-radius 6` | `cv2.inpaint` radius |
| `--font-path /path/to/Bold.ttf` | Font used for the new handle |
| `--crf 18` | libx264 quality |
| `--no-verify` | Skip the output OCR verification pass |
| `--report path.json` | Choose the report path |
| `--json` | Print a machine-readable summary |

The CLI writes the processed MP4, a before/after JPEG preview, and a JSON report next to the output unless paths are overridden. The CLI and web app call the same `reelforge.pipeline.run_pipeline()` function.

## Using the web editor

1. **Add videos** to the large stage:
   - **Single video:** click **Browse files** or drop one clip. MP4, MOV, M4V, WebM, and MKV are accepted up to 300 MB each. The player loads the original clip so you can inspect it immediately.
   - **Batch:** select several files in the file picker, drop several clips at once, or click **Choose folder** to queue a folder of videos. ReelForge filters unsupported or oversized items, shows one row per video, and caps batches at `max_batch_files` (default 100). Drag/drop or **Change files** replaces the current selection.
2. **Set the handles** in the right-side panel. Type handles without `@`; ReelForge adds it. Letters, numbers, dots, and underscores are accepted, up to 50 characters. Old and new handles must differ. In batch mode the same old → new pair is applied to every video.
3. **Pick samples per second** — `2`, `4`, `6`, or `8`. The default `4` matches the pipeline's 4 fps OCR default. Higher values scan faster cuts more densely at the cost of processing time.
4. **Pick a removal method**:
   - **Telea inpaint** (default): OpenCV Telea diffusion with radius 6. Smooth, natural fills for most backgrounds.
   - **Navier–Stokes inpaint**: OpenCV Navier–Stokes diffusion with radius 6. Preserves stronger edges around text.
   - **Background median fill**: replaces text with a local median background patch. Fastest on clean gradients, less accurate on textured backgrounds.
5. **Click Forge video** (single) or **Forge N videos** (batch). The progress bar shows the active stage (detect, inpaint, render, verify), percentage, and frame/sample counts. In batch mode the stage shows overall progress, queued/processing/done/failed counts, and a row for every video.
6. **Batch queue behaviour**:
   - A shared local server queue runs up to `max_parallel_jobs` videos at a time (default `2`, configurable from `1` to `4`). Single-video jobs use the same queue.
   - Each row moves through **Queued → Processing → Done** (or **Failed**) with its own progress bar, stage message, and final verification summary.
   - One failed video never stops the rest. Unsupported, empty, oversized, unreadable, or pipeline-failed videos are marked **Failed** on their own row with the error shown inline; successful videos still finish.
   - When the batch reaches a terminal state, **Download ZIP** (in the stage header and the side panel) packages every successful output as `reelforge-<name>.mp4`; if any rows failed, the ZIP also includes `failed.txt` listing each failed filename and error. Each done row also has its own **MP4** link. The batch filename is `reelforge-batch-<old>-to-<new>.zip`.
7. **Inspect a single-video result in the preview player.** When processing finishes, the forged clip loads beside the original:
   - Scrub the **timeline** to show before and after frames at any chosen timestamp.
   - Press **Play** to play both clips in sync; audio comes from the forged clip.
   - Drag the **divider** over the video, or use the **Compare** slider, to wipe between before and after. `50 / 50` resets the split.
8. **Review the result card**: resolution, frame rate, audio codec, OCR sample rate, samples matched, frames redrawn, removal method, attempts, and the verification line. Batch mode summarizes videos, done/failed counts, frames redrawn, verified outputs, and ZIP status.
9. **Click Download MP4** (single) or **Download ZIP** (batch). The download button is prominent once the job is done. Single filenames are `reelforge-<your-video-name>.mp4`; batch ZIPs are `reelforge-batch-<old>-to-<new>.zip`.

Jobs run in a small local thread pool. Uploaded files, outputs, previews, reports, and batch ZIPs live under `~/.cache/reelforge/jobs/` by default (override with `REELFORGE_DATA_DIR`). The job and batch registries are in memory, so restarting the server clears history; files already written remain on disk.

## How the pipeline works

ReelForge's handle replacement is an OCR → mask → inpaint → redraw → verify pipeline:

1. **Probe and sample.** `ffprobe` reads display resolution, frame rate, frame count, and audio stream. Frames are sampled at the chosen samples/sec (default 4) with ffmpeg's `fps` filter.
2. **Detect the old handle.** Tesseract runs with `--psm 6` and returns word boxes. Each OCR line is scanned in windows of up to four tokens; tokens are compared after normalising to lowercase alphanumerics, using `SequenceMatcher` fuzzy scoring plus exact split-token joins. This handles OCR typos, handles split across tokens (`@old` + `handle`), underscores read as spaces, and stray punctuation. Every sampled frame records whether the handle was found, its box, score, OCR text, and edge density.
3. **Presence gate.** For every actual video frame, the nearest sampled detection supplies a candidate box (with a one-sample neighbour fallback so caption boundaries are covered). Canny edge density is measured inside that box. If it is below `edge_density_threshold` (default `0.035`), the frame is copied through untouched. In the synthetic fixtures, caption frames score about `0.15–0.21` and empty frames score `0.00`, so the gate sits cleanly between them.
4. **Build the mask.** For each gated frame, a padded ROI around the box is cropped. A local median-blur background estimate is subtracted from the ROI; the difference is thresholded using `max(mask_min_diff, 0.55 × Otsu)`. External contours are filled, which fills glyph holes (counters in `@`, `o`, `a`, `e`, and similar) so outlines and anti-aliased edges are covered. The mask is dilated and feathered.
5. **Remove the old text.** `cv2.inpaint` runs on the ROI only, with radius **6** by default (`telea` or `ns`). The `median` method uses the local median background patch instead. The inpainted ROI is blended back through the feathered alpha, leaving pixels outside the ROI bit-identical.
6. **Render the new handle.** From a representative detected frame, ReelForge measures the tight glyph height of the mask, estimates fill colour by brightness (median luminance of the eroded glyph core: bright → white fill/black outline, dark → black fill/white outline), and sets the outline width to `stroke_ratio` × glyph height (default 8%). A bold font is fitted so the rendered glyph height matches the measured height, and the new handle is centred on the old box.
7. **Encode and validate.** Frames stream through ffmpeg to libx264 (CRF 18, medium preset, `yuv420p`). Audio is mapped from the original file with `-c:a copy`; the output keeps the source resolution and frame rate. ReelForge then validates output width, height, fps, audio codec, and frame count.
8. **Verify and retry once.** The output is OCR-scanned again at the chosen samples/sec for both the old and new handles. If the old handle is still found, the search region, ROI, and mask dilation are widened and the video is re-rendered once (configurable with `max_widen_attempts`). The final report records both attempts and the verification result.

### Colour, size, and position

- **Size**: the new font size is fitted to the measured tight glyph height of the original mask, including its outline.
- **Colour**: fill is white for bright original text and black for dark original text; the outline is the opposite high-contrast colour.
- **Outline**: drawn with PIL's `stroke_width` and `stroke_fill` using a width proportional to glyph height.
- **Position**: the new handle is centred on the detected box's centre. Handles of different lengths therefore grow or shrink around the same centre.

## Configuration

`config.example.json` documents every setting. Load it with `--config config.example.json` or `REELFORGE_CONFIG=/path/config.json`. Precedence is:

**CLI overrides → JSON config → `REELFORGE_*` environment variables → defaults**

The web form's samples/sec and removal method override the loaded settings for that job only.

| Setting | Default | Description |
| --- | --- | --- |
| `sample_fps` | `4.0` | OCR samples per second; also used for verification |
| `ocr_psm` | `6` | Tesseract page segmentation mode |
| `ocr_min_conf` | `15.0` | Minimum mean OCR confidence for fuzzy matches |
| `ocr_upscale` | `1.0` | Optional OCR upscale factor |
| `fuzzy_threshold` | `0.72` | Minimum fuzzy score for a handle match |
| `edge_density_threshold` | `0.035` | Canny edge-density gate for caption presence |
| `inpaint_radius` | `6.0` | Radius passed to `cv2.inpaint` |
| `removal_method` | `telea` | `telea`, `ns`, or `median` |
| `mask_dilate_radius` | `4` | Dilation around filled glyph contours |
| `mask_feather_sigma` | `2.0` | Gaussian feather sigma for alpha compositing |
| `mask_min_diff` | `18` | Minimum background-difference threshold |
| `mask_background_kernel` | `31` | Median blur kernel used to estimate local background |
| `roi_padding_ratio` | `0.35` | ROI padding as a fraction of glyph height |
| `roi_padding_min` | `16` | Minimum ROI padding in pixels |
| `stroke_ratio` | `0.08` | Outline width as a fraction of glyph height |
| `font_path` | auto | Explicit TTF/OTF font path |
| `verify` | `true` | Run the output OCR verification pass |
| `max_widen_attempts` | `1` | Number of widened re-renders after a failed verify |
| `widen_x_ratio` / `widen_y_ratio` | `0.12` / `0.18` | Extra search/ROI expansion per widen level |
| `widen_dilation` | `3` | Extra mask dilation per widen level |
| `output_crf` | `18` | libx264 CRF |
| `output_preset` | `medium` | libx264 preset |
| `host` / `port` | `127.0.0.1` / `8000` | Web server bind address |
| `data_dir` | `~/.cache/reelforge/jobs` | Job uploads, outputs, previews, reports |
| `max_upload_mb` | `300` | Upload size cap |
| `max_parallel_jobs` | `2` | Server queue concurrency, `1`–`4`; shared by single jobs and batch rows |
| `max_batch_files` | `100` | Maximum videos accepted in one batch, `1`–`500` |
| `ffmpeg_bin` / `ffprobe_bin` | `ffmpeg` / `ffprobe` | Executable names or paths |
| `tesseract_cmd` | `tesseract` | Tesseract executable path |

Environment variables use the `REELFORGE_` prefix, for example `REELFORGE_SAMPLE_FPS=6`, `REELFORGE_REMOVAL_METHOD=ns`, `REELFORGE_PORT=8000`.

## HTTP API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Single-page ReelForge editor |
| `GET` | `/api/health` | Product name, local ffmpeg/Tesseract availability, and queue limits (`max_parallel_jobs`, `max_batch_files`) |
| `POST` | `/api/jobs` | Multipart upload: `file`, `old_handle`, `new_handle`, optional `sample_fps`, `removal_method`; returns `202` with a job |
| `GET` | `/api/jobs/{id}` | Job state, progress, stage, message, result summary, preview/stream/download URLs |
| `GET` | `/api/jobs/{id}/preview/before` | Server-selected before JPEG |
| `GET` | `/api/jobs/{id}/preview/after` | Server-selected after JPEG |
| `GET` | `/api/jobs/{id}/stream` | Inline processed MP4 for the browser preview player |
| `GET` | `/api/jobs/{id}/download` | Processed MP4 as an attachment (`reelforge-<name>.mp4`) |
| `POST` | `/api/batches` | Multipart batch upload: repeated `files`, `old_handle`, `new_handle`, optional `sample_fps`, `removal_method`; returns `202` with a batch and per-video rows. Unreadable, unsupported, or empty files become failed rows while valid videos queue. |
| `GET` | `/api/batches/{id}` | Batch state (`queued`, `running`, `done`, `partial`, `failed`), overall progress, counts, message, ZIP URL, and per-item state/error/download URL |
| `GET` | `/api/batches/{id}/download` | ZIP of every successful MP4 (plus `failed.txt` when any row failed) |
| `GET` | `/api/batches/{id}/items/{item_id}/download` | One successful batch video as `reelforge-<name>.mp4` |

Example:

```bash
curl -sS -X POST http://127.0.0.1:8000/api/jobs \
  -F file=@examples/demo.mp4 \
  -F old_handle=@oldhandle \
  -F new_handle=@reelforge \
  -F sample_fps=4 \
  -F removal_method=telea
```

Batch example:

```bash
curl -sS -X POST http://127.0.0.1:8000/api/batches \
  -F files=@examples/batch/morning-reel.mp4 \
  -F files=@examples/batch/sunset-cut.mp4 \
  -F files=@examples/batch/forest-walk.mp4 \
  -F old_handle=@oldhandle \
  -F new_handle=@reelforge \
  -F sample_fps=4 \
  -F removal_method=telea
```

Poll `GET /api/batches/{id}` until the state is `done`, `partial`, or `failed`; `zip_url` is present once at least one row succeeded.

## Project layout

```text
reelforge/
├── app.py                    FastAPI app, shared job/batch executor, upload/download/stream/ZIP routes
├── ui/index.html             Single-page ReelForge editor with preview player and batch queue (vanilla HTML/CSS/JS, no build step)
├── src/reelforge/
│   ├── config.py             Pydantic Settings, JSON loader, handle validation
│   ├── ffmpeg_io.py          Probing, 4 fps sampling, raw-frame streaming, encode + audio copy, validation
│   ├── detect.py             Tesseract OCR, fuzzy handle matching, per-sample boxes, edge-density gate, verification
│   ├── mask.py               Background difference, glyph-hole filling, dilation, feathering, ROI helpers
│   ├── inpaint.py            Telea / Navier–Stokes / median removal and feathered composite
│   ├── render.py             Glyph measurement, brightness-based colour, font fitting, outline, PIL redraw
│   ├── pipeline.py           Shared orchestration: detect → preview → render → verify → retry once → report
│   └── cli.py                `reelforge` command-line interface
├── tests/                    pytest unit, pipeline, batch, and web tests
├── assets/                   README before/after image and single/batch UI screenshots
├── examples/                 Synthetic demo clip, its forged output, and batch variants
├── config.example.json       Full JSON settings example
├── requirements.txt          Python dependencies + editable package install
├── pyproject.toml            Package metadata and `reelforge` entry point
└── LICENSE                   MIT
```

## Tests

```bash
pytest -q
```

The suite covers:

- `tests/test_config.py` — defaults, handle normalisation/validation, JSON config merging, env precedence, invalid config, and `max_parallel_jobs` / `max_batch_files` limits.
- `tests/test_detect.py` — fuzzy handle matching, split-token boxes, line isolation, confidence filtering, frame clipping, edge-density gating, frame-to-sample mapping.
- `tests/test_mask.py` — background-difference coverage, glyph-hole filling, dilation/feather alpha, all three removal methods, ROI-only modification, widen expansion.
- `tests/test_render.py` — font-size fitting against measured height, bright/dark fill selection, outline drawing, centring, edge gate leaving empty frames untouched.
- `tests/test_pipeline_e2e.py` — synthetic 540×960/30 fps video with AAC audio: same resolution/fps/frame count, identical copied-audio MD5, 4 fps detection, 60 rendered caption frames, zero old-handle verification hits, new-handle reads, widened retry path, and a no-caption clip.
- `tests/test_app.py` — UI branding/batch controls, health queue fields, job validation errors, and a full single-video web flow: upload → poll → previews → stream → download.
- `tests/test_batch.py` — batch validation/limits, all-failed batches, per-row failure isolation with ZIP + `failed.txt` + item downloads, queue concurrency capped at `max_parallel_jobs` (2 and 4 workers), and a real six-video + corrupt-file batch e2e with OCR verification.

Pipeline, batch e2e, and web-flow tests require ffmpeg and Tesseract and skip cleanly when either is unavailable. Unit tests need no system OCR.

## Demo files

- `examples/demo.mp4` — synthetic 1080×1920, 30 fps, 4 s clip with AAC audio and `@oldhandle` burned into the caption.
- `examples/demo-output.mp4` — the same clip after ReelForge replaced it with `@reelforge` (Telea inpaint, radius 6, 4 samples/sec, audio copied).
- `examples/batch/` — six 540×960, 30 fps, 2.2 s synthetic variants with AAC audio and `@oldhandle` captions: `morning-reel.mp4`, `sunset-cut.mp4`, `forest-walk.mp4`, `rose-edit.mp4`, `golden-hour.mp4`, and `cyan-clip.mp4`. They power the batch tests and UI demo.

## Notes and limits

- ReelForge works best on high-contrast, fixed-position caption handles. Heavy background motion or texture behind the text can leave inpainting artifacts.
- OCR sampling can miss captions shorter than roughly `1 / sample_fps`; raise samples/sec for very fast cuts.
- The new handle uses an available bold sans-serif font. Set `font_path` if you need an exact brand typeface.
- A different-length handle keeps the same glyph height and box centre, so it can extend wider than the original. The rendered text is shifted back inside the frame if its box would cross an edge; extremely long handles may still be clipped.
- Old and new handles must be different (case-insensitive).
- The output video is re-encoded H.264 for compatibility; the audio stream is copied without re-encoding (`-c:a copy`). Inputs with MP4-incompatible audio codecs cannot be copied into an MP4.
- Browser preview requires the browser to decode the source video and H.264/AAC output. The download always contains the validated MP4.
- Batch jobs share the same in-memory registry and local thread pool as single jobs; restarting the server clears job/batch status, while files and ZIPs already written remain on disk. A batch ZIP is built lazily on first download and contains only successful MP4s, plus `failed.txt` when any row failed.
- The job and batch registries are in-memory and local; there is no authentication because the server binds to localhost by default. Do not expose it to an untrusted network without adding auth and upload controls.

## License

[MIT](LICENSE)
