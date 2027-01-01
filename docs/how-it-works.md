# How handle-swap works

Five stages, each in its own module so they can be tested and swapped separately.

## 1. Probe

`ffmpeg_io.probe()` reads the container with ffprobe, then decodes a single frame to get the
*displayed* size. Phone footage often carries a rotation flag, so the coded width and height are not
the size you see; decoding one frame settles it.

## 2. Detect (`detect.py`)

Frames are sampled at `detect.fps` (default 2 per second) through one ffmpeg pipe, so the video is
read once no matter how long it is. Each sample is upscaled 2x and handed to Tesseract in sparse-text
mode (`--psm 11`) with TSV output, which gives a box and a confidence per word.

Matching is deliberately fuzzy. Both sides are normalised to lowercase alphanumerics, so `@Film_Yard`,
`film yard` and `@filmyard` compare equal. A match needs a similarity of `threshold` (0.72) or the
target appearing inside a longer OCR token, which is what happens when Tesseract glues
`@handle` to the next word.

Hits are then grouped into regions: consecutive samples whose boxes overlap (IoU > 0.15) and sit
within `max_gap_seconds` of each other belong to the same on-screen appearance. The region box is the
median of the hit boxes, with outliers dropped, so one misread box cannot stretch the region.
Regions are padded by `pad_frames` on both sides to cover the gap between samples.

## 3. Mask (`mask.py`)

`estimate_text_color()` takes the median of the brightest 10% of pixels inside the box, then checks
it against the ring of pixels just outside. If they are too close (a uniform patch), it falls back to
white or black depending on the local luminance.

`build_mask()` keeps pixels that are close to that colour *and* stand out from a local median
background. The median kernel is scaled to the box height and must be wider than the glyph stroke,
otherwise the inside of a thick letter looks like background and never gets masked.

Captions are usually drawn with a dark outline or a drop shadow. The mask finds the outline colour in
a thin band around the glyphs and adds it, but only inside that band: a dark background shares the
outline colour, and letting it in turns the mask into a blob. Masking the outline matters because
inpainting pulls colour from the hole's border, so a leftover black ring fills the hole with black.

If the mask covers more than `fallback_fill_ratio` (55%) of the box, the whole box is filled instead.

## 4. Remove (`inpaint.py`)

Two strategies:

- **plate** - the frame from just before the caption appeared is copied into the hole. This is exact,
  but only valid while the background has not moved. `_plate_is_usable()` compares frame and plate on
  the pixels *around* the text and requires a mean difference below `plate_max_diff`.
- **inpaint** - `cv2.inpaint` with the Telea algorithm fills the hole from its border.

`auto` uses the plate when it passes the check and inpainting otherwise. Everything happens inside a
region of interest around the box, then the result is feathered back with a blurred alpha so the patch
edge does not show.

## 5. Render (`render.py`)

The font size is fitted so the new name's glyph height matches the old box height. If the name is
longer than the old handle, the size is reduced until it fits `max_width_ratio` (1.1) times the old
box width, and the position is clamped to stay inside the frame.

Text is drawn at 3x on a transparent layer, downsampled with Lanczos, and alpha-composited onto the
repaired frame, which keeps the edges as smooth as the original caption's.

## 6. Encode (`ffmpeg_io.FrameWriter`)

Processed frames are piped back into ffmpeg as raw RGB, with the original file as a second input so
the audio stream is copied (`-c:a copy`) rather than re-encoded. Video is x264 at CRF 18 with
`+faststart`.
