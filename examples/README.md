# Demo material

`sample_in.mp4` is not committed (it is generated). Rebuild it with:

```bash
./scripts/make_demo_sample.sh
```

The script crops the Creative Commons clip "Walk behind street sweeper" from Wikimedia Commons
(https://commons.wikimedia.org/wiki/File:Walk_behind_street_sweeper.webm, CC BY-SA) to 9:16, scales
it to 1080x1920, and burns in two captions with `@filmyard` so the tool has something realistic to
work on. The captions are added by the script; they are not part of the original video.

The frames in `before_after/` were produced from that clip with:

```bash
handleswap run --input examples/sample_in.mp4 \
  --old "@filmyard" --new "@namanarora" --output /tmp/sample_out.mp4
```

| File | Frame |
| --- | --- |
| `side_by_side.jpg` | both captions, before and after |
| `before_2.6s.jpg` / `after_2.6s.jpg` | handle alone, 2.6 s |
| `before_5.5s.jpg` / `after_5.5s.jpg` | handle inside a sentence, 5.5 s |
| `zoom_*.jpg` | caption band crops at full resolution |
