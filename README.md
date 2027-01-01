# ascii-cinema

Convert videos into ASCII, dot, or heart-glyph MP4s with optional particle reveal intros and original audio.

## Two Versions

This repo has two separate implementations:

1. `ascii_video.py` (main version)
   Renders frames using a density-sorted glyph atlas (`ascii`, `dots`, or `hearts`), adaptive temporal smoothing, edge detail enhancement, bloom glow, corner vignette, and color palettes (`ivory`, `rose`, `white`, `green`, or `original`). Includes an optional drifting particle reveal intro that settles into the opening frame and shifts the audio track to stay in sync. Outputs `<name>_cinema.mp4` (auto-incrementing if the file exists) and opens a file picker if no input path is passed.

2. `ascii_video_2.py` (simple / fast version)
   A shorter (~110-line) alternative for quick conversions. Uses OpenCV CLAHE contrast enhancement instead of temporal smoothing, glow, or an intro animation. Supports `white`, `green`, and `original` colors and outputs `ascii_output.mp4` by default.

## Setup

```bash
pip install -r requirements.txt
```

`imageio-ffmpeg` is optional but recommended so outputs encode as H.264 with audio instead of falling back to silent MPEG-4. (`ascii_video_2.py` checks for `ffmpeg` on `PATH`.)

## Usage

### `ascii_video.py`

```bash
python ascii_video.py
python ascii_video.py input.mp4 --crop
python ascii_video.py input.mp4 --crop --style dots --color ivory
python ascii_video.py input.mp4 --crop --style hearts --color rose
python ascii_video.py input.mp4 --color original --intro 0 -o portrait.mp4
python ascii_video.py input.mp4 --roi 320 180 640 360 --cols 160
```

Options:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | file picker | Input video path |
| `-o`, `--output` | `<input>_cinema.mp4` | Output `.mp4` path |
| `--cols` | `192` (scaled for portrait) | Character columns (`8` to `480`) |
| `--style` | `ascii` | `ascii`, `dots`, or `hearts` |
| `--color` | `ivory` | `ivory`, `rose`, `white`, `green`, or `original` |
| `--crop` | off | Interactive crop box (`ENTER` confirms, `C` cancels) |
| `--roi X Y W H` | none | Fixed pixel crop (cannot be combined with `--crop`) |
| `--intro` | `4.0` | Particle reveal length in seconds (`0` to `60`, `0` skips) |
| `--brightness` | `1.0` | Exposure multiplier (`0` to `4`) |
| `--detail` | `1.0` | Edge enhancement (`0` to `2`) |
| `--glow` | `0.26` | Glow intensity (`0` to `1`) |
| `--vignette` | `0.62` | Corner darkening (`0` to `1`) |
| `--seed` | `17` | Seed for the particle reveal |
| `--no-audio` | off | Skip copying the audio track |
| `--invert` | off | Invert brightness |

### `ascii_video_2.py`

```bash
python ascii_video_2.py input.mp4 --crop
python ascii_video_2.py input.mp4 --color green --cols 140 -o output.mp4
```

Options:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | required | Input video path |
| `-o`, `--output` | `ascii_output.mp4` | Output `.mp4` path |
| `--cols` | `140` | Characters per row |
| `--color` | `white` | `white`, `green`, or `original` |
| `--crop` | off | Interactive crop box |
| `--invert` | off | Invert brightness |
