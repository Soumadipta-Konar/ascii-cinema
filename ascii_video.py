#!/usr/bin/env python3
"""Render a video as moving ASCII art with a particle reveal.

Windows quick start
    py -m pip install numpy opencv-python pillow imageio-ffmpeg
    py ascii_cinema.py input.mp4 --crop
    py ascii_cinema.py input.mp4 --crop --style dots --color ivory
    py ascii_cinema.py input.mp4 --crop --style hearts --color rose
    py ascii_cinema.py input.mp4 --color original --intro 0 -o portrait.mp4

Drag a rectangle, then press Enter. With no input argument, a file picker
and the crop window open. The crop stays fixed for the duration of the shot.
For best results use a steady shot with a clear reflection in each eye.
The reveal comes before the entire source clip. Audio starts with that clip.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CW, CH = 10, 12
PALETTES = {
    "ivory": [(5, 6, 10), (90, 66, 51), (206, 168, 125), (255, 230, 195), (255, 252, 240)],
    "rose": [(9, 4, 10), (103, 39, 68), (218, 112, 145), (255, 192, 193), (255, 244, 231)],
    "white": [(3, 4, 6), (61, 64, 68), (148, 151, 154), (222, 224, 225), (255, 255, 255)],
    "green": [(2, 7, 6), (11, 83, 52), (52, 201, 113), (126, 248, 167), (220, 255, 229)],
}


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def palette(name):
    rgb = PALETTES.get(name, PALETTES["white"])
    stops = [0, 48, 126, 201, 255]
    curve = [np.interp(np.arange(256), stops, ch) for ch in zip(*rgb)]
    return np.ascontiguousarray(np.stack(curve[::-1], axis=-1).astype(np.uint8)[:, None, :])


def font_for_atlas():
    for name in (
        "consolab.ttf",
        "DejaVuSansMono-Bold.ttf",
        "Menlo.ttc",
        "courbd.ttf",
        "LiberationMono-Bold.ttf",
        "consola.ttf",
        "/System/Library/Fonts/Monaco.ttf",
    ):
        try:
            return ImageFont.truetype(name, 96)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=96)
    except TypeError:
        return ImageFont.load_default()


def centered_tile(mask, width, height):
    w = int(np.clip(round(width * 6), 1, CW * 6 - 2))
    h = int(np.clip(round(height * 6), 1, CH * 6 - 2))
    tile = np.zeros((CH * 6, CW * 6), np.uint8)
    x, y = (CW * 6 - w) // 2, (CH * 6 - h) // 2
    tile[y : y + h, x : x + w] = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return cv2.resize(tile, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32)


def atlas(style):
    candidates = []
    if style == "ascii":
        font = font_for_atlas()
        for char in ".:;-=+*xavoeX%8MW#@":
            widths = {
                ".": 2.3,
                ":": 2.4,
                ";": 3.0,
                "-": 5.0,
                "=": 6.1,
                "+": 6.3,
                "*": 6.2,
                "x": 6.8,
                "v": 6.7,
            }
            w = widths.get(char, 7.6 if char.islower() else 8.5)
            h = {".": 2.3, ":": 6.4, ";": 7.5, "-": 1.8, "=": 4.7}.get(char, w * 1.13)
            for stroke in (0, 2, 5) if char in "8#@MW" else (0,):
                im = Image.new("L", (180, 200))
                ImageDraw.Draw(im).text((18, 12), char, font=font, fill=255, stroke_width=stroke)
                if im.getbbox():
                    candidates.append(centered_tile(np.asarray(im.crop(im.getbbox())), w, h))
    else:
        mask = np.zeros((200, 200), np.uint8)
        if style == "dots":
            cv2.circle(mask, (100, 100), 98, 255, -1, cv2.LINE_AA)
        else:
            t = np.linspace(0, 2 * np.pi, 360)
            x = 16 * np.sin(t) ** 3
            y = -13 * np.cos(t) + 5 * np.cos(2 * t) + 2 * np.cos(3 * t) + np.cos(4 * t)
            points = np.column_stack((x * 6 + 100, (y - y.min()) * 6.6 + 3))
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255, cv2.LINE_AA)
        for size in np.linspace(1.6, 9.6, 48):
            candidates.append(centered_tile(mask, size, size))

    shapes = np.stack(candidates)
    means = shapes.mean(axis=(1, 2))
    order = np.argsort(means)
    means, shapes = means[order], shapes[order]
    out = np.zeros((256, CH, CW), np.uint8)
    peak = min(147.0, means[-1])
    for level in range(1, 256):
        target = peak * (level / 255) ** 1.18
        j = min(np.searchsorted(means, target * 1.16), len(means) - 1)
        k = min(j + 1, len(means) - 1)
        start = means[j - 1] if j else 0.0
        f = smooth(((target * 1.16 - start) / max(0.03, means[j] - start) - 0.72) / 0.28)
        a = shapes[j] * (target / max(0.01, means[j]))
        b = shapes[k] * (target / max(0.01, means[k]))
        out[level] = np.clip(a * (1 - f) + b * f, 0, 255).round().astype(np.uint8)
    return out


def select_box(first, args):
    h, w = first.shape[:2]
    if args.roi:
        x, y, rw, rh = args.roi
        if min(x, y) < 0 or min(rw, rh) < 2 or x + rw > w or y + rh > h:
            raise SystemExit("The --roi box must fit inside the source video.")
        return x, y, rw, rh
    if not args.crop:
        return 0, 0, w, h
    f = min(1, 1280 / w, 760 / h)
    view = cv2.resize(first, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    title = "Frame the eyes | ENTER confirms | C cancels"
    try:
        x, y, rw, rh = cv2.selectROI(title, view, showCrosshair=False, fromCenter=False)
        cv2.destroyAllWindows()
    except cv2.error as exc:
        raise SystemExit("Crop requires desktop opencv-python. Or pass --roi X Y WIDTH HEIGHT.") from exc
    if not rw or not rh:
        raise SystemExit("Crop cancelled. No file was saved.")
    x0, y0 = round(x * w / view.shape[1]), round(y * h / view.shape[0])
    x1, y1 = round((x + rw) * w / view.shape[1]), round((y + rh) * h / view.shape[0])
    return x0, y0, x1 - x0, y1 - y0


def read_cells(frame, box, cols, rows):
    x, y, w, h = box
    work = cv2.resize(frame[y : y + h, x : x + w], (cols * 2, rows * 2), interpolation=cv2.INTER_AREA)
    small = cv2.resize(work, (cols, rows), interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    light = cv2.resize(lum, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
    peak = lum.reshape(rows, 2, cols, 2).max(axis=(1, 3)).astype(np.float32)
    light += 0.30 * np.maximum(peak - light - 8, 0)
    return light, small


class Exposure:
    """One exposure range, adaptive temporal smoothing and two scales of detail."""

    def __init__(self, samples, args):
        self.args = args
        stack = np.stack([p[0] for p in samples[:: max(1, len(samples) // 18)]])
        lo, hi = np.percentile(stack, [2.3, 98.7])
        if hi - lo < 55:
            mid = (hi + lo) * 0.5
            lo, hi = max(0, mid - 32), min(255, mid + 32)
        self.lo, self.scale = float(lo), 1.0 / float(hi - lo)
        self.last = None
        rows, cols = stack.shape[1:]
        y, x = np.mgrid[-1 : 1 : complex(rows), -1 : 1 : complex(cols)].astype(np.float32)
        self.vignette = 1 - args.vignette * smooth((x * x * 0.85 + y * y * 0.88 - 0.32) / 1.35)

    def apply(self, light):
        n = (light - self.lo) * self.scale
        if self.args.invert:
            n = 1 - n
        if self.last is not None:
            amount = 0.64 * (1 - smooth((np.abs(n - self.last) - 0.012) / 0.074))
            n = n + (self.last - n) * amount
        self.last = n
        fine = n - cv2.GaussianBlur(n, (0, 0), 0.93)
        broad = n - cv2.GaussianBlur(n, (0, 0), 4.0)
        n = np.clip(n + self.args.detail * (0.48 * fine + 0.20 * broad), 0, 1)
        n = (0.60 * n + 0.40 * smooth(n)) ** 0.92
        value = np.clip(n * self.vignette * self.args.brightness * 255, 0, 255)
        return np.rint(value).astype(np.uint8)


def glow_map(image):
    """Low-resolution diffusion keeps the glyphs sharp at their centres."""
    h, w = image.shape
    quarter = cv2.resize(image, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    near = cv2.GaussianBlur(quarter, (0, 0), 1.35)
    tiny = cv2.resize(quarter, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    wide = cv2.resize(cv2.GaussianBlur(tiny, (0, 0), 1.7), (near.shape[1], near.shape[0]))
    soft = cv2.addWeighted(near, 0.69, wide, 0.31, 0)
    return cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)


class Renderer:
    def __init__(self, cols, rows, args):
        self.tiles = atlas(args.style)
        self.lut = palette(args.color)
        self.w, self.h = cols * CW, rows * CH
        self.args = args

    def letters(self, levels):
        return self.tiles[levels].transpose(0, 2, 1, 3).reshape(self.h, self.w)

    def finish(self, ink, colors):
        if self.args.glow > 0:
            ink = cv2.addWeighted(ink, 1.0, glow_map(ink), self.args.glow, 0)
        if self.args.color != "original":
            return cv2.applyColorMap(ink, self.lut)
        m = np.maximum(colors.max(axis=2, keepdims=True), 1)
        normalized = (colors.astype(np.float32) * 255 / m).astype(np.uint8)
        tint = cv2.resize(normalized, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.multiply(tint, cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR), scale=1 / 255.0)


class Reveal:
    """Fine, drifting stars settle into individual glyphs across the frame."""

    def __init__(self, render, levels, colors, args):
        self.r, self.colors = render, colors
        y, x = np.indices(levels.shape, dtype=np.float32)
        self.w, self.h = render.w, render.h
        self.tx, self.ty = (x + 0.5) * CW, (y + 0.5) * CH
        rng = np.random.default_rng(args.seed)
        rand = lambda: rng.random(levels.shape, dtype=np.float32)
        self.phase = rand() * 2 * np.pi
        self.depth = rand()
        self.speed = 0.55 + 1.35 * rand()
        self.u, self.v = (rand() - 0.5) * 1.32, (rand() - 0.5) * 1.42
        radius = np.hypot((self.tx / self.w - 0.5) * 1.55, (self.ty / self.h - 0.5) * 1.05)
        self.delay = 0.035 + radius * 0.16 + rand() * 0.14
        eye_distance = np.hypot(np.abs(self.tx / self.w - 0.5) - 0.24, (self.ty / self.h - 0.50) * 0.72)
        self.arrival = 0.676 + 0.236 * smooth(eye_distance / 0.43) + 0.084 * rand()
        self.light = levels.astype(np.float32) / 255
        self.bright = (0.29 + 0.71 * self.light) * (0.54 + 0.73 * self.depth)
        self.glints = (rand() > 0.994) & (self.depth > 0.43)
        self.previous = None

    def particles(self, t, f):
        travel = 1 - f
        theta = t * 4.1 * self.speed + self.phase
        dx = self.u + 0.044 * np.sin(theta) + 0.052 * t
        dy = self.v + 0.051 * np.cos(theta * 0.83) - 0.074 * t
        curl = 0.12 * np.sin(4.2 * t) + 0.68 * np.sin(np.pi * f)
        x = (dx + 0.5) * self.w * travel + self.tx * f - dy * curl * self.h
        y = (dy + 0.5) * self.h * travel + self.ty * f + dx * curl * self.h
        z = self.bright * (0.82 + 0.18 * np.sin(theta * 2.3))
        z *= (0.28 + 0.72 * smooth(t / 0.13)) * (1 - smooth((f - 0.90) / 0.10))
        valid = (x >= 2) & (x < self.w - 2) & (y >= 2) & (y < self.h - 2) & (z > 0.01)
        xf, yf, lum = x[valid], y[valid], z[valid]
        xi, yi = xf.astype(np.int32), yf.astype(np.int32)
        ax, ay = xf - xi, yf - yi
        field = np.zeros((self.h, self.w), np.float32)
        for xoff, wx in ((0, 1 - ax), (1, ax)):
            for yoff, wy in ((0, 1 - ay), (1, ay)):
                np.add.at(field, (yi + yoff, xi + xoff), lum * wx * wy)
        stars = cv2.GaussianBlur(field, (7, 7), 1.06)
        stars = cv2.convertScaleAbs(stars, alpha=2810.0)
        for a, b, l in zip(x[valid & self.glints], y[valid & self.glints], z[valid & self.glints]):
            if l < 0.40:
                continue
            i, j = int(a), int(b)
            d = round(3 + 7 * l)
            cv2.line(stars, (i - d, j), (i + d, j), int(120 * l), 1, cv2.LINE_AA)
            cv2.line(stars, (i, j - d // 2), (i, j + d // 2), int(105 * l), 1, cv2.LINE_AA)
            cv2.circle(stars, (i, j), 1, 255, -1, cv2.LINE_AA)
        if self.previous is not None:
            stars = cv2.addWeighted(stars, 1, self.previous, 0.21 * (1 - smooth((t - 0.76) / 0.2)), 0)
        self.previous = stars
        return stars

    def frame(self, t):
        progress = smooth((t - self.delay) / (self.arrival - self.delay))
        ink = self.particles(t, progress)
        if t > 0.48:
            alpha = smooth((progress - 0.895) / 0.105)
            settled = (self.light * alpha * 255).round().astype(np.uint8)
            ink = cv2.add(ink, self.r.letters(settled))
        return self.r.finish(ink, self.colors)


def find_encoder():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg")


class Movie:
    """Stream lossless frames to H.264, with a silent OpenCV fallback."""

    def __init__(self, path, fps, render, args, directory):
        self.path, self.fps, self.args = path, fps, args
        self.silent = Path(directory) / "render.mp4"
        self.count = 0
        self.ffmpeg = find_encoder()
        self.proc = self.writer = None
        if self.ffmpeg:
            command = [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{render.w}x{render.h}",
                "-framerate",
                f"{fps:.9f}",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.silent),
            ]
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        else:
            print(
                "FFmpeg unavailable. Output will be silent MPEG-4. Install imageio-ffmpeg for H.264 and sound."
            )
            self.writer = cv2.VideoWriter(
                str(self.silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (render.w, render.h)
            )
            if not self.writer.isOpened():
                raise SystemExit("Could not start the video encoder. Install imageio-ffmpeg.")

    def write(self, frame):
        if self.proc:
            try:
                self.proc.stdin.write(np.ascontiguousarray(frame).data)
            except BrokenPipeError as exc:
                raise SystemExit(
                    "FFmpeg stopped. Check the error above and available disk space."
                ) from exc
        else:
            self.writer.write(frame)
        self.count += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            if self.proc.wait() != 0:
                raise SystemExit("Video encoding did not finish. Check the FFmpeg message above.")

    def publish(self, delay):
        chosen = self.silent
        if self.ffmpeg and not self.args.no_audio:
            audio = chosen.with_name("with-audio.mp4")
            command = [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(self.silent),
                "-itsoffset",
                f"{delay:.9f}",
                "-i",
                str(self.args.input),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-t",
                f"{self.count / self.fps:.9f}",
                str(audio),
            ]
            code = subprocess.run(command, check=False).returncode
            if not code and audio.exists() and audio.stat().st_size:
                chosen = audio
            else:
                print("Audio could not be copied. Keeping the silent video.", file=sys.stderr)
        if not chosen.exists() or not chosen.stat().st_size:
            raise SystemExit("No video was produced.")
        os.replace(chosen, self.path)


def process(cap, first, args):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0 or fps > 480:
        fps = 30.0
    box = select_box(first, args)
    _, _, w, h = box
    cols = args.cols if args.cols else max(8, round(192 * min(1, w / h)))
    rows = max(1, round(h / w * cols * CW / CH))
    if rows * cols * CW * CH > 10_000_000 or rows * CH > 8192 or cols * CW > 8192:
        raise SystemExit("The requested canvas is too large. Reduce --cols or choose a wider crop.")
    render = Renderer(cols, rows, args)
    intro_frames = round(fps * args.intro)
    print(
        f"{render.w} x {render.h} px | {fps:.3f} fps | {cols} x {rows} cells | {args.style} / {args.color}"
    )
    print(f"Crop for reuse: --roi {box[0]} {box[1]} {w} {h}")
    cache = [read_cells(first, box, cols, rows)]
    for _ in range(min(96, round(fps * 2)) - 1):
        ok, frame = cap.read()
        if not ok:
            break
        cache.append(read_cells(frame, box, cols, rows))
    exposure = Exposure(cache, args)
    path = args.output
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="ascii-", dir=path.parent) as temp:
        movie = Movie(path, fps, render, args, temp)
        try:
            if intro_frames:
                print("Animating the reveal...", flush=True)
                opening = exposure.apply(cache[0][0])
                reveal = Reveal(render, opening, cache[0][1], args)
                for i in range(intro_frames):
                    movie.write(reveal.frame(i / intro_frames))
                del reveal
            print("Rendering the source clip...", flush=True)
            n = 0
            while True:
                if n < len(cache):
                    light, colors = cache[n]
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    light, colors = read_cells(frame, box, cols, rows)
                levels = exposure.apply(light)
                movie.write(render.finish(render.letters(levels), colors))
                n += 1
                if n % max(1, round(fps * 5)) == 0:
                    print(f"  {n / fps:.1f} seconds processed", flush=True)
        finally:
            movie.close()
        movie.publish(intro_frames / fps)
        print(f"Saved {movie.count} frames ({movie.count / fps:.2f} seconds) to {path.resolve()}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", type=Path, nargs="?", help="Video path. Omit to use the file picker.")
    p.add_argument(
        "-o", "--output", type=Path, help="Output .mp4 path. The default is INPUT_cinema.mp4."
    )
    p.add_argument(
        "--cols", type=int, help="Character columns. Default 192 for landscape, fewer for portrait."
    )
    p.add_argument("--style", choices=["ascii", "dots", "hearts"], default="ascii")
    p.add_argument("--color", choices=[*PALETTES, "original"], default="ivory")
    framing = p.add_mutually_exclusive_group()
    framing.add_argument("--crop", action="store_true", help="Select the same region for every frame.")
    framing.add_argument(
        "--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="Fixed pixel crop."
    )
    p.add_argument(
        "--intro", type=float, default=4.0, help="Particle reveal duration in seconds. Set 0 to skip."
    )
    p.add_argument(
        "--brightness", type=float, default=1.0, help="Exposure multiplier. Try 1.15 for a dark clip."
    )
    p.add_argument("--detail", type=float, default=1.0, help="Edge enhancement from 0 to 2.")
    p.add_argument("--glow", type=float, default=0.26, help="Light diffusion from 0 to 1.")
    p.add_argument("--vignette", type=float, default=0.62, help="Darkening at the corners, from 0 to 1.")
    p.add_argument("--seed", type=int, default=17, help="Nonnegative particle seed.")
    p.add_argument("--no-audio", action="store_true", help="Produce a silent video.")
    p.add_argument("--invert", action="store_true", help="Reverse the brightness mapping.")
    args = p.parse_args()
    if args.cols is not None and not 8 <= args.cols <= 480:
        p.error("Use 8 to 480 columns.")
    if not (
        0 <= args.intro <= 60
        and 0 < args.brightness <= 4
        and 0 <= args.detail <= 2
        and 0 <= args.glow <= 1
        and 0 <= args.vignette <= 1
        and args.seed >= 0
    ):
        p.error(
            "Check --intro (0 to 60), --brightness (0 to 4), --detail (0 to 2), --glow / --vignette (0 to 1) and --seed (0 or more)."
        )
    if args.input is None:
        try:
            from tkinter import Tk, filedialog

            root = Tk()
            root.withdraw()
            name = filedialog.askopenfilename(title="Choose a steady video of the eyes")
            root.destroy()
        except Exception as exc:
            raise SystemExit(
                "No desktop picker available. Pass the input video path on the command line."
            ) from exc
        if not name:
            return
        args.input = Path(name)
        if args.roi is None:
            args.crop = True
    if not args.input.is_file():
        p.error("Input video not found. Put paths with spaces in double quotes.")
    if not args.output:
        args.output = args.input.with_name(args.input.stem + "_cinema.mp4")
    if args.output.suffix.lower() != ".mp4":
        p.error("Choose a filename ending in .mp4.")
    if args.output.resolve() == args.input.resolve():
        p.error("Use different input and output paths.")
    requested = args.output
    index = 1
    while args.output.exists():
        index += 1
        args.output = requested.with_name(f"{requested.stem}_{index}.mp4")
    cv2.setNumThreads(min(6, os.cpu_count() or 2))
    cap = cv2.VideoCapture(str(args.input))
    try:
        ok, first = cap.read()
        if not ok:
            raise SystemExit("Cannot decode the input. Try an H.264 MP4 file.")
        process(cap, first, args)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
