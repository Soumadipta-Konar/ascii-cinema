#!/usr/bin/env python3
"""Turn a video into ASCII art video.

pip install opencv-python numpy pillow
python ascii_video_2.py input.mp4 --crop          # drag a box around the eye(s)
python ascii_video_2.py input.mp4 --color green   # white | green | original
"""
import argparse, os, shutil, subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHARS = " .':-=+*cs#%@"


def load_font(size):
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def glyph_atlas(font):
    """Pre-draw every character once (much faster than drawing per frame)."""
    w = max(1, round(font.getlength("M")))
    h = sum(font.getmetrics()) if hasattr(font, "getmetrics") else w * 2
    tiles = []
    for c in CHARS:
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).text((0, 0), c, fill=255, font=font)
        tiles.append(np.array(img, dtype=np.float32) / 255)
    return np.stack(tiles), w, h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("-o", "--output", default="ascii_output.mp4")
    p.add_argument("--cols", type=int, default=140, help="characters per row")
    p.add_argument("--color", choices=["white", "green", "original"], default="white")
    p.add_argument("--crop", action="store_true", help="select a region with the mouse")
    p.add_argument("--invert", action="store_true", help="swap dark and bright")
    a = p.parse_args()

    cap = cv2.VideoCapture(a.input)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Cannot read {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    x, y, W, H = 0, 0, frame.shape[1], frame.shape[0]
    if a.crop:
        scale = min(1.0, 800 / H, 1200 / W)
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        box = cv2.selectROI("Drag a box, then press ENTER", small)
        cv2.destroyAllWindows()
        if box[2] and box[3]:
            x, y, W, H = (int(v / scale) for v in box)

    atlas, cw, ch = glyph_atlas(load_font(14))
    cols = a.cols
    rows = max(1, round(H / W * cols * cw / ch))
    out_w, out_h = cols * cw // 2 * 2, rows * ch // 2 * 2

    tmp = a.output + ".tmp.mp4"
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    count = 0
    while ok:
        roi = frame[y:y + H, x:x + W]
        small = cv2.resize(roi, (cols, rows), interpolation=cv2.INTER_AREA)
        gray = clahe.apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        if a.invert:
            gray = 255 - gray
        idx = gray.astype(int) * (len(CHARS) - 1) // 255

        mask = atlas[idx].transpose(0, 2, 1, 3).reshape(rows * ch, cols * cw)

        if a.color == "original":
            color = small.repeat(ch, axis=0).repeat(cw, axis=1).astype(np.float32)
        else:
            bgr = (255, 255, 255) if a.color == "white" else (70, 255, 0)
            color = np.array(bgr, dtype=np.float32)
        out = (mask[..., None] * color).astype(np.uint8)

        writer.write(out[:out_h, :out_w])
        count += 1
        ok, frame = cap.read()

    cap.release()
    writer.release()

    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", a.input,
                        "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", a.output],
                       check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, a.output)
    print(f"Done: {count} frames -> {a.output}")


if __name__ == "__main__":
    main()