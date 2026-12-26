"""Test on puzzles the system has never seen: other sizes, fonts and word lists.
python -m experiments.new_puzzles
Writes results/new_puzzles.csv (needs Pillow, like tools/make_templates.py).
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.pipeline import Pipeline

DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
POOL = ("CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT TRACKER OPTICAL "
        "BLUR SHARP LENS IMAGE LIGHT SENSOR CONTOUR GRADIENT WINDOW MOTION SCENE FRAME").split()
FONTS = {   # name: (Windows file, Linux file used when the first one does not exist)
    "Arial Bold": ("C:/Windows/Fonts/arialbd.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    "Arial Regular": ("C:/Windows/Fonts/arial.ttf",
                      "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    "Verdana Bold": ("C:/Windows/Fonts/verdanab.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    "Times Bold": ("C:/Windows/Fonts/timesbd.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
    "Courier Bold": ("C:/Windows/Fonts/courbd.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    "Comic Sans": ("C:/Windows/Fonts/comicbd.ttf", ""),
}


def make_puzzle(size, seed, count):
    rnd = random.Random(seed)
    grid = [[None] * size for _ in range(size)]
    words = []
    for word in rnd.sample(POOL, len(POOL)):
        if len(words) == count or len(word) > size:
            continue
        for _ in range(300):
            dr, dc = rnd.choice(DIRS)
            r, c = rnd.randrange(size), rnd.randrange(size)
            end_r, end_c = r + dr * (len(word) - 1), c + dc * (len(word) - 1)
            if not (0 <= end_r < size and 0 <= end_c < size):
                continue
            cells = [(r + dr * i, c + dc * i) for i in range(len(word))]
            if all(grid[a][b] in (None, ch) for (a, b), ch in zip(cells, word)):
                for (a, b), ch in zip(cells, word):
                    grid[a][b] = ch
                words.append(word)
                break
    for a in range(size):
        for b in range(size):
            if grid[a][b] is None:
                grid[a][b] = rnd.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return ["".join(row) for row in grid], words


def draw_page(letters, font_file, letter_px=48):
    n = len(letters)
    cell, pad = int(letter_px * 1.5), 60
    width = n * cell + 2 * pad
    page = Image.new("L", (width, width + 220), 250)
    draw = ImageDraw.Draw(page)
    draw.text((width // 2 - 110, 10), "WORD SEARCH", fill=10,
              font=ImageFont.truetype(font_file, 40))
    draw.rectangle([pad, 70, pad + n * cell, 70 + n * cell], outline=0, width=7)
    font = ImageFont.truetype(font_file, letter_px)
    for r, row in enumerate(letters):
        for c, ch in enumerate(row):
            draw.text((pad + c * cell + cell / 2, 70 + r * cell + cell / 2), ch,
                      fill=10, font=font, anchor="mm")
    return np.array(page)


def camera_view(page, seed):
    """The page seen by a tilted camera on a table, with noise."""
    rng = np.random.default_rng(seed)
    h, w = page.shape
    scale = min(560 / h, 440 / w)
    page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ph, pw = page.shape
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = np.float32([[420, 70], [420 + pw * 0.95, 110], [420 + pw, 110 + ph * 0.93],
                      [430, 90 + ph * 0.97]])
    M = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.warpPerspective(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), M, (1280, 720))
    inside = cv2.warpPerspective(np.full(page.shape, 255, np.uint8), M, (1280, 720)) > 0
    frame = np.where(inside[..., None], paper, np.uint8((110, 140, 175)))
    return np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)


def pick(files):
    return next((f for f in files if f and Path(f).exists()), None)


def main():
    rows = []
    for name, files in FONTS.items():
        font_file = pick(files)
        if font_file is None:
            print("font not found, skipped:", name)
            continue
        for size in (8, 10, 12, 14, 16):
            letters, words = make_puzzle(size, seed=size, count=7)
            pipeline = Pipeline(words)
            frame = camera_view(draw_page(letters, font_file), seed=size)
            for _ in range(40):
                out = pipeline.process(frame)
            reading = out.reading
            if reading is None or reading.rows != size:
                rows.append([name, f"{size}x{size}", "no reading", "", len(words), out.state])
                continue
            good = sum(a == b for x, y in zip(letters, reading.letters) for a, b in zip(x, y))
            found = sum(bool(m) for m in reading.matches.values())
            rows.append([name, f"{size}x{size}", round(100 * good / size ** 2, 1),
                         found, len(words), out.state])
    Path("results").mkdir(exist_ok=True)
    with open("results/new_puzzles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["font", "grid", "letters_%", "words_found", "words_planted", "state"])
        writer.writerows(rows)
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
