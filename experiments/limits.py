"""T4 limits: smallest cell, largest tilt, uneven light.
python -m experiments.limits
Writes results/min_cell_size.csv, results/max_tilt.csv, results/lighting.csv
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import load_templates
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import solve
from experiments.synthetic import BACKGROUND, SIZE, base_frame

TRUTH_1 = Path("data/ground_truth.txt").read_text().split()
TRUTH_2 = Path("data/ground_truth_example2.txt").read_text().split()
WORDS = load_words("words.txt")
BANK = load_templates()


def read(frame, truth, threshold="adaptive"):
    """(cell size in px, accuracy %, words found) or None if no grid."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grid = detect_grid(gray)
    if grid is None:
        return None
    reading = solve(grid.warped, grid.rows, grid.cols, WORDS, BANK, "gaussian", threshold)
    c = grid.corners
    edge = lambda a, b: float(np.linalg.norm(c[b] - c[a]))          # noqa: E731
    # the smallest side of a cell: the shortest of the four edges of the frame
    cell = min(min(edge(0, 1), edge(3, 2)) / grid.cols,
               min(edge(0, 3), edge(1, 2)) / grid.rows)
    if reading.rows != len(truth):
        return cell, 0.0, reading.exact_found
    good = sum(a == b for t, r in zip(truth, reading.letters) for a, b in zip(t, r))
    return cell, 100 * good / (len(truth) * len(truth[0])), reading.exact_found


def write(name, header, rows):
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\n{name}")
    print(*header, sep=" | ")
    for row in rows:
        print(*row, sep=" | ")


def min_cell_size():
    """Make the picture smaller (the paper farther away) until reading fails."""
    sources = [("snapshot 01", cv2.imread("data/snapshots/01_clean_front.png"), TRUTH_1),
               ("snapshot 06", cv2.imread("data/snapshots/06_dist_near.png"), TRUTH_1),
               ("example_2", base_frame("data/example_2.jpg")[0], TRUTH_2)]
    rows = []
    for name, frame, truth in sources:
        for factor in (1.0, 0.8, 0.65, 0.5, 0.4, 0.33, 0.28, 0.24, 0.2, 0.16):
            small = cv2.resize(frame, None, fx=factor, fy=factor,
                               interpolation=cv2.INTER_AREA)
            result = read(small, truth)
            rows.append([name, factor, "no grid", "", ""] if result is None else
                        [name, factor, round(result[0], 1), round(result[1], 1), result[2]])
    write("min_cell_size", ["image", "scale", "smallest_cell_px", "accuracy_%", "words"], rows)


def tilt(frame, angle, f=900):
    """Turn the paper around its horizontal middle line by `angle` degrees.

    A point (u, v) of the picture, measured from the grid center, goes to
    (u, v * cos a) / (1 + v * sin a / f): the far side gets smaller.
    """
    grid = detect_grid(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cx, cy = grid.corners.mean(axis=0)
    a = np.radians(angle)
    turn = np.array([[1, 0, 0], [0, np.cos(a), 0], [0, np.sin(a) / f, 1]])
    move = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
    H = move @ turn @ np.linalg.inv(move)
    return cv2.warpPerspective(frame, H, SIZE, borderValue=BACKGROUND)


def max_tilt():
    sources = [("snapshot 01", cv2.imread("data/snapshots/01_clean_front.png"), TRUTH_1),
               ("example_2", base_frame("data/example_2.jpg")[0], TRUTH_2)]
    rows = []
    for name, frame, truth in sources:
        for angle in range(0, 85, 10):
            result = read(tilt(frame, angle), truth)
            rows.append([name, angle, "no grid", "", ""] if result is None else
                        [name, angle, round(result[0], 1), round(result[1], 1), result[2]])
    write("max_tilt", ["image", "tilt_deg", "smallest_cell_px", "accuracy_%", "words"], rows)


def shadow(frame, strength):
    """Left side normal, right side `strength` darker, plus a dark diagonal band."""
    h, w = frame.shape[:2]
    ramp = np.linspace(1.0, 1 - strength, w)[None, :]
    yy, xx = np.mgrid[0:h, 0:w]
    band = 1 - 0.5 * strength * np.exp(-(((xx - yy * 0.6) - w * 0.35) / 90.0) ** 2)
    return np.clip(frame * (ramp * band)[..., None], 0, 255).astype(np.uint8)


def lighting():
    sources = [("snapshot 01", cv2.imread("data/snapshots/01_clean_front.png"), TRUTH_1),
               ("example_2", base_frame("data/example_2.jpg")[0], TRUTH_2)]
    rows = []
    for name, frame, truth in sources:
        for strength in (0.0, 0.3, 0.5, 0.65, 0.8):
            dark = shadow(frame, strength)
            for method in ("otsu", "adaptive", "clahe", "bgnorm"):
                result = read(dark, truth, method)
                rows.append([name, strength, method,
                             "no grid" if result is None else round(result[1], 1)])
    write("lighting", ["image", "shadow", "threshold", "accuracy_%"], rows)


if __name__ == "__main__":
    min_cell_size()
    max_tilt()
    lighting()
