"""T5: how well do the lines sit on the paper?
python -m experiments.projection_error
Writes results/projection.csv
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import CELL
from ar_wordsearch.overlay import Overlay, PoseSmoother
from ar_wordsearch.pipeline import TRACK, Pipeline
from ar_wordsearch.search import load_words
from experiments.synthetic import (base_frame, draw_hand, hand_mask, homography,
                                   render, true_corners)

FRAMES, HAND_FROM = 150, 60


def true_centers(true_frame_corners, tracked_corners, rows, cols):
    ref = np.float32([[0, 0], [cols * CELL, 0], [cols * CELL, rows * CELL], [0, rows * CELL]])
    errors = [np.linalg.norm(np.roll(true_frame_corners, -s, axis=0) - tracked_corners,
                             axis=1).mean() for s in range(4)]
    rolled = np.roll(true_frame_corners, -int(np.argmin(errors)), axis=0)
    to_frame = cv2.getPerspectiveTransform(ref, np.float32(rolled))
    return lambda r, c: cv2.perspectiveTransform(
        np.float32([[[(c + 0.5) * CELL, (r + 0.5) * CELL]]]), to_frame)[0, 0]


def run(name, kind, fraction=0.0, smooth=True):
    base, corners = base_frame("data/example_2.jpg")
    rng = np.random.default_rng(0)
    pipeline = Pipeline(load_words("words.txt"))
    overlay, smoother = Overlay(), None
    corner_err, end_err, over_hand, lines = [], [], 0, 0
    for t in range(FRAMES):
        H = homography(kind, t, FRAMES)
        frame = render(base, H, rng)
        if fraction and t >= HAND_FROM:
            frame = draw_hand(frame, corners, fraction, rng)
        out = pipeline.process(frame)
        if out.state != TRACK or out.reading is None:
            continue
        smoother = smoother or PoseSmoother(pipeline.tracker.ref_corners)
        pose = smoother.homography(out.corners) if smooth else out.H_ref_to_frame
        shown = cv2.perspectiveTransform(pipeline.tracker.ref_corners.reshape(-1, 1, 2),
                                         pose).reshape(4, 2)
        truth = true_corners(corners, H)
        center = true_centers(truth, out.corners, pipeline.rows, pipeline.cols)
        if t >= HAND_FROM - 10:
            corner_err.append(float(np.linalg.norm(
                shown - cv2.perspectiveTransform(
                    pipeline.tracker.ref_corners.reshape(-1, 1, 2),
                    cv2.getPerspectiveTransform(pipeline.tracker.ref_corners,
                                                np.float32(np.roll(truth, -int(np.argmin(
                                                    [np.linalg.norm(np.roll(truth, -s, axis=0) - out.corners, axis=1).mean()
                                                     for s in range(4)])), axis=0)))).reshape(4, 2),
                axis=1).mean()))
        for matches in out.reading.matches.values():
            for match in matches:
                for r, c in (match.cells[0], match.cells[-1]):
                    r0, c0 = out.reading.original_cell(r, c, pipeline.cols)
                    mine = cv2.perspectiveTransform(
                        np.float32([[[(c0 + 0.5) * CELL, (r0 + 0.5) * CELL]]]), pose)[0, 0]
                    end_err.append(float(np.linalg.norm(mine - center(r0, c0))))
        if fraction and t >= HAND_FROM:
            overlay.update(out.reading, pipeline.rows, pipeline.cols)
            drawn = overlay.draw(frame, pose, out.occluded)
            tinted = np.abs(drawn.astype(int) - frame.astype(int)).sum(axis=2) > 30
            hand = hand_mask(frame.shape, corners, fraction)
            over_hand += int((tinted & hand).sum())
            lines += int(tinted.sum())
    return [name, "yes" if smooth else "no",
            round(float(np.mean(corner_err)), 2) if corner_err else "",
            round(float(np.mean(end_err)), 2) if end_err else "",
            round(float(np.max(end_err)), 2) if end_err else "",
            f"{100 * over_hand / lines:.1f}%" if lines else ""]


def main():
    rows = [run("static", "static"), run("slide", "slide"), run("rotate +-35 deg", "rotate"),
            run("zoom out 30%", "zoom"), run("tilt", "tilt"),
            run("static + hand 25%", "static", 0.25),
            run("slide, no smoothing", "slide", smooth=False)]
    header = ["scenario", "smoothed", "corner_error_px", "word_end_error_mean_px",
              "word_end_error_max_px", "line_pixels_over_the_hand"]
    Path("results").mkdir(exist_ok=True)
    with open("results/projection.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(*header, sep=" | ")
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
