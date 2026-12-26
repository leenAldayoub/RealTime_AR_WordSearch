"""T4 measurements on synthetic videos with a known motion.
python -m experiments.tracking_eval
Writes results/tracking.csv
"""
import csv
from pathlib import Path

import numpy as np

from ar_wordsearch.pipeline import  TRACK, Pipeline
from ar_wordsearch.search import load_words
from experiments.synthetic import (base_frame, bend, draw_hand, homography, render,
                                   true_corners)

FRAMES = 150
HAND_FROM = 60          # the hand comes after the grid is locked and read


def run(name, kind, fraction=0.0, curl=0.0, picture="data/example_2.jpg"):
    base, corners = base_frame(picture)
    rng = np.random.default_rng(0)
    pipeline = Pipeline(load_words("words.txt"))
    errors, track_times, states = [], [], []
    first_track = None
    for t in range(FRAMES):
        H = homography(kind, t, FRAMES)
        frame = render(base, H, rng)
        if curl:                       # the paper bends like in a hand
            frame = bend(frame, curl * np.sin(2 * np.pi * t / 90), true_corners(corners, H))
        if t >= HAND_FROM:
            frame = draw_hand(frame, corners, fraction, rng)
        out = pipeline.process(frame)
        states.append(out.state)
        if out.state == TRACK:
            first_track = t if first_track is None else first_track
            track_times.append(out.times["total"])
        if out.corners is not None and t >= HAND_FROM:
            errors.append(np.linalg.norm(out.corners - true_corners(corners, H),
                                         axis=1).mean())
    
    after = states[HAND_FROM:]
    reading = out.reading
    words = sum(bool(m) for m in reading.matches.values()) if reading else 0

    # Measure actual TRACK frames after the hand appears.
    # Do not report a hand-tracking score in scenarios without a hand.
    if fraction > 0 and after:
        track_after_hand = (
        f"{sum(s == TRACK for s in after) / len(after):.0%}"
     )
    else:
      track_after_hand = "N/A"

    return [
    name,
    first_track,
    f"{pipeline.detection_ratio:.1%}",
    pipeline.searches,
    round(float(np.mean(errors)), 2) if errors else "",
    round(float(np.max(errors)), 2) if errors else "",
    track_after_hand,
    words,
    round(float(np.mean(track_times)), 1) if track_times else ""
]


def main():
    scenarios = [("static", "static"), ("slide", "slide"), ("rotate +-35 deg", "rotate"),
                 ("zoom out 30%", "zoom"), ("tilt", "tilt"),
                 ("fast full turn", "turn")]
    scenarios += [(f"static + hand {int(f * 100)}%", "static", f) for f in (0.1, 0.25, 0.4)]
    scenarios += [("slide + hand 25%", "slide", 0.25),
                  ("jerky moves", "jerk"),
                  ("slide + paper bending 1%", "slide", 0.0, 1.0),
                  ("slide + paper bending 2%", "slide", 0.0, 2.0)]
    rows = [run(*s) for s in scenarios]
    header = ["scenario", "first_TRACK_frame", "full_detections", "searches",
          "corner_err_mean_px", "corner_err_max_px", "track_after_hand",
          "words_found", "ms_per_frame_in_TRACK"]
    Path("results").mkdir(exist_ok=True)
    with open("results/tracking.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(*header, sep=" | ")
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
