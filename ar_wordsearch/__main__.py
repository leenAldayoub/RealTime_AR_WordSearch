"""Entry point: python -m ar_wordsearch --source 0"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import preprocess
from .grid import detect_grid, draw_grid
from .reader import load_templates
from .search import load_words
from .solver import draw_words, solve
from .video import VideoSource

WINDOW = "AR Word Search"
SNAPSHOTS = Path("data/snapshots")


def draw_stats(view, history):
    """Show median FPS and median time of each stage."""
    medians = {name: np.median([t[name] for t in history]) for name in history[0]}
    total = sum(medians.values())
    lines = [f"FPS {1 / total:.1f}"]
    lines += [f"{name}: {sec * 1000:.1f} ms" for name, sec in medians.items()]
    size = max(view.shape[1] / 1280, 0.6)
    for i, text in enumerate(lines):
        cv2.putText(view, text, (10, int((i + 1) * 35 * size)),
                    cv2.FONT_HERSHEY_SIMPLEX, size, (0, 160, 0), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera, video, image or folder")
    parser.add_argument("--words", default="words.txt")  # used from T3
    args = parser.parse_args()

    words = load_words(args.words)
    bank = load_templates()
    source = VideoSource(args.source)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    history = deque(maxlen=30)
    frame, paused, debug = None, False, False

    while True:
        t0 = time.perf_counter()
        if not paused or frame is None:
            frame = source.read()
        if frame is None:
            break
        if not history:   # first frame: keep the window's aspect ratio
            h, w = frame.shape[:2]
            s = min(1280 / w, 720 / h, 1)
            cv2.resizeWindow(WINDOW, int(w * s), int(h * s))
        t1 = time.perf_counter()

        gray = preprocess.to_gray(frame)
        if debug:
            small, _ = preprocess.downscale(gray)
            binary = preprocess.binarize(preprocess.denoise(small))
        t2 = time.perf_counter()

        # detection uses a small copy, the warp uses the full frame
        grid = detect_grid(gray)
        t_grid = time.perf_counter()

        if debug:
            view = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        else:
            view = frame.copy()
            if grid:
                draw_grid(view, grid)
                text = f"grid {grid.rows}x{grid.cols}"
            else:
                text = "no grid"
            cv2.putText(view, text, (10, view.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if grid:
            cv2.imshow("Warped grid", grid.warped)
        if history:
            draw_stats(view, history)
        cv2.imshow(WINDOW, view)
        t3 = time.perf_counter()
        history.append({"read": t1 - t0, "preprocess": t2 - t1,
                        "grid": t_grid - t2, "display": t3 - t_grid})

        key = cv2.waitKey(500 if source.is_images else 1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            debug = not debug
        elif key == ord("r"):      # read the letters of this frame (T3)
            if grid is None:
                print("no grid in this frame")
            else:
                reading = solve(grid.warped, grid.rows, grid.cols, words, bank)
                print("\n".join(reading.letters))
                for word, found in reading.matches.items():
                    note = "found" if found else "NOT found"
                    if found and found[0].doubtful:
                        note = "found with doubt"
                    print(f"{word}: {note}")
                cv2.imshow("Reading", draw_words(grid.warped, reading))
        elif key == ord("s"):
            SNAPSHOTS.mkdir(parents=True, exist_ok=True)
            path = SNAPSHOTS / f"snap_{time.time_ns()}.png"
            cv2.imwrite(str(path), frame)
            print("saved", path)

    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
