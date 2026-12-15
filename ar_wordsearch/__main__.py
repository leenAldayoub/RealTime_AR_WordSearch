"""Entry point: python -m ar_wordsearch --source 0"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import preprocess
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
        t1 = time.perf_counter()

        # detection works on the small copy, letter reading on the full frame
        small, _ = preprocess.downscale(preprocess.to_gray(frame))
        binary = preprocess.binarize(preprocess.denoise(small))
        t2 = time.perf_counter()

        view = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR) if debug else frame.copy()
        if history:
            draw_stats(view, history)
        cv2.imshow(WINDOW, view)
        t3 = time.perf_counter()
        history.append({"read": t1 - t0, "preprocess": t2 - t1, "display": t3 - t2})

        key = cv2.waitKey(500 if source.is_images else 1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            debug = not debug
        elif key == ord("s"):
            SNAPSHOTS.mkdir(parents=True, exist_ok=True)
            path = SNAPSHOTS / f"snap_{time.time_ns()}.png"
            cv2.imwrite(str(path), frame)
            print("saved", path)

    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()