"""Entry point: python -m ar_wordsearch --source 0 --words words.txt"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import preprocess
from .overlay import ARView, status_bar
from .pipeline import LOCK, LOST, READ, SEARCH, TRACK, Pipeline
from .reader import load_templates
from .search import load_words
from .video import VideoSource

WINDOW = "AR Word Search"
SNAPSHOTS = Path("data/snapshots")
STATE_COLORS = {SEARCH: (200, 200, 200), LOCK: (0, 200, 255), READ: (255, 160, 0),
                TRACK: (0, 200, 0), LOST: (0, 0, 255)}


def put(view, text, y, color=(0, 160, 0), scale=0.8):
    cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2,
                cv2.LINE_AA)


def draw_debug(view, out, pipeline, fps, times):
    """Debug mode: state, tracked quad, numbers and the reading."""
    color = STATE_COLORS[out.state]
    if out.corners is not None:
        cv2.polylines(view, [np.int32(out.corners)], True, color, 3, cv2.LINE_AA)
        for i, (x, y) in enumerate(np.int32(out.corners)):
            cv2.circle(view, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(view, str(i + 1), (int(x) + 8, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    put(view, f"STATE: {out.state}", 35, color, 1.1)
    put(view, f"FPS {fps:.1f}", 70)
    put(view, "  ".join(f"{k} {v:.1f}ms" for k, v in times.items()), 100, scale=0.6)
    put(view, f"full detections (last 200 frames) {pipeline.recent_detection_ratio:.1%}"
        f"   searches {pipeline.searches}   re-anchors {pipeline.reanchors}", 125, scale=0.6)
    rows = getattr(pipeline, "rows", None)

    cols = getattr(pipeline, "cols", None)

    if rows and cols:
       put(view, f"grid {rows}x{cols}", 650, (220, 220, 220), 0.65)
    put(view, out.info, 150, (80, 80, 80), 0.55)
    if out.reading is not None:
        found = [w for w, m in out.reading.matches.items() if m]
        put(view, f"words {len(found)}/{len(out.reading.matches)}", 185, color, 0.9)
        y = 215
        for word, matches in out.reading.matches.items():
            mark = "?" if matches and matches[0].doubtful else ""
            put(view, f"{word}{mark}" if matches else f"{word} (not found)", y,
                (0, 150, 0) if matches else (0, 0, 200), 0.6)
            y += 24
    if out.occluded is not None and out.occluded.any():
        put(view, f"covered cells: {out.occluded.mean():.0%}", view.shape[0] - 20,
            (0, 0, 255), 0.8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera, video, image or folder")
    parser.add_argument("--words", default="words.txt")
    parser.add_argument("--mirror", action="store_true",
                        help="flip the image (for webcams that mirror it)")
    args = parser.parse_args()

    words = load_words(args.words)
    pipeline = Pipeline(words, load_templates())
    view_ar = ARView()
    source = VideoSource(args.source)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    history = deque(maxlen=30)
    frame, paused, debug, shown = None, False, False, None

    while True:
        t0 = time.perf_counter()
        if not paused or frame is None:
            frame = source.read()
        if frame is None:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)
        if not history:                # first frame: keep the window's proportions
            h, w = frame.shape[:2]
            s = min(1280 / w, 720 / h, 1)
            cv2.resizeWindow(WINDOW, int(w * s), int(h * s))
        t1 = time.perf_counter()

        out = pipeline.process(frame)
        t2 = time.perf_counter()
        if out.reading is not None and out.reading is not shown:
            shown = out.reading          # print the reading once, when it appears
            print("\n".join(out.reading.letters))
            for word, matches in out.reading.matches.items():
                print(word, "found" if matches else "NOT found")

        # the lines are drawn on the live frame with the (smoothed) pose
        ref = pipeline.tracker.ref_corners if pipeline.tracker is not None else None
        view = view_ar.draw(frame.copy(), out, pipeline.rows, pipeline.cols, ref)

        history.append({"read": t1 - t0, "process": t2 - t1})
        medians = {k: np.median([h[k] for h in history]) for k in history[0]}
        fps = 1 / max(sum(medians.values()), 1e-6)
        if debug:
            draw_debug(view, out, pipeline, fps,
                       {k: v * 1000 for k, v in medians.items()})
        view = status_bar(view, out.reading, words, out.state, fps)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(500 if source.is_images else 1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            debug = not debug
        elif key == ord("r"):          # reset: forget the paper and start again
            pipeline.reset()
            shown = None
            view_ar.reset()
        elif key == ord("s"):
            SNAPSHOTS.mkdir(parents=True, exist_ok=True)
            path = SNAPSHOTS / f"snap_{time.time_ns()}.png"
            cv2.imwrite(str(path), frame)
            print("saved", path)

    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
