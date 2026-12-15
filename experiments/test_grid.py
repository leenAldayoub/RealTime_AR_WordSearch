"""Run grid detection on every snapshot.
python -m experiments.test_grid
"""
import csv
import time
from pathlib import Path

import cv2

from ar_wordsearch.grid import detect_grid, draw_grid


def main():
    out = Path("results/grid")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(Path("data/snapshots").iterdir()):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        start = time.perf_counter()
        grid = detect_grid(gray)
        ms = round((time.perf_counter() - start) * 1000, 1)
        name = path.name.split(".")[0]
        if grid is None:
            rows.append([name, "no", "", "", "", ms])
        else:
            rows.append([name, "yes", grid.rows, grid.cols, round(grid.score, 2), ms])
            draw_grid(frame, grid)
            cv2.imwrite(str(out / f"{name}_warped.png"), grid.warped)
        cv2.imwrite(str(out / f"{name}.png"), frame)
        print(rows[-1])

    with open("results/grid.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "found", "rows", "cols", "score", "time_ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()