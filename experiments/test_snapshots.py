"""Filters and thresholds on camera snapshots.
Run from the project folder: python -m experiments.test_snapshots
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.preprocess import binarize, denoise
from experiments.compare_filters import add_noise, motion_blur

# PSNR needs a clean reference, so it uses only the clean snapshots
CLEAN = ("01", "02", "06")


def label(image, text):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (420, 50), 255, -1)
    cv2.putText(image, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    return image


def main():
    out = Path("results/snapshots")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = sorted(p for p in Path("data/snapshots").iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rows = []

    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        name = path.name.split(".")[0]

        # Otsu against Adaptive on every snapshot
        panels = [label(gray, "original"),
                  label(binarize(gray, "otsu"), "otsu"),
                  label(binarize(gray, "adaptive"), "adaptive")]
        cv2.imwrite(str(out / f"{name}_threshold.png"), np.hstack(panels))

        if not name.startswith(CLEAN):
            continue
        cases = {"noise": add_noise(gray, rng),
                 "noise+motion": add_noise(motion_blur(gray), rng)}
        cv2.imwrite(str(out / f"{name}_blur.png"), np.hstack(
            [label(gray, "original"), label(motion_blur(gray), "motion blur")]))

        for case, bad in cases.items():
            rows.append([name, case, "none", round(cv2.PSNR(gray, bad), 2), 0])
            for method in ("gaussian", "median", "bilateral"):
                times = []
                for _ in range(20):
                    start = time.perf_counter()
                    result = denoise(bad, method)
                    times.append(time.perf_counter() - start)
                rows.append([name, case, method,
                             round(cv2.PSNR(gray, result), 2),
                             round(float(np.median(times)) * 1000, 2)])

    with open("results/snapshots_filters.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "case", "filter", "psnr_db", "time_ms"])
        writer.writerows(rows)
    print(f"{len(paths)} snapshots, {len(rows)} rows saved in results/")


if __name__ == "__main__":
    main()