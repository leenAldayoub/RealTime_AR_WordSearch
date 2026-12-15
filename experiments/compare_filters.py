"""T1 experiments. Run from the project folder:
python -m experiments.compare_filters
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.preprocess import binarize, denoise


def add_noise(gray, rng):
    noisy = gray + rng.normal(0, 15, gray.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    spots = rng.random(gray.shape)
    noisy[spots < 0.005] = 0
    noisy[spots > 0.995] = 255
    return noisy


def motion_blur(gray, length=15):
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1 / length
    return cv2.filter2D(gray, -1, kernel)


def uneven_light(gray):
    ramp = np.linspace(0.25, 1.0, gray.shape[1])
    return (gray * ramp).astype(np.uint8)


def main():
    clean = cv2.imread("data/example_1.png", cv2.IMREAD_GRAYSCALE)
    if clean is None:
        raise SystemExit("data/example_1.png not found")
    out = Path("results")
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    cases = {"noise": add_noise(clean, rng),
             "noise+motion": add_noise(motion_blur(clean), rng)}
    rows = []
    for case, image in cases.items():
        cv2.imwrite(str(out / f"{case}.png"), image)
        rows.append([case, "none", round(cv2.PSNR(clean, image), 2), 0])
        for name in ("gaussian", "median", "bilateral"):
            times = []
            for _ in range(20):
                start = time.perf_counter()
                result = denoise(image, name)
                times.append(time.perf_counter() - start)
            cv2.imwrite(str(out / f"{case}_{name}.png"), result)
            rows.append([case, name, round(cv2.PSNR(clean, result), 2),
                         round(float(np.median(times)) * 1000, 2)])

    with open(out / "filters.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "filter", "psnr_db", "time_ms"])
        writer.writerows(rows)
    for row in rows:
        print(row)

    shadow = uneven_light(clean)
    cv2.imwrite(str(out / "uneven.png"), shadow)
    for name in ("otsu", "adaptive"):
        cv2.imwrite(str(out / f"uneven_{name}.png"), binarize(shadow, name))


if __name__ == "__main__":
    main()