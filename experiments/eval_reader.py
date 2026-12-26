"""Measure the letter reader on the snapshots and the two examples.
python -m experiments.eval_reader
Writes results/reader_*.csv, results/confusion.csv and results/confusion.png
"""
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LETTERS, load_templates
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import solve

TRUTH_1 = Path("data/ground_truth.txt").read_text().split()
TRUTH_2 = Path("data/ground_truth_example2.txt").read_text().split()
DENOISE = ("gaussian", "median", "bilateral")
THRESHOLD = ("adaptive", "otsu")
DEFAULT = ("gaussian", "adaptive")


def images():
    yield "example_1", Path("data/example_1.png"), TRUTH_1
    yield "example_2", Path("data/example_2.jpg"), TRUTH_2
    for path in sorted(Path("data/snapshots").glob("*.png")):
        yield path.name.split(".")[0], path, TRUTH_1


def confusion_image(matrix):
    cell = 28
    size = 27 * cell
    image = np.full((size, size), 255, np.uint8)
    peak = max(matrix.max(), 1)
    for i in range(26):
        for j in range(26):
            value = 255 - int(255 * min(matrix[i, j] / peak, 1) ** 0.5)
            cv2.rectangle(image, ((j + 1) * cell, (i + 1) * cell),
                          ((j + 2) * cell - 1, (i + 2) * cell - 1), value, -1)
        for k, ch in ((i + 1, LETTERS[i]),):
            cv2.putText(image, ch, (k * cell + 6, cell - 8), 0, 0.5, 0, 1)
            cv2.putText(image, ch, (6, k * cell + 20), 0, 0.5, 0, 1)
    return image


def main():
    words = load_words("words.txt")
    bank = load_templates()
    print("fonts:", ", ".join(bank.fonts))
    out = Path("results")
    out.mkdir(exist_ok=True)

    rows, errors = [], []
    confusion = np.zeros((26, 26), int)
    for name, path, truth in images():
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        grid = detect_grid(gray)
        if grid is None:
            rows.append([name, "-", "-", "no grid", "", "", "", ""])
            print(name, "no grid")
            continue
        total = len(truth) * len(truth[0])
        for den in DENOISE:
            for thr in THRESHOLD:
                start = time.perf_counter()
                reading = solve(grid.warped, grid.rows, grid.cols, words,
                                bank, den, thr)
                ms = (time.perf_counter() - start) * 1000
                good = sum(a == b for t, r in zip(truth, reading.letters)
                           for a, b in zip(t, r)) if reading.rows == len(truth) else 0
                final = sum(bool(m) for m in reading.matches.values())
                rows.append([name, den, thr, round(100 * good / total, 1),
                             reading.exact_found, final, reading.rotation, round(ms)])
                if reading.rows != len(truth):
                    continue
                for r, (t_line, r_line) in enumerate(zip(truth, reading.letters)):
                    for c, (t, got) in enumerate(zip(t_line, r_line)):
                        if (den, thr) == DEFAULT:
                            confusion[LETTERS.index(t), LETTERS.index(got)] += 1
                        if t != got:
                            errors.append([name, den, thr, r, c, t, got,
                                           round(float(reading.conf[r, c]), 2),
                                           [(ch, round(sc, 2)) for ch, sc in reading.top3[r][c]]])
        print(name, rows[-len(DENOISE) * len(THRESHOLD)][3:])

    with open(out / "reader_accuracy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "denoise", "threshold", "accuracy_%",
                         "words_exact", "words_final", "rotation", "time_ms"])
        writer.writerows(rows)

    # average accuracy of every filter/threshold pair (snapshots with a grid)
    summary = []
    for den in DENOISE:
        for thr in THRESHOLD:
            values = [r[3] for r in rows if r[1] == den and r[2] == thr
                      and not str(r[0]).startswith("example")]
            finals = [r[5] for r in rows if r[1] == den and r[2] == thr
                      and not str(r[0]).startswith("example")]
            summary.append([den, thr, round(float(np.mean(values)), 1),
                            round(min(values), 1), round(float(np.mean(finals)), 2)])
    with open(out / "reader_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["denoise", "threshold", "mean_accuracy_%", "worst_%",
                         "mean_words_found_final"])
        writer.writerows(summary)
    print("\n", *summary, sep="\n")

    with open(out / "reader_errors.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "denoise", "threshold", "row", "col", "true",
                         "read", "conf", "top3"])
        writer.writerows(errors)
    np.savetxt(out / "confusion.csv", confusion, fmt="%d", delimiter=",",
               header=",".join(LETTERS), comments="")
    cv2.imwrite(str(out / "confusion.png"), confusion_image(confusion))

    pairs = Counter({(LETTERS[i], LETTERS[j]): confusion[i, j]
                     for i in range(26) for j in range(26)
                     if i != j and confusion[i, j]})
    print("\nmost confused (true, read):", pairs.most_common(5))
    print("errors (all combinations):", len(errors), "- see results/reader_errors.csv")


if __name__ == "__main__":
    main()
