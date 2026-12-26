"""Print the tables of the report from the CSV files
python -m experiments.make_tables > results/tables.md
"""
import csv
from collections import defaultdict
from pathlib import Path

R = Path("results")


def rows(name):
    path = R / f"{name}.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.reader(f) if r and not r[0].startswith("#")]


def table(title, header, body):
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in body:
        print("| " + " | ".join(str(c) for c in row) + " |")


def main():
    data = rows("filters")
    if data:
        table("T1: filters on artificial noise (PSNR dB, time ms) - filters.csv",
              ["case", "filter", "PSNR dB", "time ms"], data[1:])
    data = rows("snapshots_filters")
    if data:
        acc = defaultdict(list)
        for image, case, filt, psnr, ms in data[1:]:
            acc[(case, filt)].append((float(psnr), float(ms)))
        body = [[c, f, f"{sum(p for p, _ in v) / len(v):.2f}", f"{sum(m for _, m in v) / len(v):.2f}"]
                for (c, f), v in acc.items()]
        table("T1: filters on camera snapshots, mean of the snapshots - snapshots_filters.csv",
              ["case", "filter", "PSNR dB", "time ms"], body)
    data = rows("reader_summary")
    if data:
        table("T1/T3: effect of filter and threshold on reading - reader_summary.csv",
              data[0], data[1:])
    data = rows("grid")
    if data:
        found = [r for r in data[1:] if r[1] == "yes"]
        table("T2: grid detection on the snapshots - grid.csv",
              ["snapshots", "grid found", "mean time ms"],
              [[len(data) - 1, len(found),
                f"{sum(float(r[5]) for r in found) / max(len(found), 1):.1f}"]])
    for name, title in (("tracking", "T4: tracking on synthetic videos - tracking.csv"),
                        ("min_cell_size", "T4: smallest cell - min_cell_size.csv"),
                        ("max_tilt", "T4: largest tilt - max_tilt.csv"),
                        ("lighting", "T4: shadow and threshold - lighting.csv"),
                        ("projection", "T5: projection error in pixels - projection.csv"),
                        ("new_puzzles", "Unseen puzzles (sizes, fonts) - new_puzzles.csv"),
                        ("performance", "Speed - performance.csv")):
        data = rows(name)
        if data:
            table(title, data[0], data[1:])


if __name__ == "__main__":
    main()
