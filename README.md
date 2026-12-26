# Real-Time AR Word Search Solver

The program looks at a printed word-search sheet through a camera, reads the
letters, finds the words of a text file in the eight directions and draws a
colored line on every found word, on the live video itself. The lines stay on
the paper when it moves, rotates or is partly covered by a hand or a pen.

Only classical computer vision is used: OpenCV and NumPy. No machine learning,
no deep learning, no OCR library. (Pillow is used once, to draw the letter
templates from system fonts.)

## Install
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m tools.make_templates      # draws the letter templates (needs Pillow)
```

## Run
One command, on a live camera or on a video file / image / folder of images:
```powershell
python -m ar_wordsearch --source 0 --words words.txt
python -m ar_wordsearch --source data/video-test.mp4 --words words.txt
python -m ar_wordsearch --source 0 --mirror      # for webcams that mirror the image
```

`words.txt` has one word per line (5 to 10 words). A word that is not in the
grid is shown in grey in the status bar.

| Key | Action |
|---|---|
| `q` | quit |
| `space` | pause |
| `s` | save a snapshot in `data/snapshots` |
| `d` | debug mode (state, tracked corners, timings, covered cells) |
| `r` | reset: forget the paper and start again |

The bar under the video shows the state, the FPS and the words: found words in
the color of their line, missing words in grey, a `?` when a letter was doubtful.

## How it works

The system is a state machine (shown on the screen in debug mode):
`SEARCH` -> `LOCK` -> `READ` -> `TRACK`, and `LOST` when the paper disappears.

1. **T1 video and preprocessing** (`video.py`, `preprocess.py`): one class reads
   a camera, a video or a folder. Gaussian filter and adaptive threshold were
   chosen from the measurements in `results/`.
2. **T2 grid** (`grid.py`): contours, convex quadrilaterals, the one that holds
   regular rows and columns of letters; sub-pixel corners, perspective warp,
   rows and columns counted from the projection profile, cell map and the eight
   neighbours. A frame without a grid is rejected.
3. **T3 letters and words** (`reader.py`, `search.py`, `solver.py`): letters are
   isolated with connected components and matched with templates from 11 system
   font folders in `templates/` (normalized cross-correlation); best three
   candidates and a confidence per cell; the four rotations are tried and the one
   that finds more words is kept; word search in 8 directions, then a tolerant
   search that may replace one or two doubtful letters (the word is then marked
   with `?`).
4. **T4 tracking** (`tracker.py`, `stability.py`, `pipeline.py`): Lucas-Kanade
   optical flow and a RANSAC homography follow the paper, a full detection
   checks the pose from time to time, the letters are voted over several sharp
   and steady frames, and the search runs again only if the letters change.
5. **T5 augmented reality** (`overlay.py`): the lines are drawn on a canvas that
   has the size of the warped grid and moved to the frame with the inverse
   homography; the pose is smoothed; the lines stop at the cells covered by a
   hand or a pen.

## Folders

```text
ar_wordsearch/   the application
tools/           make_templates.py (letter templates)
templates/       the generated letter templates (11 font folders)
tests/           unit tests
experiments/     measurements for the report
data/            example pictures, ground truth, snapshots
results/         CSV files, notes, tables, and measurement images
```

## Tests and measurements

```powershell
python -m pytest
python -m experiments.compare_filters         # T1: filters, PSNR, Otsu / adaptive
python -m experiments.test_snapshots          # T1: the same on the camera snapshots
python -m experiments.test_grid               # T2: grid detection on the snapshots
python -m experiments.eval_reader             # T3: accuracy, confusion matrix, errors
python -m experiments.tracking_eval           # T4: tracking on synthetic videos
python -m experiments.limits                  # T4: smallest cell, largest tilt, shadows
python -m experiments.projection_error        # T5: error of the projection
python -m experiments.new_puzzles             # unseen grid sizes and fonts
python -m experiments.make_tables             # regenerate summary tables
```

## Known limits

- A cell must be at least about 15 pixels wide in the image; below that similar
  letters (M/H, O/Q, B/D) are mixed.
- On the main snapshot evaluation (`reader_summary.csv`), mean accuracy is
  `99.6%–99.9%` (`98.0%–99.0%` worst-case); performance drops at smaller scales
  (e.g., `96.0%`–`98.0%` around `12.2–12.3 px`, `84.0%`–`86.0%` around
  `9.6–9.7 px`). Voting and tolerant search help recover words in live video.
- In `tracking.csv`, `paper bending` was tested up to `2%` (both passed with
  `8/8` words, corner error rising from `1.37 px` at `1%` to `2.92 px` mean /
  `4.79 px` max at `2%`); stronger bending further disturbs tracking.
- Fast full rotation (`fast full turn`) exceeds frame-to-frame tracking limits
  (did not enter `TRACK`, `0/8` words found).
- Strong motion blur prevents reading until the paper is still again.
- Tracking and occlusion were measured mainly on synthetic videos; the live camera
  was tested by hand (see `results/notes.md`).