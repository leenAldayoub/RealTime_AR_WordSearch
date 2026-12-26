## T2 observations
- Grid detected in 10/11 snapshots (`mean time = 21.6 ms`); inferred dimensions (`10x10`) matched the ground-truth grid size.
- Rejection verified on non-grid inputs (plain surface and text page), returning "no grid" without false detections.
- Weakest detected snapshot: `04b_tilt_bottom_closer` (score `0.32`) due to strong tilt and slight paper curvature.
- Failure case: `11_occ_finger` (finger/pen occluding the frame), resulting in no grid detection.
- Rows and columns are estimated from letter ink projection profiles on the probed warp, keeping grid detection fast for real-time video.

## T3 observations
- Tested cell reading and word search across multiple grid sizes (`8x8`, `10x10`, `12x12`, `14x14`, `16x16`) and 6 fonts in `new_puzzles.csv` (`100.0%` on most grids, lowest `99.0%` on `Times Bold 10x10`, `7/7` words found in all 30 cases, all ending in `TRACK`).
- Confirmed both positive matches (`found`, including `found with doubt` when a letter/cell is less certain) and non-existent words (`NOT found`, e.g., `DETECTOR: NOT found` when absent from the grid).
- Visual inspection during T3 is shown in the `Reading` window on the warped grid; drawing highlights directly onto the paper in the main video frame belongs to Stage T5.
- From `results/reader_summary.csv`, `gaussian` + `otsu`, `median` + `otsu`, `bilateral` + `adaptive`, and `bilateral` + `otsu` all reached `99.9%` mean accuracy (`99.0%` worst-case, `8.0` words found except `7.9` for `bilateral` + `adaptive`), while `gaussian` + `adaptive` achieved `99.8%` (`99.0%` worst-case, `8.0` words) and `median` + `adaptive` achieved `99.6%` (`98.0%` worst-case, `8.0` words).
- Most confusions in `results/reader_errors.csv` and `confusion.png` occur between visually similar letters such as `K`/`X`, `S`/`B`, `Q`/`O`, and `D`/`O`/`B`, especially under rotation (`02_rot_30deg`, `03_rot_90ccw`) or perspective tilt (`04b_tilt_bottom_closer`), where secondary cues (`holes`, `aspect ratio`, fill/stroke structure) help disambiguate close scores.
- Error 1 (`02_rot_30deg`, `(1, 9)`, `gaussian,otsu`): True `S`, Pred `B` (`conf=0.77`), Top-3 `[('B', 0.77), ('S', 0.73), ('R', 0.62)]` — rotation and Otsu binarization closed/thickened the `S` strokes close to `B`.
- Error 2 (`03_rot_90ccw`, `(0, 4)`, `median,otsu`): True `K`, Pred `X` (`conf=0.80`), Top-3 `[('X', 0.80), ('K', 0.80), ('N', 0.76)]` — `90ccw` rotation caused a tie (`0.80`) between diagonal/branch strokes of `K` and `X`.
- Error 3 (`03_rot_90ccw`, `(0, 5)`, `median,otsu`): True `Q`, Pred `O` (`conf=0.87`), Top-3 `[('O', 0.87), ('Q', 0.87), ('D', 0.72)]` — tied (`0.87`) as the tail of `Q` became less distinct under rotation and Otsu thresholding.
- Error 4 (`03_rot_90ccw`, `(7, 6)`, `median,otsu`): True `D`, Pred `O` (`conf=0.91`), Top-3 `[('O', 0.91), ('D', 0.91), ('Q', 0.79)]` — tied (`0.91`) as the straight vertical stroke of `D` blended with the curved loop after `90ccw` rotation.
- Error 5 (`04b_tilt_bottom_closer`, `(0, 3)`, `gaussian,adaptive`): True `B`, Pred `D` (`conf=0.86`), Top-3 `[('D', 0.86), ('B', 0.86), ('O', 0.77)]` — perspective tilt weakened the middle bar of `B`, tying with `D` (`0.86`).

### Secondary feature ablation (`holes` and `aspect ratio`)

| Setting (`HOLE_EXTRA`, `HOLE_MISSING`, `ASPECT_WEIGHT`) | Gaussian + Adaptive Accuracy (Mean / Worst) | Total Errors (All Combinations) | Top Confusion |
| --- | --- | --- | --- |
| Default (`0.12`, `0.04`, `0.15`) | `99.4%` / `97.0%` | `74` | `('B', 'D')` (6) |
| Holes only (`0.12`, `0.04`, `0.0`) | `99.3%` / `97.0%` | `77` | `('B', 'D')` (7) |
| Aspect ratio only (`0.0`, `0.0`, `0.15`) | `100.0%` / `100.0%` | `23` | None (`[]`) |
| Disabled (`0.0`, `0.0`, `0.0`) | `100.0%` / `100.0%` | `25` | None (`[]`) |

- Note: the table above reflects the earlier ablation run (see `summary_holes_only.csv` and `summary_ratio_only.csv`); the current `reader_summary.csv` reports `99.6%–99.9%` mean (`98.0%–99.0%` worst-case).
- Isolating the secondary features showed that hole penalties (`HOLE_EXTRA=0.12`, `HOLE_MISSING=0.04`) degraded accuracy (`77` errors with holes only, `74` with both enabled), whereas aspect ratio alone (`ASPECT_WEIGHT=0.15`) achieved `100.0%` on `gaussian` + `adaptive` and reduced total errors to `23` (vs. `25` when all three are `0.0`).
- Cause: blur, distance, tilt, and fixed-threshold contour hole detection (`> 100`) can close small loops (such as in `B`) or miscount contours, penalizing correct letters, while aspect ratio (`width/height`) helps distinguish proportions cleanly.
- Decision: set `HOLE_EXTRA = 0.0` and `HOLE_MISSING = 0.0` (keeping the feature code in place as an option) in `ar_wordsearch/reader.py`.
- Limitation: the test set is small and uses consistent paper and font rendering, so results on other fonts or heavy occlusion may vary.

## T4 observations

### Tracking and robustness (`tracking.csv`)
- **Full-detection rate:** `12.0%–22.7%` across the 13 scenarios (exceeding `20%` in `static + hand 40%` at `22.7%` and `fast full turn` at `20.0%`).
- **Tracking speed:** `9.0–14.3 ms/frame` in `TRACK` state across scenarios with valid timing.
- **Words found & re-search:** `8/8` words found with `1` word search (`searches=1`) in 12 out of 13 scenarios (`static`, `slide`, `rotate +-35 deg`, `zoom out 30%`, `tilt`, `static + hand 10%/25%/40%`, `slide + hand 25%`, `jerky moves`, `slide + paper bending 1%`, and `slide + paper bending 2%`).
- **Corner accuracy:** mean error `0.02–2.92 px` (max `0.02–4.79 px`) across the 12 successful scenarios; `track_after_hand = 100%` in all 4 hand-occlusion scenarios.
- **Failure / edge case:** `fast full turn` never entered `TRACK` (`first_TRACK_frame` empty), found `0` words (`searches=0`), and showed `4.07 px` mean (`5.45 px` max) corner error because rapid full rotation exceeded frame-to-frame tracking limits.

### Limits (`min_cell_size.csv`, `max_tilt.csv`, `lighting.csv`)
- **Minimum cell size (`min_cell_size.csv`):**
  - `snapshot 01`: `100.0%` accuracy and `8/8` words down to `14.8 px` (`scale=0.24`); drops to `96.0%` (`7` words) at `12.2 px` and `86.0%` (`4` words) at `9.6 px`.
  - `snapshot 06`: `100.0%` accuracy and `8/8` words down to `14.8 px` (`scale=0.24`); drops to `98.0%` (`7` words) at `12.3 px` and `84.0%` (`3` words) at `9.7 px`.
  - `example_2`: `100.0%` accuracy and `8/8` words down to `18.3 px` (`scale=0.65`), `99.3%` (`8` words) at `14.1 px`, `98.6%` (`8` words) at `11.2 px`, `91.7%` (`3` words) at `9.3 px`, `85.4%` (`3` words) at `7.9 px`, `63.2%` (`0` words) at `6.7 px`, `26.4%` (`0` words) at `5.7 px`, and `no grid` at `scale=0.16`.
- **Maximum tilt (`max_tilt.csv`):**
  - `snapshot 01`: `100.0%` accuracy and `8/8` words up to `70°` (`smallest_cell_px = 29.8 px`); `no grid` at `80°`.
  - `example_2`: `100.0%` accuracy and `8/8` words up to `50°` (`19.8 px`); drops to `98.6%` (`6` words) at `60°` (`15.9 px`), `93.1%` (`4` words) at `70°` (`11.0 px`), and `no grid` at `80°`.
- **Lighting and shadows (`lighting.csv`):**
  - `adaptive`, `clahe`, and `bgnorm` all maintained `100.0%` accuracy across every shadow level from `0.0` to `0.8` on both `snapshot 01` and `example_2`.
  - `otsu` held `100.0%` up to shadow `0.5`, then degraded under strong shadows: `74.0%` (`0.65`) and `45.0%` (`0.8`) on `snapshot 01`; `98.6%` (`0.65`) and `72.2%` (`0.8`) on `example_2`.

### T5 projection error (`projection.csv`)
- With smoothing enabled: corner error `0.02 px` (`static`), `0.95 px` (`slide`), `0.99 px` (`rotate +-35 deg`), `2.0 px` (`zoom out 30%`), `1.88 px` (`tilt`), `0.14 px` (`static + hand 25%`); max word-end error up to `6.53 px` on `tilt`.
- Without smoothing (`slide, no smoothing`): corner error `0.07 px`, mean/max word-end error `0.07 px` / `0.17 px`.
- Occlusion masking (`static + hand 25%`): `line_pixels_over_the_hand = 0.0%`.

### State machine transitions (from code)
| State | Purpose | Entry / Transition conditions (verify in `tracker.py` / `__main__.py`) |
| --- | --- | --- |
| `SEARCH` | Detect grid from scratch | Initial state, or after `LOST` when grid is missing; moves to `LOCK` on detection |
| `LOCK` | Confirm grid stability | From `SEARCH`; moves to `READ` after stability frames, or back to `SEARCH`/`LOST` |
| `READ` | Warp, read cells, vote, solve | From `LOCK` (or on sheet replacement); moves to `TRACK` once read/voting finishes |
| `TRACK` | Frame-to-frame pose tracking | From `READ`; stays in `TRACK` while valid, moves to `LOST` on failure/occlusion |
| `LOST` | Handle occlusion / dropout | From `TRACK`/`LOCK` on loss; transitions to `SEARCH` (or re-`TRACK`) per code rules |

### Thresholds and live-camera notes
- **Code thresholds:** `REPLACED_BELOW = 0.6`, `SHARP_RATIO = 0.5`, `SPEED_MAX = 0.02` (verify exact values in code).
- **Performance CSV (`performance.csv`):** `T1` `33.1 FPS` (`read 26.6 ms`, `preprocess 2.1 ms`, `display 1.6 ms`), `T2` `29.9 FPS` (`read 12.6 ms`, `preprocess 0.3 ms`, `display 2.1 ms`), `T3` `29.3 FPS` (`12x12`: `read 13.4 ms`, `preprocess 0.4 ms`, `display 2.2 ms`) and `31.5 FPS` (`10x10`: `read 26.2 ms`, `preprocess 0.3 ms`, `display 1.7 ms`).
- **Simulation vs. live camera:** `tracking.csv`, `min_cell_size.csv`, and `max_tilt.csv` come from simulated transforms/scenarios rather than standalone live-camera measurements; absolute sharpness is not reliable on its own.
- **Live webcam checks :**
  - Partial occlusion (`37%` with pen): stayed in `TRACK` (`34.3 FPS`, `full detections 8.1%`, `6/9` words).
  - Heavy/full cover (white sheet): transitioned cleanly to `SEARCH` (`32.0 FPS`, `full detections 9.9%`).
  - Word stability: fluctuated between `3/9` (with `searches=25` during re-check/shift), `6/9`, and `8/9` (`ROBOT` not found), confirming the need for steady framing and voting.