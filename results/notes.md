## T2 observations
- Grid detected in 10/11 snapshots; inferred dimensions (10x10) matched the ground-truth grid size.
- Rejection verified on non-grid inputs (plain surface and text page), returning "no grid" without false detections.
- Weakest detected snapshot: 04b_tilt_bottom_closer (score 0.32) due to strong tilt and slight paper curvature.
- Failure case: 11_occ_finger (finger/pen occluding the frame), resulting in no grid detection.
- Rows and columns are estimated from letter ink projection profiles on the probed warp, keeping grid detection fast for real-time video.


## T3 observations
- Tested cell reading and word search across multiple grid sizes (`10x10`, `12x12`, `14x14`, `16x16`, plus `8x8` template generation) using live camera/video and image inputs with `words.txt`.
- Confirmed both positive matches (`found`, including `found with doubt` when a letter/cell is less certain) and non-existent words (`NOT found`, e.g., `DETECTOR: NOT found` when absent from the grid).
- Visual inspection during T3 is shown in the `Reading` window on the warped grid; drawing highlights directly onto the paper in the main video frame belongs to Stage T5.
- From `results/reader_summary.csv`, `gaussian` + `adaptive` achieved the strongest overall score (`99.4%` mean accuracy, `97.0%` worst-case), while `bilateral` + `otsu` had lower worst-case accuracy (`93.0%`).
- Most confusions in `results/reader_errors.csv` and `confusion.png` occur between visually similar letters such as `K`/`X`, `S`/`B`, `Q`/`O`, and `D`/`O`/`B`, especially under rotation (`02_rot_30deg`, `03_rot_90ccw`) or perspective tilt (`04b_tilt_bottom_closer`), where secondary cues (`holes`, `aspect ratio`, fill/stroke structure) help disambiguate close scores.
- Error 1 (`02_rot_30deg`, `(1, 9)`, `gaussian,otsu`): True `S`, Pred `B` (`conf=0.77`), Top-3 `[('B', 0.77), ('S', 0.73), ('R', 0.62)]` — rotation and Otsu binarization closed/thickened the `S` strokes close to `B`.
- Error 2 (`03_rot_90ccw`, `(0, 4)`, `median,otsu`): True `K`, Pred `X` (`conf=0.80`), Top-3 `[('X', 0.80), ('K', 0.80), ('N', 0.76)]` — `90ccw` rotation caused a tie (`0.80`) between diagonal/branch strokes of `K` and `X`.
- Error 3 (`03_rot_90ccw`, `(0, 5)`, `median,otsu`): True `Q`, Pred `O` (`conf=0.87`), Top-3 `[('O', 0.87), ('Q', 0.87), ('D', 0.72)]` — tied (`0.87`) as the tail of `Q` became less distinct under rotation and Otsu thresholding.
- Error 4 (`03_rot_90ccw`, `(7, 6)`, `median,otsu`): True `D`, Pred `O` (`conf=0.91`), Top-3 `[('O', 0.91), ('D', 0.91), ('Q', 0.79)]` — tied (`0.91`) as the straight vertical stroke of `D` blended with the curved loop after `90ccw` rotation.
- Error 5 (`04b_tilt_bottom_closer`, `(0, 3)`, `gaussian,adaptive`): True `B`, Pred `D` (`conf=0.86`), Top-3 `[('D', 0.86), ('B', 0.86), ('O', 0.77)]` — perspective tilt weakened the middle bar of `B`, tying with `D` (`0.86`).