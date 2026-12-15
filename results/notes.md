## T2 observations
- Grid detected in 10/11 snapshots; inferred dimensions (10x10) matched the ground-truth grid size.
- Rejection verified on non-grid inputs (plain surface and text page), returning "no grid" without false detections.
- Weakest detected snapshot: 04b_tilt_bottom_closer (score 0.32) due to strong tilt and slight paper curvature.
- Failure case: 11_occ_finger (finger/pen occluding the frame), resulting in no grid detection.
- Rows and columns are estimated from letter ink projection profiles on the probed warp, keeping grid detection fast for real-time video.