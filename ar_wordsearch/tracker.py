"""T4: follow the paper with Lucas-Kanade optical flow and a RANSAC homography.

The tracked points remember where they are on the rectified (warped) grid.
Every frame we find the homography "warped grid -> frame" from them, so the
pose never drifts like a chain of frame-to-frame homographies would, and the
corners always keep the same order.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .grid import CELL

TRACK_WIDTH = 640        # tracking works on a small copy of the frame
MAX_POINTS = 250
MIN_INLIERS = 12         # fewer points than this: the paper is lost
MAX_ERROR = 3.0          # pixels (small image): mean reprojection error
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def shrink(gray, width=TRACK_WIDTH):
    """(small image, scale). Full-size coordinates = small / scale."""
    if gray.shape[1] <= width:
        return gray, 1.0
    scale = width / gray.shape[1]
    size = (width, round(gray.shape[0] * scale))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA), scale


def turn_matrix(k, width, height):
    """3x3 matrix that gives the coordinates after np.rot90(image, k)."""
    matrix = np.eye(3)
    for _ in range(k % 4):
        # one quarter turn: (x, y) -> (y, width - x); the size is swapped
        matrix = np.array([[0, 1, 0], [-1, 0, width], [0, 0, 1]], float) @ matrix
        width, height = height, width
    return matrix


@dataclass
class TrackResult:
    ok: bool
    reason: str = ""
    inliers: int = 0
    error: float = 0.0


class PaperTracker:
    def __init__(self, rows, cols):
        self.size = (cols * CELL, rows * CELL)            # warped grid (w, h)
        w, h = self.size
        self.ref_corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        self.scale = 1.0
        self.prev = None
        self.ref_pts = None       # (N, 2) points on the warped grid
        self.cur_pts = None       # (N, 2) the same points in the small frame
        self.H = None             # warped grid -> small frame
        self.replenished = 0

    # ----------------------------------------------------------- pose
    @property
    def H_ref_to_frame(self):
        """Warped grid -> full-size frame."""
        return np.diag([1 / self.scale, 1 / self.scale, 1]) @ self.H

    def corners(self):
        """The four grid corners in the full-size frame (TL, TR, BR, BL)."""
        points = self.ref_corners.reshape(-1, 1, 2)
        return cv2.perspectiveTransform(points, self.H_ref_to_frame).reshape(4, 2)

    def quad_mask(self, shape):
        mask = np.zeros(shape, np.uint8)
        quad = cv2.perspectiveTransform(self.ref_corners.reshape(-1, 1, 2), self.H)
        cv2.fillConvexPoly(mask, np.int32(quad.reshape(4, 2)), 255)
        return mask

    # ---------------------------------------------------------- points
    def _new_points(self, small, count):
        mask = self.quad_mask(small.shape)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))   # stay inside the frame
        if self.cur_pts is not None:
            for x, y in self.cur_pts:
                cv2.circle(mask, (int(x), int(y)), 8, 0, -1)
        pts = cv2.goodFeaturesToTrack(small, count, 0.01, 6, mask=mask, blockSize=5)
        if pts is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        pts = pts.reshape(-1, 2).astype(np.float32)
        ref = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.linalg.inv(self.H))
        return pts, ref.reshape(-1, 2).astype(np.float32)

    def start(self, small, scale, H_frame_to_ref):
        """Begin tracking from a full detection (H_frame_to_ref from the grid)."""
        self.scale = scale
        self.H = np.diag([scale, scale, 1]) @ np.linalg.inv(H_frame_to_ref)
        self.prev = small
        self.cur_pts = None
        pts, ref = self._new_points(small, MAX_POINTS)
        self.cur_pts, self.ref_pts = pts, ref
        return len(pts) >= MIN_INLIERS

    # ---------------------------------------------------------- update
    def update(self, small):
        """Follow the paper into the next frame."""
        if self.cur_pts is None or len(self.cur_pts) < MIN_INLIERS:
            return TrackResult(False, "few points")
        p0 = self.cur_pts.reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev, small, p0, None, **LK_PARAMS)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(small, self.prev, p1, None, **LK_PARAMS)
        drift = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (drift < 1.0)
        if good.sum() < MIN_INLIERS:
            return TrackResult(False, "flow lost", int(good.sum()))

        cur, ref = p1.reshape(-1, 2)[good], self.ref_pts[good]
        H, inlier = cv2.findHomography(ref, cur, cv2.RANSAC, 3.0)
        if H is None:
            return TrackResult(False, "no homography")
        inlier = inlier.ravel().astype(bool)
        count = int(inlier.sum())
        if count < MIN_INLIERS:
            return TrackResult(False, "few inliers", count)

        projected = cv2.perspectiveTransform(ref[inlier].reshape(-1, 1, 2), H)
        error = float(np.linalg.norm(projected.reshape(-1, 2) - cur[inlier], axis=1).mean())
        if error > MAX_ERROR:
            return TrackResult(False, "reprojection error", count, error)

        quad = cv2.perspectiveTransform(self.ref_corners.reshape(-1, 1, 2), H).reshape(4, 2)
        area = cv2.contourArea(quad.astype(np.float32))
        if not cv2.isContourConvex(quad.astype(np.float32)) or area < 0.005 * small.size:
            return TrackResult(False, "bad shape", count, error)

        self.H, self.prev = H, small
        self.cur_pts, self.ref_pts = cur[inlier], ref[inlier]      # outliers (a hand) go
        if len(self.cur_pts) < 0.6 * MAX_POINTS:                  # add fresh points
            pts, new_ref = self._new_points(small, MAX_POINTS - len(self.cur_pts))
            if len(pts):
                self.cur_pts = np.vstack([self.cur_pts, pts])
                self.ref_pts = np.vstack([self.ref_pts, new_ref])
                self.replenished += 1
        return TrackResult(True, "", count, error)
