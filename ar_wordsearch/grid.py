"""T2: find the grid frame, rectify it, count rows/columns and map the cells."""
from dataclasses import dataclass

import cv2
import numpy as np

from .preprocess import binarize, denoise, downscale

CELL = 64          # size of one cell in the rectified image
PROBE = 640        # size of the square warp used to count rows and columns
SIZES = range(8, 17)
MIN_SCORE = 0.30   # how periodic the letters must be to accept a grid


@dataclass
class Grid:
    corners: np.ndarray   # 4x2 in frame pixels: TL, TR, BR, BL
    rows: int
    cols: int
    H: np.ndarray         # frame -> rectified
    H_inv: np.ndarray     # rectified -> frame
    warped: np.ndarray    # rectified gray image, square cells
    score: float

    def to_frame(self, points):
        points = np.float32(points).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(points, self.H_inv).reshape(-1, 2)

    def center(self, row, col):
        """Center of a cell in frame pixels."""
        return self.to_frame([((col + 0.5) * CELL, (row + 0.5) * CELL)])[0]

    def neighbors(self, row, col):
        """The (up to) eight cells around a cell."""
        return [(row + dr, col + dc)
                for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc)
                and 0 <= row + dr < self.rows and 0 <= col + dc < self.cols]


def order_corners(points):
    """Clockwise on screen, starting from the corner with the smallest x+y."""
    points = np.float32(points).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def find_quads(binary):
    """Convex quadrilaterals that are large enough to be the grid."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.04 * binary.size
    quads = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(order_corners(approx))
    return sorted(quads, key=cv2.contourArea, reverse=True)[:10]


def warp(gray, corners, width, height):
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv2.getPerspectiveTransform(np.float32(corners), target)
    return cv2.warpPerspective(gray, H, (width, height)), H


def letter_mask(warped):
    """Keep only the components that have the size of a letter."""
    binary = binarize(warped, "adaptive")
    size = binary.shape[0]
    margin = size // 50                      # ignore the frame line itself
    binary[:margin], binary[-margin:] = 0, 0
    binary[:, :margin], binary[:, -margin:] = 0, 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    w, h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    keep = ((h >= size // 64) & (h <= size // 8) & (w <= size // 8)
            & (area >= 15))
    keep[0] = False                          # background
    return (keep[labels] * 255).astype(np.uint8), int(keep.sum())


def count_cells(profile):
    """Number of cells that best explains the period of a projection profile.

    With n cells the letter centers are at (k + 0.5) / n, where
    -cos(2*pi*n*x) equals 1, so the true n gets the highest score.
    """
    total = profile.sum()
    if total == 0:
        return 0, 0.0
    x = (np.arange(len(profile)) + 0.5) / len(profile)
    scores = [float(np.sum(profile * -np.cos(2 * np.pi * n * x)) / total)
              for n in SIZES]
    best = int(np.argmax(scores))
    return SIZES[best], scores[best]


def analyse(gray, corners):
    """Return (score, rows, cols) if the quad looks like a letter grid."""
    probe, _ = warp(gray, corners, PROBE, PROBE)
    mask, letters = letter_mask(probe)
    cols, col_score = count_cells(mask.sum(axis=0, dtype=np.float64))
    rows, row_score = count_cells(mask.sum(axis=1, dtype=np.float64))
    score = min(col_score, row_score)
    # most cells must hold a letter (up to ~40% may be hidden)
    if score < MIN_SCORE or letters < 0.6 * rows * cols:
        return None
    return score, rows, cols


def refine(gray, corners):
    """Sub-pixel corner positions on the full-resolution frame."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    points = corners.reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(gray, points, (5, 5), (-1, -1), criteria)
    points = points.reshape(4, 2)
    # keep the original point if the refinement jumped away
    moved = np.linalg.norm(points - corners, axis=1)
    return np.where(moved[:, None] < 6, points, corners).astype(np.float32)


def detect_grid(gray):
    """Find the letter grid in a grayscale frame. Return a Grid or None."""
    small, scale = downscale(gray, 960)
    binary = binarize(denoise(small), "adaptive")

    found = []
    for quad in find_quads(binary):
        full = quad / scale
        result = analyse(gray, full)
        if result:
            found.append((*result, full))
    if not found:
        return None

    # the frame gives an outer and an inner contour: among the good
    # candidates take the smallest one (the inner edge)
    best_score = max(item[0] for item in found)
    good = [item for item in found if item[0] >= best_score - 0.1]
    score, rows, cols, corners = min(good, key=lambda i: cv2.contourArea(i[3]))

    corners = refine(gray, corners)
    warped, H = warp(gray, corners, cols * CELL, rows * CELL)
    return Grid(corners, rows, cols, H, np.linalg.inv(H), warped, score)


def draw_grid(frame, grid):
    """Draw the frame, the corners and the cell centers."""
    cv2.polylines(frame, [np.int32(grid.corners)], True, (0, 200, 0), 2)
    for i, (x, y) in enumerate(np.int32(grid.corners)):
        cv2.circle(frame, (int(x), int(y)), 6, (0, 0, 255), -1)
        cv2.putText(frame, str(i + 1), (int(x) + 8, int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    centers = grid.to_frame([((c + 0.5) * CELL, (r + 0.5) * CELL)
                             for r in range(grid.rows) for c in range(grid.cols)])
    for x, y in np.int32(centers):
        cv2.circle(frame, (int(x), int(y)), 3, (255, 0, 0), -1)
