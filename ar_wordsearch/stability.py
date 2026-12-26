"""T4: when is a frame good enough to read, and how to vote over time."""
import cv2
import numpy as np

from .grid import CELL

BLOCK = 16                  # every cell is compared as a BLOCK x BLOCK patch
OCCLUDED_BELOW = 0.6        # a cell whose correlation is lower is covered
SMALL = 64


def sharpness(small, corners):
    """Variance of the Laplacian inside the paper (low = motion blur)."""
    x0, y0 = np.maximum(corners.min(axis=0).astype(int), 0)
    x1, y1 = corners.max(axis=0).astype(int)
    crop = small[y0:max(y1, y0 + 8), x0:max(x1, x0 + 8)]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def corner_speed(previous, current):
    """How far the corners moved since the last frame, in grid sizes."""
    if previous is None:
        return 1.0
    side = np.linalg.norm(np.roll(current, -1, axis=0) - current, axis=1).mean()
    return float(np.linalg.norm(current - previous, axis=1).mean() / max(side, 1))


class Votes:
    """Sum of the letter scores of every cell over several frames."""

    def __init__(self, cells):
        self.total = np.zeros((cells, 26), np.float64)
        self.weight = np.zeros(cells)
        self.frames = 0

    def add(self, scores, usable):
        """scores: (cells, 26) of one frame; usable: cells that are visible."""
        usable = usable & (scores.max(axis=1) > 0)
        self.total[usable] += scores[usable]
        self.weight[usable] += 1
        self.frames += 1

    def scores(self):
        """Average score of every letter (0 for a cell that was never seen)."""
        weight = np.maximum(self.weight, 1)[:, None]
        return (self.total / weight).astype(np.float32)


def _normalize(patches):
    patches = patches.astype(np.float32)
    patches -= patches.mean(axis=1, keepdims=True)
    patches /= np.linalg.norm(patches, axis=1, keepdims=True) + 1e-6
    return patches


def _split(image, rows, cols):
    cells = image.reshape(rows, BLOCK, cols, BLOCK).transpose(0, 2, 1, 3)
    return _normalize(cells.reshape(rows * cols, BLOCK * BLOCK))


def blocks_from_warped(warped, rows, cols):
    """Reference picture of the grid (BLOCK pixels per cell), from the detection."""
    return cv2.resize(warped, (cols * BLOCK, rows * BLOCK),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def blocks_from_frame(small, H_ref_to_small, rows, cols):
    """The same picture, taken now from the frame with the tracked pose."""
    k = 2 * BLOCK / CELL
    M = np.diag([k, k, 1]) @ np.linalg.inv(H_ref_to_small)
    warped = cv2.warpPerspective(small, M, (cols * 2 * BLOCK, rows * 2 * BLOCK))
    return cv2.resize(warped, (cols * BLOCK, rows * BLOCK),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def occluded_cells(reference, current, rows, cols):
    """True for the cells that no longer look like they did (a hand, a pen).

    A paper that bends moves its letters by a few pixels, so every cell is
    compared with the reference at nine small shifts and the best one counts.
    """
    ref = _split(reference, rows, cols)
    best = np.full(rows * cols, -1.0, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(current, (dy, dx), axis=(0, 1))
            best = np.maximum(best, (ref * _split(shifted, rows, cols)).sum(axis=1))
    return best < OCCLUDED_BELOW


def fingerprint(warped):
    """Tiny version of the warped grid, used to find how the paper was turned."""
    small = cv2.resize(warped, (SMALL, SMALL), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def quarter_turns(reference, warped):
    """How many quarter turns separate the current warped grid from the one
    that was read (the first corner changes when the paper is rotated)."""
    current = fingerprint(warped)
    scores = [cv2.matchTemplate(np.ascontiguousarray(np.rot90(current, k)),
                                reference, cv2.TM_CCOEFF_NORMED)[0, 0]
              for k in range(4)]
    return int(np.argmax(scores)), float(max(scores))
