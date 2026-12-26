"""T5: draw the found words on the live frame, so they stay on the paper.

The lines are drawn once on a canvas that has the size of the rectified
grid. Every frame the canvas is moved to the frame with the homography
"warped grid -> frame" of the tracker, so the lines follow the paper.
"""
import cv2
import numpy as np

from .grid import CELL
from .solver import COLORS

ALPHA = 0.5                 # transparency of the lines


def build_canvas(reading, rows, cols):
    """Colored thick lines with round ends, in warped-grid coordinates."""
    shape = (rows * CELL, cols * CELL)
    canvas = np.zeros((*shape, 3), np.uint8)
    mask = np.zeros(shape, np.uint8)
    for color, matches in zip(COLORS * 3, reading.matches.values()):
        for match in matches:
            points = []
            for r, c in match.cells:
                r0, c0 = reading.original_cell(r, c, cols)
                points.append([(c0 + 0.5) * CELL, (r0 + 0.5) * CELL])
            points = np.int32(points)
            for layer, value in ((canvas, color), (mask, 255)):
                cv2.polylines(layer, [points], False, value, CELL // 2, cv2.LINE_AA)
                for point in (points[0], points[-1]):
                    cv2.circle(layer, tuple(int(v) for v in point), CELL // 4,
                               value, -1, cv2.LINE_AA)
    return canvas, mask


class Overlay:
    """Keeps the canvas and redraws it only when the result changes."""

    def __init__(self):
        self.reading = None
        self.canvas = self.mask = None
        self.redraws = 0

    def update(self, reading, rows, cols):
        if reading is not self.reading:
            self.reading = reading
            self.redraws += 1
            if reading is None:
                self.canvas = self.mask = None
            else:
                self.canvas, self.mask = build_canvas(reading, rows, cols)
        return self.canvas is not None

    def draw(self, frame, H_ref_to_frame, covered=None):
        """The frame with the lines on it (covered cells stay free)."""
        return project(frame, self.canvas, self.mask, H_ref_to_frame, covered)


def project(frame, canvas, mask, H_ref_to_frame, covered=None):
    """Blend the canvas on the frame with the pose of the paper.

    Color and mask are moved together in one warp and only the part of the
    frame that the grid covers is blended, which keeps it fast. `covered`
    (rows x cols, True = a hand or a pen is there) stops the lines on those cells.
    """
    if covered is not None and covered.any():
        rows, cols = covered.shape
        free = cv2.resize((~covered).astype(np.uint8), (cols * CELL, rows * CELL),
                          interpolation=cv2.INTER_NEAREST)
        mask = mask * free
    layer = np.dstack([canvas, mask])
    height, width = frame.shape[:2]
    corners = cv2.perspectiveTransform(
        np.float32([[0, 0], [layer.shape[1], 0], [layer.shape[1], layer.shape[0]],
                    [0, layer.shape[0]]]).reshape(-1, 1, 2), H_ref_to_frame).reshape(-1, 2)
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 2, 0)
    x1 = min(int(np.ceil(corners[:, 0].max())) + 2, width)
    y1 = min(int(np.ceil(corners[:, 1].max())) + 2, height)
    if x1 <= x0 or y1 <= y0:
        return frame
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped = cv2.warpPerspective(layer, shift @ H_ref_to_frame, (x1 - x0, y1 - y0))
    out = frame.copy()
    region = out[y0:y1, x0:x1]                       # a view: edits go to `out`
    blended = cv2.addWeighted(region, 1 - ALPHA, warped[..., :3], ALPHA, 0)
    cv2.copyTo(blended, warped[..., 3], region)      # only under the lines
    return out


class PoseSmoother:
    """Removes the jitter of the corners without making a fast move lag."""

    def __init__(self, ref_corners, min_alpha=0.35, jump=8.0):
        self.ref = np.float32(ref_corners)
        self.min_alpha, self.jump = min_alpha, jump
        self.last = None

    def reset(self):
        self.last = None

    def update(self, corners):
        """Smoothed corners: small moves are averaged, big moves pass at once."""
        corners = np.float32(corners)
        if self.last is None:
            self.last = corners
        else:
            move = float(np.linalg.norm(corners - self.last, axis=1).mean())
            alpha = min(1.0, self.min_alpha + (1 - self.min_alpha) * move / self.jump)
            self.last = alpha * corners + (1 - alpha) * self.last
        return self.last

    def homography(self, corners):
        """Warped grid -> frame, from the smoothed corners."""
        return cv2.getPerspectiveTransform(self.ref, self.update(corners))


class ARView:
    """Draws the lines of the current paper on the live frame.

    It keeps the canvas and the smoother of the paper that is being followed.
    When the paper is lost or replaced by a grid of another size, both are made
    again: a smoother (and a canvas) of the old paper would put the lines at
    the wrong place on the new one.
    """

    def __init__(self):
        self.overlay = Overlay()
        self.smoother = None

    def reset(self):
        self.overlay = Overlay()
        self.smoother = None

    def draw(self, frame, out, rows, cols, ref_corners):
        if out.H_ref_to_frame is None or out.reading is None:
            self.overlay.update(None, rows, cols)
            self.smoother = None
            return frame
        if self.smoother is None or not np.array_equal(self.smoother.ref, ref_corners):
            self.smoother = PoseSmoother(ref_corners)       # a new paper or a new size
        self.overlay.update(out.reading, rows, cols)
        pose = self.smoother.homography(out.corners)
        return self.overlay.draw(frame, pose, out.occluded)


def status_bar(frame, reading, words, state="", fps=0.0):
    """A bar under the frame: found words in the color of their line, missing
    words in grey, then the state and the FPS."""
    height = max(frame.shape[0] // 14, 34)
    scale = height / 48
    font = cv2.FONT_HERSHEY_SIMPLEX
    bar = np.full((height, frame.shape[1], 3), (60, 40, 25), np.uint8)
    matches = reading.matches if reading is not None else {}
    found = sum(bool(matches.get(w)) for w in words)
    x = 10
    hints = {"SEARCH": "SHOW THE WHOLE BLACK FRAME", "LOCK": "HOLD STEADY",
             "READ": "READING...", "LOST": "PAPER LOST"}
    for text in (f"{state}  {fps:.0f} FPS",
                 f"FOUND {found}/{len(words)}" if reading is not None
                 else hints.get(state, "READING...")):
        cv2.putText(bar, text, (x, int(height * 0.68)), font, scale * 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        x += cv2.getTextSize(text, font, scale * 0.9, 2)[0][0] + 28
    labels = []
    for color, word in zip(COLORS * 3, words):
        hit = matches.get(word)
        labels.append((word + (" ?" if hit and hit[0].doubtful else ""), color, bool(hit)))
    chip = scale * 0.75
    while chip > 0.3:                 # shrink the words until they all fit
        need = sum(cv2.getTextSize(t, font, chip, 2)[0][0] + 22 for t, _, _ in labels)
        if x + need < frame.shape[1]:
            break
        chip -= 0.05
    for label, color, hit in labels:
        (w, _), _ = cv2.getTextSize(label, font, chip, 2)
        shade = color if hit else (150, 150, 150)
        cv2.rectangle(bar, (x - 5, int(height * 0.18)), (x + w + 5, int(height * 0.82)),
                      shade, -1 if hit else 2)
        cv2.putText(bar, label, (x, int(height * 0.68)), font, chip,
                    (255, 255, 255), 2, cv2.LINE_AA)
        x += w + 22
    return np.vstack([frame, bar])
