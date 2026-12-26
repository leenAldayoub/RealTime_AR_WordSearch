"""Synthetic videos with a known motion, so that the tracking can be measured.

A picture of the paper is moved with known homographies; the true corners of
the grid in every frame are the corners of the first frame moved the same way.
"""
import cv2
import numpy as np

from ar_wordsearch.grid import detect_grid

SIZE = (1280, 720)
BACKGROUND = (110, 140, 175)        # BGR, a wooden table


def base_frame(path):
    """The picture of the paper centered in a 1280x720 frame, and its corners."""
    image = cv2.imread(str(path))
    scale = min(SIZE[0] / image.shape[1], SIZE[1] / image.shape[0])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = np.full((SIZE[1], SIZE[0], 3), BACKGROUND, np.uint8)
    y, x = (SIZE[1] - image.shape[0]) // 2, (SIZE[0] - image.shape[1]) // 2
    frame[y:y + image.shape[0], x:x + image.shape[1]] = image
    grid = detect_grid(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    return frame, grid.corners


def homography(kind, t, n):
    """Where the base picture is at time t of n (3x3 matrix)."""
    cx, cy = SIZE[0] / 2, SIZE[1] / 2
    phase = 2 * np.pi * t / n
    H = np.eye(3)
    if kind == "slide":
        H[0, 2], H[1, 2] = 120 * np.sin(phase), 60 * np.sin(2 * phase)
    elif kind == "rotate":
        H[:2] = cv2.getRotationMatrix2D((cx, cy), 35 * np.sin(phase), 1.0)
    elif kind == "zoom":
        H[:2] = cv2.getRotationMatrix2D((cx, cy), 0, 1 - 0.3 * (1 - np.cos(phase)) / 2)
    elif kind == "tilt":
        H[2, 0] = 4e-4 * np.sin(phase)
        H[2, 1] = 2e-4 * np.sin(phase)
    elif kind == "jerk":                     # sudden moves, like a hand adjusting the paper
        rng = np.random.default_rng(t // 25)
        step = rng.uniform(-45, 45, 2)
        ease = min(1.0, (t % 25) / 3)                    # a quick move, then rest
        previous = np.random.default_rng(t // 25 - 1).uniform(-45, 45, 2) if t >= 25 else 0 * step
        H[0, 2], H[1, 2] = previous + (step - previous) * ease
    elif kind == "turn":                     # a full turn, to change the first corner
        H[:2] = cv2.getRotationMatrix2D((cx, cy), 360 * t / n, 1.0)
    elif kind != "static":
        raise ValueError(kind)
    return H


def render(base, H, rng, noise=3.0):
    frame = cv2.warpPerspective(base, H, SIZE, borderMode=cv2.BORDER_REPLICATE)
    if noise:
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame


def true_corners(corners, H):
    return cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float32),
                                    H).reshape(4, 2)


def hand_polygon(corners, fraction):
    """A skin-colored arm that covers `fraction` of the grid, from the bottom."""
    tl, tr, br, bl = corners
    f = np.sqrt(fraction)
    # the part of the grid that is hidden: a rectangle in grid coordinates
    # (width f * 1.0 would be too regular, so use f of the height and 1/2 width)
    w, h = min(1.0, 0.5 + f / 2), min(1.0, f * 2 * f / (0.5 + f / 2) / f) if f else 0
    h = fraction / w
    point = lambda u, v: tl + (tr - tl) * u + (bl - tl) * v          # noqa: E731
    top = 1 - h
    inner = [point(0.1, top), point(0.1 + w, top), point(0.1 + w, 1), point(0.1, 1)]
    arm = [point(0.1 + w * 0.2, 1), point(0.1 + w * 0.8, 1),
           point(0.1 + w * 1.0, 2.2), point(0.1 + w * 0.0, 2.2)]
    return np.int32(inner), np.int32(arm)


def draw_hand(frame, corners, fraction, rng):
    if fraction <= 0:
        return frame
    inner, arm = hand_polygon(corners, fraction)
    skin = np.array([125, 155, 210], np.float32)
    layer = np.zeros_like(frame)
    cv2.fillConvexPoly(layer, inner, (1, 1, 1))
    cv2.fillConvexPoly(layer, arm, (1, 1, 1))
    texture = rng.normal(0, 6, frame.shape)
    painted = np.clip(skin + texture, 0, 255).astype(np.uint8)
    return np.where(layer > 0, painted, frame)


def bend(frame, amount, corners):
    """Curl the paper a little (a hand holding it): the corners stay in place,
    the middle moves, so no single homography fits perfectly."""
    h, w = frame.shape[:2]
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((xs - x0) / (x1 - x0), 0, 1)
    v = np.clip((ys - y0) / (y1 - y0), 0, 1)
    shift_y = amount * np.sin(np.pi * u) * np.sin(np.pi * v) * (y1 - y0) / 100
    shift_x = 0.5 * amount * np.sin(np.pi * v) * np.sin(2 * np.pi * u) * (x1 - x0) / 100
    return cv2.remap(frame, xs + shift_x.astype(np.float32), ys + shift_y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def hand_mask(shape, corners, fraction):
    """Where the hand of draw_hand is (True), to check that no line is on it."""
    mask = np.zeros(shape[:2], np.uint8)
    if fraction > 0:
        inner, arm = hand_polygon(corners, fraction)
        cv2.fillConvexPoly(mask, inner, 255)
        cv2.fillConvexPoly(mask, arm, 255)
    return mask > 0
