import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import CELL
from ar_wordsearch.overlay import ARView, Overlay, PoseSmoother, project
from ar_wordsearch.pipeline import TRACK, Pipeline
from ar_wordsearch.reader import load_templates
from ar_wordsearch.search import load_words
from experiments.synthetic import (BACKGROUND, base_frame, draw_hand, hand_mask,
                                   render, true_corners)


@pytest.fixture(scope="module")
def bank():
    return load_templates()


@pytest.fixture(scope="module")
def scene():
    return base_frame("data/example_2.jpg")


def tinted(result, frame):
    return np.abs(result.astype(int) - frame.astype(int)).sum(axis=2) > 30


def cell_centers(true_corners_frame, tracked_corners, rows=12, cols=12):
    """True positions of the cell centers in the frame.

    The reference orientation is the one of the first detection, so the four
    true corners are turned until they match the tracked ones.
    """
    ref = np.float32([[0, 0], [cols * CELL, 0], [cols * CELL, rows * CELL], [0, rows * CELL]])
    errors = [np.linalg.norm(np.roll(true_corners_frame, -s, axis=0) - tracked_corners,
                             axis=1).mean() for s in range(4)]
    rolled = np.roll(true_corners_frame, -int(np.argmin(errors)), axis=0)
    to_frame = cv2.getPerspectiveTransform(ref, np.float32(rolled))

    def center(row, col):
        point = np.float32([[[(col + 0.5) * CELL, (row + 0.5) * CELL]]])
        return cv2.perspectiveTransform(point, to_frame)[0, 0]
    return center


def track(scene, bank, H=np.eye(3), hand=0.0, frames=70):
    base, corners = scene
    rng = np.random.default_rng(0)
    pipeline = Pipeline(load_words("words.txt"), bank)
    out = frame = None
    for t in range(frames):
        frame = render(base, H, rng)
        if hand and t >= 45:
            frame = draw_hand(frame, corners, hand, rng)
        out = pipeline.process(frame)
    assert out.state == TRACK
    return pipeline, out, frame


def found_cells(reading, cols):
    return {reading.original_cell(r, c, cols) for m in reading.matches.values()
            for match in m for r, c in match.cells}


@pytest.mark.parametrize("angle", [0, 90, 180])
def test_lines_are_on_the_letters_of_the_words(angle, scene, bank):
    base, corners = scene
    H = np.eye(3)
    H[:2] = cv2.getRotationMatrix2D((640, 360), angle, 1.0)
    pipeline, out, frame = track(scene, bank, H)
    overlay = Overlay()
    overlay.update(out.reading, 12, 12)
    result = overlay.draw(frame, out.H_ref_to_frame, out.occluded)
    mask = tinted(result, frame)

    cells = found_cells(out.reading, 12)
    free = [(r, c) for r in range(12) for c in range(12) if (r, c) not in cells]
    center = cell_centers(true_corners(corners, H), out.corners)
    on = [mask[int(y), int(x)] for r, c in cells for x, y in [center(r, c)]]
    off = [mask[int(y), int(x)] for r, c in free for x, y in [center(r, c)]]
    assert np.mean(on) > 0.95          # the cells of the words are colored
    assert np.mean(off) < 0.05         # the other cells are not


def test_lines_stop_at_the_hand(scene, bank):
    base, corners = scene
    pipeline, out, frame = track(scene, bank, hand=0.25, frames=90)
    overlay = Overlay()
    overlay.update(out.reading, 12, 12)
    hand = hand_mask(frame.shape, corners, 0.25)
    with_mask = tinted(overlay.draw(frame, out.H_ref_to_frame, out.occluded), frame)
    without = tinted(overlay.draw(frame, out.H_ref_to_frame, None), frame)
    assert (without & hand).sum() > 500                      # the problem exists
    assert (with_mask & hand).sum() < 0.1 * (without & hand).sum()   # and is solved


def test_canvas_is_redrawn_only_when_the_result_changes(scene, bank):
    pipeline, out, frame = track(scene, bank)
    overlay = Overlay()
    for _ in range(20):
        overlay.update(out.reading, 12, 12)
    assert overlay.redraws == 1
    overlay.update(None, 12, 12)
    assert overlay.redraws == 2


def test_smoother_removes_jitter_but_follows_a_move():
    ref = np.float32([[0, 0], [768, 0], [768, 768], [0, 768]])
    corners = np.float32([[400, 100], [800, 120], [790, 520], [390, 500]])
    smoother = PoseSmoother(ref)
    rng = np.random.default_rng(0)
    raw, smooth = [], []
    for _ in range(200):
        noisy = corners + rng.normal(0, 1.5, corners.shape)
        raw.append(noisy.copy())
        smooth.append(smoother.update(noisy).copy())
    assert np.std(np.diff(smooth[50:], axis=0)) < 0.7 * np.std(np.diff(raw[50:], axis=0))
    jumped = smoother.update(corners + 60)               # a fast move passes at once
    assert np.abs(jumped - (corners + 60)).max() < 15


def test_nothing_is_drawn_without_lines(scene, bank):
    pipeline, out, frame = track(scene, bank)
    empty = np.zeros((12 * CELL, 12 * CELL), np.uint8)
    canvas = np.zeros((12 * CELL, 12 * CELL, 3), np.uint8)
    assert np.array_equal(project(frame, canvas, empty, out.H_ref_to_frame), frame)


@pytest.mark.parametrize("gap", [0, 12])
def test_lines_are_right_after_the_paper_is_replaced(gap, scene, bank):
    """A 12x12 paper, then (after a gap or at once) a 10x10 paper: the lines of
    the second paper must be on its own words, not scaled like the first."""
    base2, _ = scene
    base1, corners1 = base_frame("data/example_1.png")
    empty = np.full_like(base2, BACKGROUND)
    rng = np.random.default_rng(0)
    pipeline = Pipeline(load_words("words.txt"), bank)
    ar = ARView()
    sequence = [base2] * 50 + [empty] * gap + [base1] * 70
    for picture in sequence:
        frame = render(picture, np.eye(3), rng)
        out = pipeline.process(frame)
        ref = pipeline.tracker.ref_corners if pipeline.tracker is not None else None
        result = ar.draw(frame, out, pipeline.rows, pipeline.cols, ref)
    assert (pipeline.rows, pipeline.cols) == (10, 10) and out.state == TRACK

    mask = tinted(result, frame)
    center = cell_centers(true_corners(corners1, np.eye(3)), out.corners, 10, 10)
    cells = found_cells(out.reading, 10)
    free = [(r, c) for r in range(10) for c in range(10) if (r, c) not in cells]
    on = [mask[int(y), int(x)] for r, c in cells for x, y in [center(r, c)]]
    off = [mask[int(y), int(x)] for r, c in free for x, y in [center(r, c)]]
    assert np.mean(on) > 0.95 and np.mean(off) < 0.05
