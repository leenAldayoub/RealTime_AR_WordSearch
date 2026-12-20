import cv2
import numpy as np
import pytest

from ar_wordsearch.pipeline import LOCK, LOST, READ, SEARCH, TRACK, Pipeline
from ar_wordsearch.reader import load_templates
from ar_wordsearch.search import load_words
from ar_wordsearch.tracker import turn_matrix
from experiments.synthetic import (BACKGROUND, base_frame, draw_hand, homography,
                                   render, true_corners)

TRUTH_2 = open("data/ground_truth_example2.txt").read().split()
TRUTH_1 = open("data/ground_truth.txt").read().split()


@pytest.fixture(scope="module")
def bank():
    return load_templates()


@pytest.fixture(scope="module")
def scene():
    return base_frame("data/example_2.jpg")


def run(pipeline, frames):
    out = None
    for frame in frames:
        out = pipeline.process(frame)
    return out


def test_turn_matrix_matches_rot90():
    """The matrix moves the center of every pixel to where rot90 puts it."""
    rows, cols = 3, 4
    image = np.arange(rows * cols).reshape(rows, cols)
    for k in range(4):
        turned = np.rot90(image, k)
        matrix = turn_matrix(k, cols, rows)
        for r in range(rows):
            for c in range(cols):
                x, y, w = matrix @ np.array([c + 0.5, r + 0.5, 1.0])
                new_r, new_c = np.argwhere(turned == image[r, c])[0]
                assert (x / w, y / w) == pytest.approx((new_c + 0.5, new_r + 0.5))


def test_static_scene_reads_and_tracks(scene, bank):
    base, corners = scene
    rng = np.random.default_rng(0)
    pipeline = Pipeline(load_words("words.txt"), bank)
    out = run(pipeline, [render(base, np.eye(3), rng) for _ in range(100)])
    assert out.state == TRACK
    assert out.reading.letters == TRUTH_2
    assert out.reading.exact_found == 8
    assert pipeline.detection_ratio <= 0.2          # the rule of T4
    assert pipeline.searches == 1                   # searched once only
    assert np.linalg.norm(out.corners - corners, axis=1).max() < 2


@pytest.mark.parametrize("kind", ["slide", "rotate", "zoom", "tilt"])
def test_moving_paper_is_followed(kind, scene, bank):
    base, corners = scene
    rng = np.random.default_rng(1)
    pipeline = Pipeline(load_words("words.txt"), bank)
    errors, states = [], []
    for t in range(120):
        H = homography(kind, t, 120)
        out = pipeline.process(render(base, H, rng))
        states.append(out.state)
        if out.corners is not None:
            errors.append(np.linalg.norm(out.corners - true_corners(corners, H), axis=1).mean())
    assert LOST not in states[10:]
    assert states[-1] == TRACK
    assert pipeline.detection_ratio <= 0.2
    assert np.mean(errors) < 4


@pytest.mark.parametrize("fraction", [0.1, 0.25])
def test_hand_over_the_paper(fraction, scene, bank):
    base, corners = scene
    rng = np.random.default_rng(2)
    pipeline = Pipeline(load_words("words.txt"), bank)
    states = []
    for t in range(120):
        frame = render(base, np.eye(3), rng)
        if t >= 60:
            frame = draw_hand(frame, corners, fraction, rng)
        out = pipeline.process(frame)
        states.append(out.state)
    assert all(s == TRACK for s in states[60:])           # tracking goes on
    assert out.reading.exact_found == 8
    assert abs(out.occluded.mean() - fraction) < 0.1      # the covered cells are found


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_rotated_paper_is_read_in_the_right_orientation(angle, scene, bank):
    base, _ = scene
    H = np.eye(3)
    H[:2] = cv2.getRotationMatrix2D((640, 360), angle, 1.0)
    rng = np.random.default_rng(3)
    pipeline = Pipeline(load_words("words.txt"), bank)
    out = run(pipeline, [render(base, H, rng) for _ in range(40)])
    assert out.state == TRACK and out.reading.letters == TRUTH_2


def test_no_grid_stays_in_search(scene, bank):
    empty = np.full_like(scene[0], BACKGROUND)
    pipeline = Pipeline(load_words("words.txt"), bank)
    out = run(pipeline, [empty] * 20)
    assert out.state == SEARCH and out.reading is None


def test_same_paper_is_recognized_after_it_was_lost(scene, bank):
    base, _ = scene
    empty = np.full_like(base, BACKGROUND)
    rng = np.random.default_rng(4)
    pipeline = Pipeline(load_words("words.txt"), bank)
    run(pipeline, [render(base, np.eye(3), rng) for _ in range(40)])
    searches = pipeline.searches
    states = []
    for frame in [empty] * 10 + [render(base, np.eye(3), rng)] * 5:
        states.append(pipeline.process(frame).state)
    assert LOST in states and states[-1] == TRACK
    assert pipeline.searches == searches                  # no new reading was needed


def test_a_replaced_paper_is_read_again(scene, bank):
    base2, _ = scene
    base1, _ = base_frame("data/example_1.png")
    rng = np.random.default_rng(5)
    pipeline = Pipeline(load_words("words.txt"), bank)
    out = run(pipeline, [render(base2, np.eye(3), rng) for _ in range(40)]
              + [render(base1, np.eye(3), rng) for _ in range(60)])
    assert out.state == TRACK and out.reading.letters == TRUTH_1
