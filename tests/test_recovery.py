import numpy as np
import pytest

from ar_wordsearch.grid import CELL
from ar_wordsearch.pipeline import LOCK, READ, TRACK, Pipeline
from ar_wordsearch.reader import load_templates
from ar_wordsearch.search import load_words
from experiments.synthetic import BACKGROUND, base_frame, render

TRUTH = open("data/ground_truth_example2.txt").read().split()


@pytest.fixture(scope="module")
def bank():
    return load_templates()


@pytest.fixture(scope="module")
def scene():
    return base_frame("data/example_2.jpg")[0]


def test_paper_lost_and_found_again_while_it_was_being_read_again(scene, bank):
    """A drift is fixed (the reading starts again), the paper is lost before the
    new reading is finished, then it comes back: no crash, and the system reads again."""
    rng = np.random.default_rng(0)
    empty = np.full_like(scene, BACKGROUND)
    pipeline = Pipeline(load_words("words.txt"), bank)
    for _ in range(40):
        out = pipeline.process(render(scene, np.eye(3), rng))
    assert out.state == TRACK

    pipeline.tracker.ref_pts[:, 0] += 2 * CELL          # the tracker slides by two columns
    states = []
    for _ in range(60):                                  # the drift is fixed
        out = pipeline.process(render(scene, np.eye(3), rng))
        states.append(out.state)
        if out.state == READ:                            # lose the paper in the middle of READ
            break
    assert READ in states
    for _ in range(10):
        pipeline.process(empty)
    for _ in range(80):                                  # it comes back
        out = pipeline.process(render(scene, np.eye(3), rng))
    assert out.state == TRACK and out.reading.letters == TRUTH


def test_a_track_state_without_rotation_recovers_instead_of_crashing(scene, bank):
    rng = np.random.default_rng(1)
    pipeline = Pipeline(load_words("words.txt"), bank)
    for _ in range(40):
        pipeline.process(render(scene, np.eye(3), rng))
    pipeline.rotation = None                             # the state that crashed the live program
    for _ in range(80):
        out = pipeline.process(render(scene, np.eye(3), rng))
    assert out.state == TRACK and out.reading.letters == TRUTH
