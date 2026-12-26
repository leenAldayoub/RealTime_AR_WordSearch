import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import (GLYPH, LETTERS, classify, glyph_features,
                                  load_templates, vectorize)
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import solve

TRUTH = {"example_1.png": "data/ground_truth.txt",
         "example_2.jpg": "data/ground_truth_example2.txt"}


@pytest.fixture(scope="module")
def bank():
    return load_templates()


def test_at_least_four_fonts(bank):
    assert len(bank.fonts) >= 4
    assert bank.vectors.shape == (26 * bank.per_letter, GLYPH * GLYPH)


def test_ncc_matches_opencv(bank):
    """The dot product of normalized vectors is TM_CCOEFF_NORMED."""
    a = cv2.imread("templates/arial_bold/B.png", 0)
    b = cv2.imread("templates/verdana_bold/D.png", 0)
    ours = float(vectorize([a])[0] @ vectorize([b])[0])
    reference = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
    assert ours == pytest.approx(reference, abs=1e-3)


def test_templates_read_themselves(bank):
    glyphs = [cv2.imread(f"templates/arial_bold/{ch}.png", 0) for ch in LETTERS]
    assert "".join(classify(glyphs, bank).letters) == LETTERS


def test_holes():
    assert glyph_features(cv2.imread("templates/arial_bold/B.png", 0))[0] == 2
    assert glyph_features(cv2.imread("templates/arial_bold/O.png", 0))[0] == 1
    assert glyph_features(cv2.imread("templates/arial_bold/L.png", 0))[0] == 0


@pytest.mark.parametrize("name", list(TRUTH))
def test_examples_are_read_exactly(name, bank):
    grid = detect_grid(cv2.imread(f"data/{name}", cv2.IMREAD_GRAYSCALE))
    reading = solve(grid.warped, grid.rows, grid.cols, load_words("words.txt"), bank)
    truth = open(TRUTH[name]).read().split()
    assert reading.rotation == 0
    assert reading.letters == truth
    assert reading.exact_found == 8
    assert reading.matches["ROBOT"] == []


@pytest.mark.parametrize("k", [1, 2, 3])
def test_orientation_is_found_by_the_search(k, bank):
    grid = detect_grid(cv2.imread("data/example_1.png", cv2.IMREAD_GRAYSCALE))
    turned = np.ascontiguousarray(np.rot90(grid.warped, k))
    reading = solve(turned, grid.rows, grid.cols, load_words("words.txt"), bank)
    assert reading.letters == open("data/ground_truth.txt").read().split()
    assert reading.rotation == (4 - k) % 4
