import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import detect_grid, order_corners


@pytest.mark.parametrize("name,size", [("example_1.png", 10), ("example_2.jpg", 12)])
def test_examples(name, size):
    grid = detect_grid(cv2.imread(f"data/{name}", cv2.IMREAD_GRAYSCALE))
    assert grid is not None
    assert (grid.rows, grid.cols) == (size, size)
    assert len(grid.neighbors(0, 0)) == 3 and len(grid.neighbors(5, 5)) == 8


def test_blank_page_is_rejected():
    assert detect_grid(np.full((720, 1280), 230, np.uint8)) is None


def test_corner_order():
    ordered = order_corners([[10, 10], [0, 0], [0, 10], [10, 0]])
    assert ordered.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]