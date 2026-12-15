import numpy as np

from ar_wordsearch.preprocess import binarize, downscale
from ar_wordsearch.video import VideoSource


def test_downscale():
    small, scale = downscale(np.zeros((720, 1280), np.uint8))
    assert small.shape == (360, 640)
    assert scale == 0.5


def test_binarize_ink_is_white():
    image = np.full((100, 100), 255, np.uint8)
    image[45:55, 45:55] = 0
    for method in ("otsu", "adaptive"):
        result = binarize(image, method)
        assert result[50, 50] == 255 and result[5, 5] == 0


def test_image_source():
    source = VideoSource("data/example_1.png")
    assert source.read() is not None
    source.release()