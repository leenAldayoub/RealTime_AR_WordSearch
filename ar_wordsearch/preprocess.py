"""Grayscale, downscale, denoise and threshold."""
import cv2


def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def downscale(image, max_width=640):
    """Return (small_image, scale). Full coordinates = small / scale."""
    height, width = image.shape[:2]
    if width <= max_width:
        return image, 1.0
    scale = max_width / width
    size = (max_width, round(height * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def denoise(gray, method="gaussian"):
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(gray, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 7, 50, 50)
    raise ValueError(f"Unknown filter: {method}")


def binarize(gray, method="adaptive", offset=10):
    """Ink becomes white (255), paper black (0)."""
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 31, offset)
    if method == "otsu":
        flags = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        return cv2.threshold(gray, 0, 255, flags)[1]
    if method == "clahe":
        return binarize(equalize(gray), "adaptive", offset)
    if method == "bgnorm":
        return binarize(normalize_background(gray), "adaptive", offset)
    raise ValueError(f"Unknown threshold: {method}")


def equalize(gray):
    """CLAHE: local contrast equalization."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def normalize_background(gray):
    """Divide by a heavy blur of the image: removes shadows and gradients."""
    background = cv2.GaussianBlur(gray, (0, 0), max(gray.shape) / 20)
    return cv2.divide(gray, background, scale=200)
