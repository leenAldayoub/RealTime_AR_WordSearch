"""T3: read the letter of every cell with template matching."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .grid import CELL
from .preprocess import binarize, denoise

GLYPH = 32                       # every letter is normalized to GLYPH x GLYPH
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
# The hole and ratio features did not help on our snapshots (see results/notes.md),
# so their weights are 0. Set them to 0.12 / 0.04 / 0.15 to switch them on.
THRESHOLD_OFFSET = 8             # how much darker than its surroundings a pixel must be to be ink
BLURS = (0.0, 1.0, 1.6)         # a far or out-of-focus letter is blurred: so are its templates
HOLE_EXTRA = 0.0                 # score lost for each hole the template lacks
HOLE_MISSING = 0.0               # blur closes holes, so a missing one costs less
ASPECT_WEIGHT = 0.0              # score lost for a wrong width/height ratio


# ----------------------------------------------------------------- glyphs
def normalize_glyph(mask):
    """Crop a letter mask (white on black) and fit it in GLYPH x GLYPH.

    The ratio width/height is kept, so I stays thin and W stays wide.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = (GLYPH - 6) / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    inter = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    crop = cv2.resize(crop, size, interpolation=inter)
    canvas = np.zeros((GLYPH, GLYPH), np.uint8)
    y0, x0 = (GLYPH - size[1]) // 2, (GLYPH - size[0]) // 2
    canvas[y0:y0 + size[1], x0:x0 + size[0]] = crop
    return cv2.GaussianBlur(canvas, (3, 3), 0)


def glyph_features(glyph):
    """(number of holes, width/height ratio) of a normalized glyph."""
    binary = (glyph > 100).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None:
        for contour, info in zip(contours, hierarchy[0]):
            if info[3] != -1 and cv2.contourArea(contour) >= 4:
                holes += 1
    ys, xs = np.nonzero(binary)
    ratio = (np.ptp(xs) + 1) / (np.ptp(ys) + 1)
    return holes, ratio


def extract_glyphs(warped, rows, cols, denoise_method="gaussian",
                   threshold="adaptive"):
    """Normalized glyph of every cell (row by row); None if a cell is empty.

    The components are found once on the whole grid and given to the cell that
    holds their center. This keeps working when a row is a little shifted
    (curved paper, lens distortion), which a fixed crop per cell does not.
    """
    binary = binarize(denoise(warped, denoise_method), threshold, THRESHOLD_OFFSET)
    height, width = binary.shape
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary)

    buckets = {}
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        on_border = x == 0 or y == 0 or x + w == width or y + h == height
        too_big = w > 0.8 * CELL or h > 0.9 * CELL
        frame_line = on_border and min(w, h) <= 0.15 * CELL
        if area < 12 or too_big or frame_line:
            continue
        r, c = int(centers[i][1] // CELL), int(centers[i][0] // CELL)
        if 0 <= r < rows and 0 <= c < cols:
            buckets.setdefault((r, c), []).append(i)

    glyphs = []
    for r in range(rows):
        for c in range(cols):
            ids = buckets.get((r, c))
            if not ids:
                glyphs.append(None)
                continue
            biggest = max(stats[i][cv2.CC_STAT_AREA] for i in ids)
            ids = [i for i in ids                      # also keeps broken strokes
                   if stats[i][cv2.CC_STAT_AREA] >= 0.15 * biggest]
            x0 = min(stats[i][0] for i in ids)
            y0 = min(stats[i][1] for i in ids)
            x1 = max(stats[i][0] + stats[i][2] for i in ids)
            y1 = max(stats[i][1] + stats[i][3] for i in ids)
            mask = np.isin(labels[y0:y1, x0:x1], ids).astype(np.uint8) * 255
            glyphs.append(normalize_glyph(mask))
    return glyphs


# ------------------------------------------------------------- templates
def vectorize(glyphs):
    """Zero-mean, unit-length vectors: a dot product is then the NCC score."""
    v = np.asarray(glyphs, np.float32).reshape(len(glyphs), -1)
    v -= v.mean(axis=1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    return v


@dataclass
class TemplateBank:
    vectors: np.ndarray    # (26 * per_letter, GLYPH*GLYPH), ordered letter by letter
    holes: np.ndarray
    ratios: np.ndarray
    fonts: list
    per_letter: int = 0    # templates of one letter: every font, sharp and blurred


def load_templates(folder=TEMPLATES_DIR):
    fonts = [d for d in sorted(Path(folder).iterdir())
             if d.is_dir() and all((d / f"{ch}.png").exists() for ch in LETTERS)]
    if not fonts:
        raise RuntimeError(f"No templates in {folder}: run tools/make_templates.py")
    glyphs, holes, ratios = [], [], []
    for ch in LETTERS:
        for font in fonts:
            sharp = cv2.imread(str(font / f"{ch}.png"), cv2.IMREAD_GRAYSCALE)
            for sigma in BLURS:
                glyph = sharp if sigma == 0 else cv2.GaussianBlur(sharp, (0, 0), sigma)
                h, ratio = glyph_features(sharp)       # features of the sharp letter
                glyphs.append(glyph)
                holes.append(h)
                ratios.append(ratio)
    return TemplateBank(vectorize(glyphs), np.array(holes), np.array(ratios),
                        [f.name for f in fonts], len(fonts) * len(BLURS))


# ---------------------------------------------------------- recognition
@dataclass
class CellResults:
    letters: list          # best letter per cell ('?' if the cell is empty)
    conf: np.ndarray       # score of the best letter
    top3: list             # per cell: [(letter, score), (letter, score), ...]
    scores: np.ndarray = None   # (cells, 26) score of every letter; 0 if empty


def classify(glyphs, bank):
    """Match every glyph with every template (normalized cross-correlation)."""
    n, variants = len(glyphs), bank.per_letter
    valid = [i for i, g in enumerate(glyphs) if g is not None]
    letters, conf, top3 = ["?"] * n, np.zeros(n), [[] for _ in range(n)]
    all_scores = np.zeros((n, len(LETTERS)), np.float32)
    if not valid:
        return CellResults(letters, conf, top3, all_scores)

    stack = [glyphs[i] for i in valid]
    scores = vectorize(stack) @ bank.vectors.T
    features = [glyph_features(g) for g in stack]
    holes = np.array([f[0] for f in features])[:, None]
    ratios = np.array([f[1] for f in features])[:, None]
    diff = holes - bank.holes[None]
    scores -= HOLE_EXTRA * np.maximum(diff, 0) + HOLE_MISSING * np.maximum(-diff, 0)
    scores -= ASPECT_WEIGHT * np.minimum(np.abs(np.log(ratios / bank.ratios[None])), 1)

    per_letter = scores.reshape(len(valid), len(LETTERS), variants).max(axis=2)
    for row, i in enumerate(valid):
        all_scores[i] = per_letter[row]
        order = np.argsort(per_letter[row])[::-1][:3]
        top3[i] = [(LETTERS[j], float(per_letter[row, j])) for j in order]
        letters[i], conf[i] = top3[i][0]
    return CellResults(letters, conf, top3, all_scores)
