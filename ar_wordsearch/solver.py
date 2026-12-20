"""T3: orientation, word search and tolerant search on top of the reader."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .grid import CELL
from .reader import (LETTERS, TemplateBank, classify, extract_glyphs,
                     load_templates)
from .search import search_all

DOUBT_CONF = 0.80      # a cell is doubtful if its best score is below this
DOUBT_MARGIN = 0.05    # ... or the second candidate is this close


@dataclass
class Reading:
    rotation: int                 # quarter turns applied to the warped grid
    letters: list                 # list of strings, in the oriented grid
    conf: np.ndarray              # best score of each cell (oriented grid)
    top3: list                    # [row][col] -> [(letter, score), ...]
    origin: np.ndarray            # [row, col] -> flat cell index in the warped grid
    matches: dict = field(default_factory=dict)   # word -> [Match]
    doubtful: set = field(default_factory=set)
    exact_found: int = 0

    @property
    def rows(self):
        return len(self.letters)

    @property
    def cols(self):
        return len(self.letters[0])

    def original_cell(self, row, col, grid_cols):
        """Cell of the (unrotated) warped grid for a cell of the oriented grid."""
        return divmod(int(self.origin[row, col]), grid_cols)


def _oriented(results, glyphs, rows, cols, k, bank):
    """Letters of the grid after k quarter turns (glyphs are turned too)."""
    turned = [None if g is None else np.rot90(g, k) for g in glyphs]
    res = classify(turned, bank)
    index = np.rot90(np.arange(rows * cols).reshape(rows, cols), k)
    letters = ["".join(res.letters[i] for i in line) for line in index]
    conf = np.array([[res.conf[i] for i in line] for line in index])
    top3 = [[res.top3[i] for i in line] for line in index]
    return letters, conf, top3, index


def reading_from_scores(scores, rows, cols, k, words, max_subs=2):
    """A Reading from per-cell letter scores (cells in warped order, already
    computed with the glyphs turned k quarter turns). Used by the voting."""
    letters_all = np.array(list(LETTERS))
    index = np.rot90(np.arange(rows * cols).reshape(rows, cols), k)
    letters, conf, top3 = [], [], []
    for line in index:
        chars, confs, tops = [], [], []
        for i in line:
            if scores[i].max() <= 0:
                chars.append("?")
                confs.append(0.0)
                tops.append([])
                continue
            order = np.argsort(scores[i])[::-1][:3]
            tops.append([(str(letters_all[j]), float(scores[i][j])) for j in order])
            chars.append(tops[-1][0][0])
            confs.append(tops[-1][0][1])
        letters.append("".join(chars))
        conf.append(confs)
        top3.append(tops)
    conf = np.array(conf)
    found = sum(bool(m) for m in search_all(letters, words).values())
    alternatives = doubtful_cells(conf, top3)
    matches = search_all(letters, words, alternatives, max_subs)
    return Reading(k, letters, conf, top3, index, matches, set(alternatives), found)


def doubtful_cells(conf, top3):
    """Cells whose reading is uncertain, with the letters they could be."""
    alternatives = {}
    for r, line in enumerate(top3):
        for c, candidates in enumerate(line):
            if len(candidates) < 2:
                continue
            weak = conf[r, c] < DOUBT_CONF
            close = candidates[0][1] - candidates[1][1] < DOUBT_MARGIN
            if weak or close:
                alternatives[(r, c)] = {letter for letter, _ in candidates}
    return alternatives


def solve(warped, rows, cols, words, bank=None, denoise_method="gaussian",
          threshold="adaptive", max_subs=2):
    """Read the grid in the best orientation and search the words.

    The orientation is the one where the search finds the most words
    (confidence alone is not enough: N, S, Z, H, O, X look the same upside down).
    """
    bank = bank or load_templates()
    glyphs = extract_glyphs(warped, rows, cols, denoise_method, threshold)

    best = None
    for k in range(4):
        letters, conf, top3, index = _oriented(None, glyphs, rows, cols, k, bank)
        found = sum(bool(m) for m in search_all(letters, words).values())
        key = (found, float(conf.mean()))
        if best is None or key > best[0]:
            best = (key, k, letters, conf, top3, index)

    (found, _), k, letters, conf, top3, index = best
    alternatives = doubtful_cells(conf, top3)
    matches = search_all(letters, words, alternatives, max_subs)
    return Reading(k, letters, conf, top3, index, matches, set(alternatives), found)


COLORS = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241),
          (182, 89, 155), (156, 188, 26), (180, 105, 255), (34, 126, 230),
          (141, 140, 127), (0, 128, 128)]


def draw_words(warped, reading):
    """The oriented grid with a colored line on every word that was found."""
    image = np.ascontiguousarray(np.rot90(warped, reading.rotation))
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = image.copy()
    for color, matches in zip(COLORS * 3, reading.matches.values()):
        for match in matches:
            points = np.int32([[(c + 0.5) * CELL, (r + 0.5) * CELL]
                               for r, c in match.cells])
            cv2.polylines(overlay, [points], False, color, CELL // 2,
                          cv2.LINE_AA)
            for point in (points[0], points[-1]):
                cv2.circle(overlay, tuple(int(v) for v in point), CELL // 4,
                           color, -1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.45, image, 0.55, 0)
