"""T3: word search engine (8 directions, exact and tolerant)."""
from dataclasses import dataclass
from pathlib import Path

DIRECTIONS = {
    "E": (0, 1), "W": (0, -1), "S": (1, 0), "N": (-1, 0),
    "SE": (1, 1), "NW": (-1, -1), "NE": (-1, 1), "SW": (1, -1),
}


@dataclass(frozen=True)
class Match:
    word: str
    start: tuple          # (row, col) of the first letter
    direction: str        # a key of DIRECTIONS
    cells: tuple          # ((row, col), ...) from first to last letter
    doubtful: bool = False  # True if a low-confidence letter was substituted


def load_words(path):
    """One word per line, upper case, empty lines ignored."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return [line.strip().upper() for line in lines if line.strip()]


def find_word(letters, word, alternatives=None, max_subs=0):
    """All places where `word` is written in the grid.

    letters      list of strings, one per row ('?' for an unreadable cell)
    alternatives {(row, col): {letters}} other letters a doubtful cell may be
    max_subs     how many doubtful cells may be replaced (0 = exact search)

    A palindrome gives the same cells in both directions: it is kept once.
    """
    alternatives = alternatives or {}
    rows, cols = len(letters), len(letters[0])
    found, seen = [], set()

    for row in range(rows):
        for col in range(cols):
            for name, (dr, dc) in DIRECTIONS.items():
                end_r = row + dr * (len(word) - 1)
                end_c = col + dc * (len(word) - 1)
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue
                cells, subs = [], 0
                for i, wanted in enumerate(word):
                    r, c = row + dr * i, col + dc * i
                    cells.append((r, c))
                    if letters[r][c] == wanted:
                        continue
                    if wanted in alternatives.get((r, c), ()) and subs < max_subs:
                        subs += 1
                    else:
                        break
                else:
                    key = frozenset(cells)
                    if key not in seen:
                        seen.add(key)
                        found.append(Match(word, (row, col), name,
                                           tuple(cells), subs > 0))
    return found


def search_all(letters, words, alternatives=None, max_subs=2):
    """Exact search first; tolerant search only for the words not found.

    Returns {word: [Match, ...]}. A word that is missing gets an empty list
    (never claim a word does not exist when a doubtful reading could hide it:
    the caller can tell with Match.doubtful).
    """
    result = {}
    for word in words:
        matches = find_word(letters, word)
        if not matches and alternatives:
            matches = find_word(letters, word, alternatives, max_subs)
        result[word] = matches
    return result
