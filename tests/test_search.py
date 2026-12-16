from ar_wordsearch.search import find_word, search_all

GRID = ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
        "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION",
         "MATRIX", "EDGE", "ROBOT"]
EXPECTED = {
    "CAMERA": ((4, 0), "E"), "PIXEL": ((5, 0), "S"), "KERNEL": ((0, 4), "SE"),
    "FILTER": ((9, 1), "NE"), "CORNER": ((9, 9), "W"), "VISION": ((8, 7), "N"),
    "MATRIX": ((3, 6), "SW"), "EDGE": ((3, 3), "NW"),
}


def test_example_1():
    result = search_all(GRID, WORDS)
    for word, (start, direction) in EXPECTED.items():
        assert len(result[word]) == 1
        assert (result[word][0].start, result[word][0].direction) == (start, direction)
    assert result["ROBOT"] == []


def test_palindrome_found_once():
    assert len(find_word(["LEVEL", "ABCDE"], "LEVEL")) == 1


def test_repeated_word_found_twice():
    assert len(find_word(["CAT", "XXX", "CAT"], "CAT")) == 2


def test_crossing_words_share_a_cell():
    grid = ["CAT", "OXX", "WXX"]
    assert find_word(grid, "CAT") and find_word(grid, "COW")


def test_tolerant_search_marks_doubt():
    grid = ["CAMERQ" + "X" * 4] + ["X" * 10] * 9      # last A of CAMERA misread
    assert search_all(grid, ["CAMERA"])["CAMERA"] == []
    tolerant = search_all(grid, ["CAMERA"], {(0, 5): {"A", "Q"}})["CAMERA"]
    assert len(tolerant) == 1 and tolerant[0].doubtful


def test_tolerant_search_does_not_invent_words():
    grid = ["ZZZZZZ"] * 6
    assert search_all(grid, ["CAMERA"], {(0, 0): {"C"}})["CAMERA"] == []
