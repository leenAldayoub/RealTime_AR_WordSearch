from ar_wordsearch.search import find_word, load_words


def test_words_file_upper_case_blank_lines_and_bom(tmp_path):
    path = tmp_path / "words.txt"
    path.write_bytes("\ufeffcamera\n\n  Pixel \r\nKERNEL\r\n".encode("utf-8"))
    assert load_words(path) == ["CAMERA", "PIXEL", "KERNEL"]


def test_a_word_longer_than_the_grid_is_simply_not_found():
    assert find_word(["ABC", "DEF", "GHI"], "ABCDEFGHI") == []
