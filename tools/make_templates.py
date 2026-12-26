"""Generate the letter templates once (needs Pillow)
python -m tools.make_templates
Writes templates/<font>/<A-Z>.png
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.reader import LETTERS, TEMPLATES_DIR, normalize_glyph

FONTS = {
    "arial_bold": ["C:/Windows/Fonts/arialbd.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
    "verdana_bold": ["C:/Windows/Fonts/verdanab.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "tahoma_bold": ["C:/Windows/Fonts/tahomabd.ttf",
                    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"],
    "calibri_bold": ["C:/Windows/Fonts/calibrib.ttf",
                     "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf"],
    "trebuchet_bold": ["C:/Windows/Fonts/trebucbd.ttf"],
    "segoe_bold": ["C:/Windows/Fonts/segoeuib.ttf"],
    # fonts of another style: monospaced and serif (a new puzzle may use them)
    "consolas_bold": ["C:/Windows/Fonts/consolab.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"],
    "courier_bold": ["C:/Windows/Fonts/courbd.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"],
    "times_bold": ["C:/Windows/Fonts/timesbd.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
    "georgia_bold": ["C:/Windows/Fonts/georgiab.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
}


def render(font, letter, size=200):
    image = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(image).text((size // 2, size // 4), letter, fill=255, font=font)
    return normalize_glyph(np.array(image))


def serif_i(size=200):
    """Capital I with serifs, as in Verdana and Tahoma (drawn by hand)."""
    image = np.zeros((size * 2, size * 2), np.uint8)
    top, bottom, mid = size // 2, size // 2 + 140, size
    cv2.rectangle(image, (mid - 14, top), (mid + 14, bottom), 255, -1)
    cv2.rectangle(image, (mid - 45, top), (mid + 45, top + 24), 255, -1)
    cv2.rectangle(image, (mid - 45, bottom - 24), (mid + 45, bottom), 255, -1)
    return normalize_glyph(image)


def main():
    used = []
    for name, paths in FONTS.items():
        path = next((p for p in paths if Path(p).exists()), None)
        if path is None:
            continue
        font = ImageFont.truetype(path, 200)
        folder = TEMPLATES_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        for letter in LETTERS:
            cv2.imwrite(str(folder / f"{letter}.png"), render(font, letter))
        used.append(f"{name} ({Path(path).name})")
    # the same letters with a serifed I, for the fonts that draw it that way
    base = next(p for paths in FONTS.values() for p in paths if Path(p).exists())
    font = ImageFont.truetype(base, 200)
    folder = TEMPLATES_DIR / "serif_i"
    folder.mkdir(parents=True, exist_ok=True)
    for letter in LETTERS:
        glyph = serif_i() if letter == "I" else render(font, letter)
        cv2.imwrite(str(folder / f"{letter}.png"), glyph)
    used.append("serif_i (hand-drawn I)")
    print(f"{len(used)} fonts:", ", ".join(used))
    if len(used) < 4:
        print("WARNING: the project asks for at least 4 fonts")


if __name__ == "__main__":
    main()
