"""Generated words only. This does not measure field accuracy."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from platevision import PlateRecognizer
from training.train_cyrillic import FONTS


def main():
    """Measure exact words on a held-out font with two weights."""
    words = [
        "КИЇВ",
        "ЛЬВІВ",
        "МРІЯ",
        "ДНІПРО",
        "ОДЕСА",
        "УКРАЇНА",
        "ЧАЙКА",
        "МАЯК",
        "ЗОРЯ",
        "ЇЖАК",
        "СІЧ",
        "ЩАСТЯ",
    ]
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument(
        "--font", choices=["ibmplexsans", "ptsans"], default="ibmplexsans"
    )
    args = parser.parse_args()
    mixed = args.mixed
    path = Path("local/fonts") / (args.font + ".ttf")
    if sha256(path.read_bytes()).hexdigest() != FONTS[args.font]:
        raise ValueError("Unexpected font")
    if mixed:
        words = ["КИЇВ7", "ЛЬВІВ1", "МРІЯ5", "ДНІПРО2", "ОДЕСА3", "4УКРАЇНА", "ЧАЙКА8", "МАЯК6", "ЗОРЯ9", "ЇЖАК0", "СІЧ12", "ЩАСТЯ42"]
    exact = empty = recovered = 0
    weights = [400, 600] if args.font == "ibmplexsans" else [400]
    with PlateRecognizer(offline=True) as reader:
        for weight in weights:
            font = ImageFont.truetype(str(path), 90)
            if args.font == "ibmplexsans":
                font.set_variation_by_axes([weight, 95])
            for word in words:
                im = Image.new("RGB", (len(word) * 90 + 20, 110), "white")
                draw = ImageDraw.Draw(im)
                for i, letter in enumerate(word):
                    draw.text(
                        (55 + i * 90, 88), letter, fill="black", anchor="ms", font=font
                    )
                result = reader.recognize_ua_word(np.asarray(im), digits=mixed)
                empty += result is None
                exact += result is not None and result.text == word
                recovered += result is not None and word in result.alternatives
    print(
        "Synthetic words",
        exact,
        "of",
        len(words) * len(weights),
        "abstentions",
        empty,
        "in alternatives",
        recovered,
    )


if __name__ == "__main__":
    main()
