"""Find one plate in videos, also when a character or two was misread.

python examples/video_search.py AA1234BB monday.mp4 tuesday.mp4
"""
import argparse
from difflib import SequenceMatcher

from platefox import PlateRecognizer

LATIN = str.maketrans("АВСЕНІКМОРТХ", "ABCEHIKMOPTX")


def clean(text):
    """Uppercase Latin letters and digits only, so Cyrillic input works too."""
    return "".join(c for c in text.upper().translate(LATIN) if c.isalnum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plate")
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--similarity", type=float, default=.75, help="1 means an exact match")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    wanted = clean(args.plate)
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        for video in args.videos:
            for plate in reader.read_video(video, min_readings=1):
                score = SequenceMatcher(None, wanted, clean(plate.text), autojunk=False).ratio()
                if score >= args.similarity:
                    print(f"{video}  {plate.start:.1f} s  {plate.text}  {'exact' if score == 1 else 'similar'}")


if __name__ == "__main__":
    main()
