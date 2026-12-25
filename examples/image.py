"""Read one photo.

python examples/image.py car.jpg --marked marked.jpg
"""
import argparse

from PIL import Image

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo")
    parser.add_argument("--marked", help="save a copy with boxes and texts")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    with PlateRecognizer(model=args.model, device="cpu") as reader:
        plates = reader.recognize(args.photo)
        for plate in plates:
            print(plate.text, f"{plate.confidence:.2f}", plate.bbox)
        if args.marked:
            Image.fromarray(reader.annotate(args.photo, plates)[:, :, ::-1]).save(args.marked)


if __name__ == "__main__":
    main()
