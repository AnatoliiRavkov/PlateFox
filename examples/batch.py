"""Read several photos with one model.

python examples/batch.py one.jpg two.jpg
"""
import argparse

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    with PlateRecognizer(model=args.model, device="cpu") as reader:
        # Eight at a time, so a long list does not fill the memory.
        for i in range(0, len(args.photos), 8):
            part = args.photos[i:i + 8]
            for photo, plates in zip(part, reader.recognize_batch(part), strict=True):
                print(photo, *[plate.text for plate in plates])


if __name__ == "__main__":
    main()
