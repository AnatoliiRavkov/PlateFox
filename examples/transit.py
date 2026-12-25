"""Read photos with red Ukrainian transit plates too (experimental).

platefox models download ua-balanced
platefox models download ua-transit
python examples/transit.py car.jpg
"""
import argparse

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+")
    args = parser.parse_args(argv)
    with PlateRecognizer(model="ua-balanced", transit_plates=True, device="cpu") as reader:
        for photo in args.photos:
            for plate in reader.recognize(photo):
                print(photo, plate.text, "red transit" if plate.plate_type == "transit" else "ordinary")


if __name__ == "__main__":
    main()
