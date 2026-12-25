"""Print plates from a USB camera. Needs platefox[opencv].

python examples/webcam.py --camera 0
"""
import argparse

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        for plate in reader.stream(args.camera, fps=5, min_confirmations=2):
            print(plate.text, f"{plate.confidence:.2f}", flush=True)


if __name__ == "__main__":
    main()
