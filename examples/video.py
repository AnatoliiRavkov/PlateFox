"""List the plates of a video with times, and optionally write a marked copy.

python examples/video.py trip.mp4
python examples/video.py trip.mp4 --output marked.mp4 --start 60 --end 120
"""
import argparse

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--output", help="marked copy, without sound")
    parser.add_argument("--start", type=float, default=0, help="first second")
    parser.add_argument("--end", type=float, help="last second")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        for plate in reader.read_video(args.video, args.output, start=args.start, end=args.end):
            print(f"{plate.start:7.1f}-{plate.end:.1f} s  {plate.text}  {plate.confidence:.2f}")


if __name__ == "__main__":
    main()
