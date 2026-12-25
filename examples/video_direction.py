"""Tell whether each vehicle comes closer or drives away, by how the size of its plate changes.

python examples/video_direction.py gate.mp4
"""
import argparse
from collections import defaultdict

from platefox import PlateRecognizer


def direction(widths):
    """Compare the average plate width in the first and the last third of the track."""
    third = max(1, len(widths) // 3)
    first, last = sum(widths[:third]) / third, sum(widths[-third:]) / third
    return "approaching" if last > 1.15 * first else "leaving" if first > 1.15 * last else "unclear"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    widths, texts, seen = defaultdict(list), {}, {}
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        for frame in reader.iter_video(args.video, fps=5):
            for plate in frame.plates:
                widths[plate.track_id].append(plate.bbox[2] - plate.bbox[0])
                texts[plate.track_id] = plate.text
                seen.setdefault(plate.track_id, frame.time)
    for key, sizes in widths.items():
        if len(sizes) >= 3:
            print(f"{seen[key]:7.1f} s  {texts[key]}  {direction(sizes)}")


if __name__ == "__main__":
    main()
