"""Go through a video frame by frame and use your own logic. Here: the busiest moment.

python examples/video_frames.py trip.mp4
"""
import argparse

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--fps", type=float, default=5, help="frames to read per second of video")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    most, moment = 0, 0.0
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        for frame in reader.iter_video(args.video, fps=args.fps):
            # frame.image is a BGR array, frame.plates are the plates on it with a stable track_id.
            for plate in frame.plates:
                print(f"{frame.time:7.2f} s  #{plate.track_id}  {plate.text}  {plate.bbox}")
            if len(frame.plates) > most:
                most, moment = len(frame.plates), frame.time
    print(f"Most plates at once: {most}, at {moment:.1f} s")


if __name__ == "__main__":
    main()
