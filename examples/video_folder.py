"""Read every video in a folder, such as a dashcam card, into one CSV. Restarting skips finished files.

python examples/video_folder.py E:/DCIM plates.csv
"""
import argparse
import csv
from pathlib import Path

from platefox import PlateRecognizer

FIELDS = ["file", "text", "confidence", "start", "end", "readings"]
KINDS = {".mp4", ".mov", ".avi", ".mkv", ".ts"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--fps", type=float, default=3)
    parser.add_argument("--model", default="ua-dashcam")
    args = parser.parse_args(argv)
    finished = args.csv.with_suffix(".done")
    done = set(finished.read_text("utf8").splitlines()) if finished.exists() else set()
    videos = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in KINDS)
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        for path in videos:
            name = path.relative_to(args.folder).as_posix()
            if name in done:
                continue
            try:
                plates = reader.read_video(path, fps=args.fps)
            except (OSError, ValueError) as error:  # a clip cut off by a power loss should not stop the rest
                print(f"{name}: skipped, {type(error).__name__}")
                continue
            new = not args.csv.exists()
            with args.csv.open("a", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
                if new:
                    writer.writeheader()
                writer.writerows({"file": name, **p.to_dict()} for p in plates)
            with finished.open("a", encoding="utf8") as f:
                f.write(name + "\n")
            print(f"{name}: {len(plates)} plates")


if __name__ == "__main__":
    main()
