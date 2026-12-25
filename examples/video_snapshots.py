"""Save a photo of every vehicle: the full frame and an enlarged plate, plus an HTML page to look through.

python examples/video_snapshots.py trip.mp4 snapshots
"""
import argparse
from html import escape
from pathlib import Path

from PIL import Image

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    args.folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        plates = reader.read_video(args.video)
        for i, plate in enumerate(plates):
            crop = Image.fromarray(plate.crop[:, :, ::-1])
            crop.resize((400, max(1, 400 * crop.height // crop.width))).save(args.folder / f"{i:04d}-plate.jpg")
            # Decode only the best moment again instead of keeping every frame in memory.
            for frame in reader.iter_video(args.video, fps=None, start=plate.best_time, end=plate.best_time + .5):
                Image.fromarray(frame.image[:, :, ::-1]).save(args.folder / f"{i:04d}-frame.jpg")
                break
            rows.append(f"<tr><td>{plate.start:.1f} s<td><b>{escape(plate.text)}</b><br>{plate.confidence:.2f}"
                        f"<td><img src='{i:04d}-plate.jpg' width=240>"
                        f"<td><a href='{i:04d}-frame.jpg'><img src='{i:04d}-frame.jpg' width=320></a>")
    page = args.folder / "index.html"
    page.write_text("<!doctype html><meta charset=utf-8><title>Plates</title><table>" + "\n".join(rows) + "</table>",
                    encoding="utf8")
    print(f"{len(rows)} plates, open {page}")


if __name__ == "__main__":
    main()
