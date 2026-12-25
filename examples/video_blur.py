"""Hide plates before sharing a video or photo. The result has no sound. Check it: missed plates stay visible.

python examples/video_blur.py trip.mp4 safe.mp4
python examples/video_blur.py photo.jpg safe.jpg
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from platefox import PlateRecognizer

PHOTOS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def hide(image, boxes):
    """Replace each box, slightly enlarged, with a few flat squares, in place."""
    height, width = image.shape[:2]
    for left, top, right, bottom in boxes:
        dx, dy = (right - left) // 8 + 2, (bottom - top) // 4 + 2
        area = image[max(0, top - dy):min(height, bottom + dy), max(0, left - dx):min(width, right + dx)]
        if area.size:
            small = Image.fromarray(area).resize((4, 2), Image.Resampling.BOX)
            area[:] = np.asarray(small.resize((area.shape[1], area.shape[0]), Image.Resampling.NEAREST))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="ua-balanced")
    parser.add_argument("--threshold", type=float, default=.2, help="lower hides more, also things that are not plates")
    args = parser.parse_args(argv)
    if args.source.resolve() == args.output.resolve():
        parser.error("choose a different output file")
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2,
                         detection_threshold=args.threshold) as reader:
        if args.source.suffix.lower() in PHOTOS:
            image = np.array(Image.open(args.source).convert("RGB"))
            hide(image, [d.bbox for d in reader.detect(image[:, :, ::-1].copy())])
            Image.fromarray(image).save(args.output)
            return
        import av

        from platefox.stream import frames

        with av.open(str(args.source)) as probe:
            rate = probe.streams.video[0].average_rate or 25
        with av.open(str(args.output), "w") as out:
            stream, before = None, []
            for image in frames(args.source):
                image = image[:image.shape[0] // 2 * 2, :image.shape[1] // 2 * 2].copy()
                boxes = [d.bbox for d in reader.detect(image)]
                hide(image, boxes + before)  # the previous frame's boxes cover single misses
                before = boxes
                if stream is None:
                    stream = out.add_stream("mpeg4", rate=rate)
                    stream.height, stream.width, stream.pix_fmt = *image.shape[:2], "yuv420p"
                    stream.bit_rate = max(1_000_000, 4 * image.shape[0] * image.shape[1])
                out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
            if stream is not None:
                out.mux(stream.encode())


if __name__ == "__main__":
    main()
