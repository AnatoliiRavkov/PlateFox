"""Repeat a synthetic local MP4 without bypassing inference. No camera needed."""

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import av
import psutil

from platefox import PlateRecognizer
from training.generate import scene


def run(cycles, frames):
    if min(cycles, frames) < 1:
        raise ValueError("cycles and frames must be positive")
    process = psutil.Process()
    samples = []
    image, labels = scene(20001, (640, 360))
    with (
        tempfile.TemporaryDirectory() as tmp,
        PlateRecognizer(device="cpu", offline=True, intra_op_num_threads=2) as reader,
    ):
        path = Path(tmp) / "test.mp4"
        with av.open(str(path), "w") as out:
            encoder = out.add_stream("mpeg4", rate=25)
            encoder.width, encoder.height = image.size
            for _ in range(frames):
                out.mux(encoder.encode(av.VideoFrame.from_image(image)))
            out.mux(encoder.encode())
        started = perf_counter()
        for cycle in range(cycles + 1):
            hits = 0
            for plate in reader.stream(path, deduplicate=False, reuse_identical=False):
                if plate.text != labels[0]["text"]:
                    raise RuntimeError("Unexpected synthetic OCR result")
                hits += 1
            if hits != frames:
                raise RuntimeError(f"Expected {frames} results, received {hits}")
            samples.append((process.memory_info().rss, process.num_threads()))
            if cycle == 0:
                started = perf_counter()
        print(
            json.dumps(
                {
                    "frames": cycles * frames,
                    "seconds": round(perf_counter() - started, 2),
                    "rss_start": samples[0][0],
                    "rss_end": samples[-1][0],
                    "rss_max": max(x for x, _ in samples),
                    "threads_start": samples[0][1],
                    "threads_end": samples[-1][1],
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=40)
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    run(args.cycles, args.frames)
