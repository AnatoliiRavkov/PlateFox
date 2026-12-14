"""Offline profiling of public reference photos with separately cached weights."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from platevision import PlateRecognizer
from platevision.model_manager import ModelManager
from platevision.preprocessing import read_bgr

REV = "0a9626d60d1c8c284a004d81a94a1855266e1f01"
PHOTOS = (
    "a5ba912c6857607ae38692de275f1c55bea6cc727c855cde4571093714acf607",
    "a85d5bd7d3b67d4229152e92b14700990c54bf8aef376c322315ddde41ccfc25",
)
EXPECTED = [["AC4921CB"], ["JJF509", "RP70012"]]


def samples(manager):
    """Read the two public JPEGs after verifying their digests."""
    base = f"https://raw.githubusercontent.com/ria-com/nomeroff-net/{REV}/data/examples/oneline_images/"
    return [manager.fetch(base + name, name, sha).read_bytes()
            for name, sha in zip(("example1.jpeg", "example2.jpeg"), PHOTOS)]


def profile_cpu(model, root, images, threads, runs, backend):
    """Report warm wall time split by ORT session and host processing."""
    with PlateRecognizer(model=model, device="cpu", offline=True, model_dir=root,
                         intra_op_num_threads=threads, preprocessing=backend) as r:
        detectors = r.detector.net.load()
        ocr = r.ocr.net.load()
        batch = r.recognize_batch(images)
        if [sorted(p.text for p in row) for row in batch] != EXPECTED:
            raise AssertionError("Batch differs from public reference")
        elapsed = []
        totals = np.zeros(2)
        original = ort.InferenceSession.run

        def timed(session, *args, **kwargs):
            start = perf_counter_ns()
            result = original(session, *args, **kwargs)
            totals[int(session is ocr)] += perf_counter_ns() - start
            return result

        assert detectors is not ocr
        with patch.object(ort.InferenceSession, "run", timed):
            for _ in range(runs):
                for image, expected in zip(images, EXPECTED):
                    start = perf_counter_ns()
                    plates = r.recognize(image)
                    elapsed.append((perf_counter_ns() - start) / 1e6)
                    if sorted(p.text for p in plates) != expected:
                        raise AssertionError("Single-image prediction differs from reference")
        det, rec = totals / len(elapsed) / 1e6
        return dict(model=model, preprocessing=backend, threads=threads, frames=len(elapsed),
                    mean_ms=np.mean(elapsed), median_ms=np.median(elapsed),
                    p95_ms=np.percentile(elapsed, 95), detector_ms=det,
                    ocr_ms=rec, host_ms=np.mean(elapsed)-det-rec)


def main():
    """Optionally populate a cache and benchmark without any subsequent network use."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("local/road"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--models", nargs="+", default=["nano","balanced","accurate"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1,2])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--backends", nargs="+", default=["pillow","opencv"])
    parser.add_argument("--bgr1080", action="store_true",
                        help="Center each original photo without scaling on a 1080p BGR canvas.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Expected positive runs")
    manager = ModelManager(args.cache, auto_download=args.download)
    images = samples(manager)
    if args.bgr1080:
        frames = []
        for raw in images:
            image = read_bgr(raw)
            h, w = image.shape[:2]
            x, y = (1920-w)//2, (1080-h)//2
            canvas = np.full((1080, 1920, 3), 114, np.uint8)
            canvas[y:y+h, x:x+w] = image
            frames.append(canvas)
        images = frames
    for name in args.models:
        if args.download:
            for path in manager.upstream(name):
                manager.resolve(path)
        for threads in args.threads:
            for backend in args.backends:
                result = profile_cpu(name, args.cache, images, threads, args.runs, backend)
                result["input"] = "BGR1080_padded" if args.bgr1080 else "JPEG"
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
