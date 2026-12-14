"""Time crop and tensor preparation with byte-level parity checks."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.recognizer import read_bgr
from platevision.standard import sequence_tensor


def main():
    with PlateRecognizer(
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest="local/cnn-v4/ocr-adaptive.json",
        adaptive_zoom=True,
        zoom_threshold=0.25,
        offline=True,
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as reader:
        digest = sha256()
        times = []
        for _, g, _, raw in dataset(Path("local/ua"), False):
            if g != "one_line":
                continue
            frame = read_bgr(raw)
            for detection in reader.detect(frame):
                for k in range(11):
                    start = perf_counter()
                    crop = reader.rectifier.crop(frame, detection)
                    middle = perf_counter()
                    tensor = sequence_tensor(crop)
                    end = perf_counter()
                    if k:
                        times.append((middle - start, end - middle))
                    else:
                        digest.update(crop.tobytes())
                        digest.update(b"empty" if tensor is None else tensor.tobytes())
        if not times:
            raise ValueError("No detection crops")
        ms = np.array(times) * 1000
        print(
            len(ms) // 10,
            digest.hexdigest(),
            ms.mean(0).round(3),
            np.median(ms, axis=0).round(3),
        )


if __name__ == "__main__":
    main()
