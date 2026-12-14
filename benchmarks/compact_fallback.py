"""Replay both readers once on shared images, with fallback only on weak frames."""

import argparse

import numpy as np

from benchmarks.ua_originals import PlateRecognizer, canonical, iou, samples


class CountingReader(PlateRecognizer):
    calls = 0

    def recognize_batch(self, images):
        self.calls += len(images)
        return super().recognize_batch(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ocr-only", action="store_true", help="Keep detector v2 for both readers"
    )
    args = parser.parse_args()
    detector = "local/detection-v2/full/detector.json"
    backup_options = (
        {
            "detector_manifest": detector,
            "ocr_manifest": "local/road/balanced/ocr.json",
            "adaptive_zoom": True,
        }
        if args.ocr_only
        else {"model": "balanced"}
    )
    opts = {
        "offline": True,
        "preprocessing": "opencv",
        "intra_op_num_threads": 2,
        "recover": True,
    }
    counts = np.zeros((2, 5), int)
    with (
        CountingReader(model_dir="local/road", **backup_options, **opts) as backup,
        PlateRecognizer(
            detector_manifest=detector,
            ocr_manifest="local/cnn-v4/ocr-perspective.json",
            compact_ocr_manifest="local/compact/experiment/ocr.json",
            adaptive_zoom=True,
            compact_retry=True,
            fallback=backup,
            **opts,
        ) as reader,
    ):
        for i, (raw, label, box) in enumerate(samples()):
            calls = backup.calls
            ps = reader.recognize(raw)
            hits = [p for p in ps if iou(p.bbox, box) >= 0.5]
            counts[i % 2] += [
                1,
                backup.calls - calls,
                len(ps),
                len(hits),
                any(canonical(p.text) == label for p in hits),
            ]
    print("targets retries outputs matched exact", counts, counts.sum(0))


if __name__ == "__main__":
    main()
