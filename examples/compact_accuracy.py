"""Recognize a photo offline with local PlateVision weights and an optional backup."""

import argparse
from pathlib import Path

from platevision import PlateRecognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--light", action="store_true", help="Use the local v2 detector for both passes"
    )
    args = parser.parse_args()
    detector = "local/detection-v2/full/detector.json"
    common = {
        "device": "cpu",
        "preprocessing": "opencv",
        "recover": True,
        "offline": True,
        "intra_op_num_threads": 2,
    }
    backup = (
        {
            "detector_manifest": detector,
            "ocr_manifest": "local/road/balanced/ocr.json",
            "adaptive_zoom": True,
        }
        if args.light
        else {"model": "balanced"}
    )
    with (
        PlateRecognizer(model_dir="local/road", **backup, **common) as fallback,
        PlateRecognizer(
            detector_manifest=detector,
            ocr_manifest="local/cnn-v4/ocr-perspective.json",
            compact_ocr_manifest="local/compact/experiment/ocr.json",
            compact_retry=True,
            adaptive_zoom=True,
            fallback=fallback,
            fallback_threshold=0.95,
            **common,
        ) as reader,
    ):
        for plate in reader.recognize(args.image):
            print(plate.to_json())


if __name__ == "__main__":
    main()
