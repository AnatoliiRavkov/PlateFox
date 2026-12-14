"""Offline compact UA profile. Only locally trained PlateVision models."""

import argparse
from pathlib import Path

from platevision import PlateRecognizer


def local_reader(fast: bool = False, three_row_retry: bool = False) -> PlateRecognizer:
    """Open all local readers without configuring any upstream model."""
    return PlateRecognizer(
        device="cpu",
        preprocessing="opencv",
        offline=True,
        intra_op_num_threads=2,
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest="local/cnn-v4/ocr-perspective.json",
        compact_ocr_manifest="local/compact/experiment/ocr.json",
        field_ocr_manifest="local/compact/fields/ocr.json",
        three_row_retry=three_row_retry,
        adaptive_zoom=True,
        recover=not fast,
        compact_retry=not fast,
        zoom_threshold=0.25 if fast else 0.1,
        field_candidates=6 if fast else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--fast", action="store_true", help="Limit geometric retries for CPU inference"
    )
    parser.add_argument("--three-row-retry", action="store_true")
    args = parser.parse_args()
    with local_reader(args.fast, args.three_row_retry) as reader:
        for plate in reader.recognize(args.image):
            print(plate.to_json())
