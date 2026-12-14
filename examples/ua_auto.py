"""Read single-line Ukrainian crops with two local ONNX readers."""

import argparse
from pathlib import Path

from platefox import PlateRecognizer


def ua_reader() -> PlateRecognizer:
    """Open both generation-specific readers without network access."""
    return PlateRecognizer(
        device="cpu",
        offline=True,
        intra_op_num_threads=2,
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest="local/cnn-v4/ocr-perspective.json",
        ua_1995_manifest="local/ua1995/full/ocr-vote.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", nargs="+", type=Path)
    with ua_reader() as recognizer:
        for path in parser.parse_args().crops:
            result = recognizer.recognize_plate(path)
            print(result.to_json() if result else "null")
