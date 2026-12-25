"""Allow-list for a gate or parking. Prints OPEN or DENIED; put your relay call into open_gate().

A plate can be misread or copied. Do not use this as the only protection.

allowed.txt has one plate per line. The source is a camera number, a file or an environment variable with the address:
python examples/gate.py allowed.txt 0
python examples/gate.py allowed.txt env:CAMERA_URL
"""
import argparse
import os
from pathlib import Path

from platefox import PlateRecognizer

LATIN = str.maketrans("АВСЕНІКМОРТХ", "ABCEHIKMOPTX")


def clean(text):
    return "".join(c for c in text.upper().translate(LATIN) if c.isalnum())


def open_gate():
    """Replace with a request to your relay or controller."""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("allowed", type=Path)
    parser.add_argument("source")
    parser.add_argument("--confidence", type=float, default=.9)
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    allowed = {clean(line) for line in args.allowed.read_text("utf8").splitlines()} - {""}
    source = os.environ[args.source[4:]] if args.source.startswith("env:") else args.source
    source = int(source) if source.isdecimal() else source
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        # Three equal readings, and at most one event per plate in 30 seconds.
        for plate in reader.stream(source, fps=5, min_confirmations=3, min_confidence=args.confidence,
                                   deduplication_seconds=30):
            if clean(plate.text) in allowed:
                print("OPEN", plate.text, flush=True)
                open_gate()
            else:
                print("DENIED", plate.text, flush=True)


if __name__ == "__main__":
    main()
