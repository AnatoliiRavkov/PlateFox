"""Read two cameras at once, each with its own reader and tracker.

Set CAMERA_A and CAMERA_B to the camera addresses first.
"""
import os
from concurrent.futures import ThreadPoolExecutor

from platefox import PlateRecognizer


def consume(name):
    with PlateRecognizer(model="ua-balanced", device="cpu", intra_op_num_threads=1) as reader:
        for plate in reader.stream(os.environ[name], fps=5, min_confirmations=2):
            print(name, plate.text, f"{plate.confidence:.2f}", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(consume, ["CAMERA_A", "CAMERA_B"]))
