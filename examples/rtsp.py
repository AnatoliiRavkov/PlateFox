"""Print plates from a network camera. The address stays in an environment variable, because it may hold a password.

set CAMERA_URL=rtsp://user:password@192.168.1.10/stream
python examples/rtsp.py
"""
import os

from platefox import PlateRecognizer

if __name__ == "__main__":
    with PlateRecognizer(model="ua-balanced", device="cpu", intra_op_num_threads=2) as reader:
        for plate in reader.stream(os.environ["CAMERA_URL"], fps=5, min_confirmations=2):
            print(plate.text, f"{plate.confidence:.2f}", flush=True)
