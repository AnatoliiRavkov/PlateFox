"""Send every confirmed plate as JSON to your own server. A failed request does not stop the camera.

set PLATE_WEBHOOK=http://127.0.0.1:9000/plates
python examples/webhook.py 0            # camera number, video file or env:CAMERA_URL
"""
import argparse
import json
import os
from queue import Full, Queue
from threading import Thread
from urllib.request import Request, urlopen

from platefox import PlateRecognizer


def sender(url, queue):
    while (event := queue.get()) is not None:
        request = Request(url, json.dumps(event).encode(), {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=5):
                pass
        except OSError as error:
            print("not delivered:", type(error).__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    source = os.environ[args.source[4:]] if args.source.startswith("env:") else args.source
    source = int(source) if source.isdecimal() else source
    queue = Queue(maxsize=100)
    worker = Thread(target=sender, args=(os.environ["PLATE_WEBHOOK"], queue), daemon=True)
    worker.start()
    try:
        with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
            for plate in reader.stream(source, fps=5, min_confirmations=2, deduplication_seconds=30):
                event = {"text": plate.text, "confidence": plate.confidence, "track_id": plate.track_id}
                try:
                    queue.put_nowait(event)
                except Full:
                    print("server too slow, event dropped")
    finally:
        queue.put(None)
        worker.join(30)


if __name__ == "__main__":
    main()
