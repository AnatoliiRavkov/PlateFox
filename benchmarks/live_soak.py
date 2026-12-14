"""Time-bounded soak test on a permitted live stream or a looped local file.

The source is read from the PLATEFOX_SOAK_SOURCE environment variable (or
--file for a local video) and is never printed or logged. Plate texts are not
logged either: only counts. Every --sample seconds one JSON line goes to --out
with RSS, thread and handle counts, processed frames, plates and reconnects.
The run stops by itself after --hours, then checks that capture threads ended.
"""
import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import psutil

from platefox import PlateRecognizer

LOG = logging.getLogger("platefox.soak")


class Reconnects(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        if "reconnect" in record.getMessage().lower():
            self.count += 1


def handles(process):
    try:
        return process.num_handles() if os.name == "nt" else process.num_fds()
    except (AttributeError, psutil.Error):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--sample", type=float, default=60.)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--file", type=Path, help="local video, looped instead of a live source")
    parser.add_argument("--model", default="ua-balanced")
    parser.add_argument("--model-dir", default="local/hub-installed")
    parser.add_argument("--fps", type=float, default=5.)
    parser.add_argument("--timeout", type=float, default=10.)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.hours <= 48 or args.sample <= 0:
        parser.error("Expected 0 < hours <= 48 and positive sample interval")
    source = str(args.file) if args.file else os.environ.get("PLATEFOX_SOAK_SOURCE")
    if not source:
        parser.error("Set PLATEFOX_SOAK_SOURCE or pass --file")

    process = psutil.Process()
    rec = Reconnects()
    logging.getLogger("platefox.stream").addHandler(rec)
    counters = {"frames": 0, "plates": 0, "errors": 0, "file_loops": 0}
    done = threading.Event()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + args.hours * 3600

    with PlateRecognizer(model=args.model, model_dir=args.model_dir, offline=True,
                         device="cpu", intra_op_num_threads=args.threads) as reader:
        recognize = reader.recognize

        def counted(image):
            counters["frames"] += 1
            return recognize(image)

        reader.recognize = counted
        baseline_threads = process.num_threads()

        def sample(final=False):
            row = {"t": round(time.monotonic() - started, 1),
                   "rss": process.memory_info().rss, "threads": process.num_threads(),
                   "handles": handles(process), "reconnects": rec.count, **counters}
            if final:
                row["final"] = True
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            return row

        def sampler():
            while not done.wait(args.sample):
                sample()
                if time.monotonic() >= deadline:
                    reader.stop.set()
                    return

        thread = threading.Thread(target=sampler, daemon=True)
        sample()
        thread.start()
        while not reader.stop.is_set():
            try:
                for _ in reader.stream(source, fps=args.fps, timeout=args.timeout,
                                       reconnect=True):
                    counters["plates"] += 1
            except RuntimeError:
                break  # recognizer closed at the deadline
            except ConnectionError as exc:
                counters["errors"] += 1
                LOG.warning("Stream ended: %s", type(exc).__name__)
                time.sleep(1)
            if args.file:
                counters["file_loops"] += 1
            elif not reader.stop.is_set():
                time.sleep(1)
        done.set()
        thread.join()
        time.sleep(args.timeout + 2)
        last = sample(final=True)
        last["threads_above_start"] = last["threads"] - baseline_threads
    rows = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
    rss = [r["rss"] for r in rows]
    half = rss[len(rss) // 2:]
    summary = {"samples": len(rows), "seconds": last["t"], "frames": last["frames"],
               "plates": last["plates"], "reconnects": last["reconnects"],
               "stream_errors": last["errors"], "rss_start": rss[0], "rss_max": max(rss),
               "rss_end": rss[-1], "rss_second_half_growth": half[-1] - half[0],
               "threads_start": rows[0]["threads"], "threads_max": max(r["threads"] for r in rows),
               "threads_end": last["threads"], "handles_start": rows[0]["handles"],
               "handles_max": max((r["handles"] or 0) for r in rows),
               "handles_end": last["handles"]}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
