"""Check the public ua-models-v1 release from an empty cache.

python -m benchmarks.hub_release_check            # real HTTPS downloads
python -m benchmarks.hub_release_check --mirror local/ua-models-v1   # dry run

Steps: install every UA profile into a new temporary directory, compare SHA256
pins, check that profiles share one file per hash, corrupt one file and repair it
by downloading again, then reopen every profile with offline=True and no network.
"""
import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from urllib.request import Request

import numpy as np

from platefox import PlateRecognizer, model_manager
from platefox.hub import PROFILES, catalog
from platefox.model_manager import ModelManager

RELEASE = "https://github.com/AnatoliiRavkov/PlateFox/releases/download/ua-models-v1/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, help="serve assets from a local folder")
    args = parser.parse_args()
    calls = []
    real = model_manager.urlopen

    def opener(url, *a, **kw):
        calls.append(url.rsplit("/", 1)[-1])
        if args.mirror is not None:
            return io.BytesIO((args.mirror / url.rsplit("/", 1)[-1]).read_bytes())
        return real(url, *a, **kw)

    model_manager.urlopen = opener
    report = {"mode": "mirror" if args.mirror else "https"}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manager = ModelManager(root, auto_download=True)
        for name in PROFILES:
            manager.install_profile(name)
        files = sorted(p for p in root.rglob("*.onnx"))
        pins = {c["sha256"]: c["file"] for n in PROFILES for c in catalog(n).values()}
        report["downloads"] = len(calls)
        report["unique_pins"] = len(pins)
        report["files_in_cache"] = len(files)
        report["sha256_ok"] = all(
            hashlib.sha256(p.read_bytes()).hexdigest() == p.parent.name for p in files)
        victim = root / next(iter(pins)) / pins[next(iter(pins))]
        victim.write_bytes(b"corrupt")
        before = len(calls)
        manager.install_profile("ua-accurate")
        report["repair_downloads"] = len(calls) - before
        report["repair_ok"] = hashlib.sha256(victim.read_bytes()).hexdigest() == victim.parent.name

        def blocked(*a, **kw):
            raise AssertionError("network used in offline mode")

        model_manager.urlopen = blocked
        frame = np.zeros((480, 640, 3), np.uint8)
        for name in PROFILES:
            with PlateRecognizer(model=name, model_dir=root, offline=True, device="cpu") as r:
                r.recognize(frame)
        report["offline_profiles_ok"] = len(PROFILES)
    if args.mirror is None:
        req = Request(RELEASE + "NOTICE.txt", method="HEAD")
        with real(req, timeout=30) as response:
            report["notice_status"] = response.status
    print(json.dumps(report))
    ok = (report["sha256_ok"] and report["repair_ok"] and report["repair_downloads"] == 1
          and report["downloads"] == report["unique_pins"] == report["files_in_cache"])
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
