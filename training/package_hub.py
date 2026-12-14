"""Prepare the versioned Ukrainian model catalog from verified local exports."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ASSETS = {
    "detector": "detection-v2/full/detector.json",
    "modern": "cnn-v4/ocr-perspective.json",
    "legacy": "ua1995/full/ocr-vote.json",
    "compact": "compact/experiment/ocr.json",
    "fields": "compact/fields/ocr.json",
}


def prepare(license_id):
    """Copy only verified ONNX files. Exclude training state, images and labels."""
    tag = "ua-models-v1"
    target = Path("local") / tag
    target.mkdir(exist_ok=True)
    configs = {}
    for role, location in ASSETS.items():
        manifest = Path("local") / location
        cfg = json.loads(manifest.read_text(encoding="utf8"))
        src = manifest.parent / cfg["file"]
        if (
            src.suffix != ".onnx"
            or hashlib.sha256(src.read_bytes()).hexdigest() != cfg["sha256"]
        ):
            raise ValueError(f"Invalid {role} weights")
        name = f"platefox-ua-{role}-v1.onnx"
        shutil.copyfile(src, target / name)
        cfg.update(
            file=name,
            version="1",
            training_source=cfg["source"],
            license=license_id,
            bytes=src.stat().st_size,
            source=f"https://github.com/AnatoliiRavkov/PlateFox/releases/download/{tag}/{name}",
        )
        if role in ("fields", "compact"):
            cfg["dataset"] = (
                configs["modern"]["dataset"] + " " + configs["detector"]["dataset"]
            )
        configs[role] = cfg
    payload = json.dumps(configs, indent=2, sort_keys=True) + "\n"
    (target / "ua-hub.json").write_bytes(payload.encode())
    Path("src/platefox/ua-hub.json").write_bytes(payload.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--license", required=True)
    prepare(parser.parse_args().license)
