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
    (target / "NOTICE.txt").write_bytes(notice(configs, license_id).encode())


def add_model(role, location, tag, license_id="LicenseRef-Pending", note="", version="1",
              name=None):
    """Pin one more model in the catalog; with the pending license downloads stay blocked."""
    manifest = Path(location)
    cfg = json.loads(manifest.read_text(encoding="utf8"))
    src = manifest.parent / cfg["file"]
    if src.suffix != ".onnx" or hashlib.sha256(src.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError(f"Invalid {role} weights")
    name = name or f"platefox-ua-{role}-v{version}.onnx"
    target = Path("local") / tag
    target.mkdir(exist_ok=True)
    shutil.copyfile(src, target / name)
    cfg.update(
        file=name, version=version, training_source=cfg["source"], license=license_id,
        bytes=src.stat().st_size,
        source=f"https://github.com/AnatoliiRavkov/PlateFox/releases/download/{tag}/{name}",
    )
    hub = Path("src/platefox/ua-hub.json")
    configs = json.loads(hub.read_text(encoding="utf8"))
    if note:
        cfg["dataset"] = cfg["dataset"].replace("Filtered, rectified and used for fine tuning.", note)
    configs[role] = cfg
    if license_id != "LicenseRef-Pending":
        text = notice({role: cfg}, license_id, tag).replace(
            "Training data (all", f"This file was trained only on: {cfg['dataset']}\n"
            "Other PlateFox weights, such as the detector in ua-models-v1, use the sources below.\n\n"
            "Training data (all")
        (target / "NOTICE.txt").write_bytes(text.encode())
    hub.write_bytes((json.dumps(configs, indent=2, sort_keys=True) + "\n").encode())


SOURCES = """\
Training data (all CC BY 4.0, https://creativecommons.org/licenses/by/4.0/):

* AUTO.RIA Numberplate OCR UA Dataset, Copyright 2018-2025 by ARS Online OU.
  https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-2025-01-10.zip
* AUTO.RIA Numberplate OCR UA Dataset (UA-1995), Copyright 2018-2023 by ARS Online OU.
  https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-1995-2023-02-06.zip
* AUTO.RIA Numberplate Dataset, Copyright 2018-2025 by ARS Online OU, including the
  annotated dataset '1K Car Number Plates in Low-Light Conditions' contributed by
  Oleksandr Reikin (WOG developer).
  https://nomeroff.net.ua/datasets/autoriaNumberplateDataset-2026-01-13.zip
* AUTO.RIA Numberplate Options Dataset, Copyright 2018-2024 by ARS Online OU.
  https://nomeroff.net.ua/datasets/autoriaNumberplateOptionsDataset2-2024-05-11.zip

License texts were read from license.txt inside each archive. The licensors do not
endorse PlateFox. Changes: images were converted to grayscale, cropped, rectified,
resized and filtered; annotations were transformed; the data was used to train new
neural networks. No images or labels are included in these files.
"""


def notice(configs, license_id, tag="ua-models-v1"):
    """Attribution and change notice shipped next to the released weights."""
    lines = [
        f"PlateFox model weights, release {tag}",
        "",
        f"Weights license: {license_id}. Copyright 2026 PlateFox contributors.",
        "https://creativecommons.org/licenses/by/4.0/ . When you redistribute these",
        "weights or models derived from them, keep this notice, credit PlateFox and",
        "the AUTO.RIA sources below, and indicate your changes.",
        "PlateFox source code is MIT licensed separately.",
        "",
        "Files (SHA256):",
        *[f"  {c['file']}  {c['sha256']}  {c['training_source']}" for c in configs.values()],
        "",
        SOURCES,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--license", help="Rebuild the published catalog (drops pending models)")
    action.add_argument("--add", nargs=3, metavar=("ROLE", "MANIFEST", "TAG"),
                        help="Add one model in a new release tag; unpublished unless --add-license")
    parser.add_argument("--add-license", default="LicenseRef-Pending")
    parser.add_argument("--note", default="", help="Replaces the fine-tuning remark in the dataset text")
    parser.add_argument("--asset-version", default="1")
    parser.add_argument("--name", help="File name instead of platefox-ua-ROLE-vN.onnx")
    args = parser.parse_args()
    if args.add:
        add_model(*args.add, args.add_license, args.note, args.asset_version, args.name)
    else:
        prepare(args.license)
