"""Calibrate detector v2 convolutions using train-only 512px frames."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class TrainFrames(CalibrationDataReader):
    def __init__(self, root, key):
        self.key = key
        self.paths = sorted(root.glob("train-*.npz"))
        if len(self.paths) < 64:
            raise ValueError("Expected full v2 train cache")
        self.digest = hashlib.sha256()
        self.indices = iter(np.linspace(0, len(self.paths) - 1, 64, dtype=int))

    def get_next(self):
        i = next(self.indices, None)
        if i is None:
            return None
        with np.load(self.paths[i]) as data:
            image = data["images"][0]
        self.digest.update(image.tobytes())
        return {self.key: image[None, None].astype(np.float32) / 255}


def main():
    root = Path("local/detection-v2")
    cfg = json.loads((root / "full/detector.json").read_text())
    source = root / "full" / cfg["file"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Detector hash mismatch")
    dest = root / "int8"
    dest.mkdir(exist_ok=True)
    path = dest / "candidate.onnx"
    reader = TrainFrames(root, cfg["input"])
    quantize_static(
        source,
        path,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
    )
    onnx.checker.check_model(str(path))
    cfg.update(
        parent_sha256=cfg["sha256"],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source="training/quantize_v2.py",
        calibration_sha256=reader.digest.hexdigest(),
        calibration="64 AUTO.RIA train frames, QDQ per-channel convolution weights",
    )
    path.replace(dest / cfg["file"])
    (dest / "detector.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    print((dest / cfg["file"]).stat().st_size)


if __name__ == "__main__":
    main()
