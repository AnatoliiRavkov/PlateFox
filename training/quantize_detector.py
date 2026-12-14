"""Static QDQ quantization of the pinned YOLOv9-t profiles, for local evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from benchmarks.road_cpu import PHOTOS, samples
from platevision.model_manager import ModelManager, digest
from platevision.preprocessing import bgr_tensor, read_bgr


class Calibration(CalibrationDataReader):
    """Only the two previously seen road examples and their intensity variants."""

    def __init__(self, images, cfg):
        self.frames = [bgr_tensor(read_bgr(raw), cfg)[0] for raw in images]
        self.key = cfg["input"]
        self.rewind()

    def rewind(self):
        """Restart a deterministic calibration sequence."""
        self.stream = (
            {self.key: np.clip(frame[None] * gain, 0, 1)}
            for gain in (1.0, 0.65, 1.2)
            for frame in self.frames
        )

    def get_next(self):
        """Return a normalized detector input until exhausted."""
        return next(self.stream, None)


def convert(profile: str, cache: Path, output: Path):
    """Write a new detector and local manifest without touching pinned weights."""
    manager = ModelManager(cache, offline=True)
    detector, _ = manager.upstream(profile)
    cfg, source = manager.resolve(detector)
    target = output / profile
    target.mkdir(parents=True, exist_ok=True)
    path = target / "detector-int8.onnx"
    # ORT creates the calibration graph and handles intermediate activations.
    quantize_static(
        str(source),
        str(path),
        Calibration(samples(manager), cfg),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibration_providers=["CPUExecutionProvider"],
    )
    onnx.checker.check_model(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    session.run(
        None, {cfg["input"]: np.zeros(session.get_inputs()[0].shape, np.float32)}
    )
    manifest = dict(
        cfg,
        file=path.name,
        sha256=digest(path),
        version="qdq-v1",
        source="training/quantize_detector.py",
        parent=cfg,
        calibration_sha256=PHOTOS,
        ort_version=ort.__version__,
        quantization="Conv QDQ U8/S8 per-channel",
    )
    (target / "detector.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    print(profile, source.stat().st_size, path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("local/road"))
    parser.add_argument("--output", type=Path, default=Path("local/qdq"))
    parser.add_argument("--models", nargs="+", default=["balanced"])
    args = parser.parse_args()
    for name in args.models:
        convert(name, args.cache, args.output)
