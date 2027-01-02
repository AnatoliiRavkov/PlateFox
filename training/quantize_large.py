"""Static INT8 copies of both detectors and the road OCR, calibrated on train data only.

python -m training.quantize_large detector
python -m training.quantize_large small     # the small detector
python -m training.quantize_large road      # needs torch (local/cnn-deps)

The first detector convolutions (three in the large one, two in the small one), the output convolution and box decoding stay FP32:
full quantization puts boxes and scores on one scale and finds nothing.
Writes to local/int8-large. The library uses them with int8=True (catalog package ua-int8).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

OUT = Path("local/int8-large")
NAMES = {"detector": "platefox-ua-detector-large-v1", "small": "platefox-ua-detector-v1", "road": "platefox-ua-road-v1"}
ROLES = {"detector": "detector-large", "small": "detector", "road": "road"}


class Batches(CalibrationDataReader):
    def __init__(self, batches):
        self.batches = iter(batches)

    def get_next(self):
        batch = next(self.batches, None)
        return None if batch is None else {"image": batch}


def detector_frames(count=64):
    paths = sorted(Path("local/detection-v2").glob("train-*.npz"))
    if len(paths) < count:
        raise ValueError("Expected full v2 train cache")
    out = []
    for i in np.linspace(0, len(paths) - 1, count, dtype=int):
        with np.load(paths[i]) as data:
            out.append(data["images"][0][None, None].astype(np.float32) / 255)
    return out


def road_rows(count=512):
    """Half plain train rows, half night copies."""
    sys.path.append("local/cnn-deps")
    import torch

    from training.train_cnn import ROOT
    from training.train_cnn_big import night, placement
    torch.manual_seed(5)
    torch.set_num_threads(1)
    parts = []
    for path in sorted(ROOT.glob("train-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if len(data["texts"]):
                parts.append(data["images"])
    rows = np.concatenate(parts)
    pick = np.random.default_rng(1).choice(len(rows), count, replace=False)
    plain = torch.from_numpy(rows[pick][:, None]).float() / 255
    half = count // 2
    mixed = torch.cat([plain[:half], night(placement(plain[half:], 1.0), 1.0)]).numpy()
    return np.split(mixed[np.random.default_rng(2).permutation(count)], 16)


def float_nodes(path, first):
    """Detector nodes that stay FP32: the first convolutions and everything after the last shared one."""
    nodes = onnx.load(str(path)).graph.node
    maker = {name: node for node in nodes for name in node.output}
    body = set()
    todo = [maker[i] for node in nodes if node.op_type == "Conv" for i in node.input if i in maker]
    while todo:
        node = todo.pop()
        if node.name not in body:
            body.add(node.name)
            todo += [maker[i] for i in node.input if i in maker]
    keep = [node.name for node in nodes if node.name not in body]
    convs = 0
    for node in nodes:
        keep.append(node.name)
        convs += node.op_type == "Conv"
        if convs == first:
            break
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network", choices=sorted(NAMES))
    args = parser.parse_args()
    found = next(Path("local/hub-installed").rglob(NAMES[args.network] + ".onnx"))
    if hashlib.sha256(found.read_bytes()).hexdigest() != found.parent.name:
        raise ValueError("Source hash mismatch")
    # The quantizer writes a temporary file beside its source, so it works on a copy.
    OUT.mkdir(parents=True, exist_ok=True)
    source = OUT / (args.network + "-fp32.onnx")
    shutil.copyfile(found, source)
    target = OUT / (NAMES[args.network] + "-int8.onnx")
    if args.network != "road":
        batches, skip = detector_frames(), float_nodes(source, 2 if args.network == "small" else 3)
        ops = ["Conv", "Mul", "Add", "Sigmoid", "Concat", "Resize", "MaxPool"]
        extra = {"CalibMovingAverage": True, "CalibMovingAverageConstant": 0.05}
    else:
        batches, skip, ops, extra = road_rows(), [], ["Conv", "Add", "Relu"], {}
    # reduce_range: 7-bit weights do not overflow on CPUs without VNNI.
    quantize_static(str(source), str(target), Batches(batches), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    reduce_range=True, op_types_to_quantize=ops, nodes_to_exclude=skip, extra_options=extra)
    source.unlink()
    onnx.checker.check_model(str(target))
    cfg = json.loads(Path("src/platefox/ua-hub.json").read_text("utf8"))[ROLES[args.network]]
    cfg.update(file=target.name, parent_sha256=cfg["sha256"], sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
               source="training/quantize_large.py", parent_training_source=cfg["training_source"],
               quantization="static QDQ, per channel, 7-bit weights, calibrated on train data",
               calibration_sha256=hashlib.sha256(b"".join(b.tobytes() for b in batches)).hexdigest())
    (OUT / (args.network + ".json")).write_text(json.dumps(cfg, indent=2), "utf8")
    print(target, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
