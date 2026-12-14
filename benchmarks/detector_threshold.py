"""Select v2 threshold on validation only, replay selected cutoff on WOG."""
from pathlib import Path

from benchmarks.detector_v2 import measure
from platevision import PlateRecognizer

ROOT = Path("local/detection-v2")


def evaluate(split, cutoff, events=None):
    """Run real ONNX detection at the requested floor."""
    with PlateRecognizer(
        detector_manifest=ROOT / "full/detector.json",
        detection_threshold=cutoff,
        offline=True,
        device="cpu",
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as reader:
        return measure(reader, sorted(ROOT.glob(split + "-*.npz")), events)


def select(events, labels):
    """Maximize validation F1, preferring higher thresholds on ties."""
    if not labels or not events:
        raise ValueError("Missing validation labels or detections")
    rows = []
    for i in range(5, 91):
        threshold = i / 100
        hits = [ok for score, ok in events if score >= threshold]
        rows.append((2 * sum(hits) / (labels + len(hits)), threshold, sum(hits), len(hits)))
    return max(rows), rows[35]


if __name__ == "__main__":
    events = []
    val = evaluate("val", 0.05, events)
    best, baseline = select(events, val["labels"])
    print("F1, cutoff, matches, predictions", best, baseline, flush=True)
    print("test_wog", evaluate("test_wog", best[1]))
