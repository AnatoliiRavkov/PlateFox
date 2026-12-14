from pathlib import Path

import numpy as np
import pytest

from platevision import PlateRecognizer


def test_detector_512_batch():
    pytest.importorskip("cv2")
    root = Path("local/detection-v2")
    path = root / "pilot/detector.json"
    if not path.exists():
        pytest.skip("Requires local detector v2 pilot")
    with np.load(root / "val-0.npz") as d:
        images = d["images"]
    with PlateRecognizer(
        detector_manifest=path, offline=True, preprocessing="opencv", device="cpu"
    ) as reader:
        assert reader.detector.net.cfg["size"] == [512, 512]
        batch = reader.detector.detect_batch(
            [np.repeat(a[:, :, None], 3, axis=2) for a in images]
        )
        assert len(batch) == len(images)
        assert any(batch)
        for group in batch:
            for det in group:
                assert len(det.corners) == 4
                assert all(0 <= v <= 512 for point in det.corners for v in point)
