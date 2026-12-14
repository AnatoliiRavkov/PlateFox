from pathlib import Path

import numpy as np
import pytest

from platevision import PlateRecognizer
from platevision.preprocessing import bgr_tensor


def test_grayscale_letterbox():
    pytest.importorskip("cv2")
    img = np.full((60, 120, 3), 255, np.uint8)
    blob, mapping = bgr_tensor(
        img, {"size": [320, 320], "color": "GRAY", "scale": 1 / 255}
    )
    assert blob.shape == (1, 320, 320)
    assert mapping[:2] == (0, 80)
    assert np.allclose(blob[:, 80:240], 1)


def test_local_packed_detector():
    pytest.importorskip("cv2")
    root = Path("local/detection")
    path = root / "pilot/detector.json"
    if not path.exists():
        pytest.skip("Requires local AUTO.RIA joint pilot")
    with PlateRecognizer(
        detector_manifest=path, offline=True, preprocessing="opencv"
    ) as reader:
        assert reader.fast
        found = 0
        for f in sorted(root.glob("val-*.npz")):
            with np.load(f) as data:
                for image in data["images"]:
                    for det in reader.detect(image):
                        assert len(det.corners) == 4
                        assert all(
                            0 <= v <= 320 for point in det.corners for v in point
                        )
                        found += 1
                    if found:
                        break
            if found:
                break
        assert found
