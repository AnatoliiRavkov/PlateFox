import os
from pathlib import Path

import pytest

from platevision import PlateRecognizer


def test_real_corner_model():
    cache = os.getenv("PLATEVISION_ROAD_CACHE")
    manifest = Path("local/corners/pilot/corners.json")
    image = Path("local/250031471orig.jpeg")
    if not cache or not image.exists() or not manifest.exists():
        pytest.skip(
            "Requires cached detector, labeled fixture and pilot corner checkpoint"
        )
    for backend in ("opencv", "pillow"):
        with PlateRecognizer(
            model="balanced",
            model_dir=cache,
            offline=True,
            preprocessing=backend,
            corner_model=manifest,
        ) as reader:
            (det,) = reader.detect(image)
            x, y, r, b = det.bbox
            assert det.corners and len(det.corners) == 4
            assert all(x <= u <= r and y <= v <= b for u, v in det.corners)
            assert reader.recognize(image)
        assert reader.corner_net.session is None
