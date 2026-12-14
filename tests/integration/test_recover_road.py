import os
from pathlib import Path

import pytest

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer


def test_restore_blurred_and_keep_good():
    cache = os.getenv("PLATEVISION_ROAD_CACHE")
    photos = os.getenv("PLATEVISION_UA_DATA")
    if not cache or not photos:
        pytest.skip("Requires local public road fixtures")
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from benchmarks.degraded import degrade

    _, _, label, data = next(
        row for row in dataset(Path(photos), False) if row[0] == "10.jpeg"
    )
    image = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
    inputs = [degrade(image, kind) for kind in ("normal", "blur")]
    with PlateRecognizer(
        model="balanced",
        offline=True,
        model_dir=cache,
        preprocessing="opencv",
        recover=True,
    ) as r:
        assert [[p.text for p in group] for group in r.recognize_batch(inputs)] == [
            [label],
            [label],
        ]
