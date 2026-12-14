import os
from pathlib import Path

import pytest

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer


def test_balanced_stacked_offline():
    cache = os.getenv("PLATEVISION_ROAD_CACHE")
    photos = os.getenv("PLATEVISION_UA_DATA")
    if not cache or not photos:
        pytest.skip(
            "Set PLATEVISION_ROAD_CACHE and PLATEVISION_UA_DATA for public fixtures"
        )
    samples = [
        row for row in dataset(Path(photos), False) if row[0] in {"26.jpeg", "27.jpeg"}
    ]
    assert len(samples) == 2
    with PlateRecognizer(
        model="balanced",
        model_dir=cache,
        offline=True,
        ua_stacked=True,
        preprocessing="opencv",
        return_crop=True,
    ) as r:
        groups = r.recognize_batch([row[-1] for row in samples])
        for group, (_, _, label, _) in zip(groups, samples, strict=True):
            assert [p.text for p in group] == [label]
            plate = group[0]
            left, top, right, bottom = plate.bbox
            assert plate.crop.shape[:2] == (bottom - top, right - left)
            assert len(plate.char_confidences) == len(label)
