import json
from pathlib import Path

import pytest

from benchmarks.road_cpu import EXPECTED, PHOTOS
from benchmarks.ua_road import holdout, scores


def test_calibration_exclusion_and_duplicates():
    files = {"1.jpeg": PHOTOS[0], "2.jpeg": "other", "3.jpeg": "third"}
    labels = {"1.jpeg": ["A"], "2.jpeg": EXPECTED[0], "3.jpeg": ["C"]}
    assert holdout(files, labels) == [("3.jpeg", "one_line", "C", "third")]
    files["4.jpeg"] = "third"
    with pytest.raises(ValueError, match="Duplicate"):
        holdout(files, {**labels, "4.jpeg": ["D"]})


def test_equal_vehicle_weight():
    rows = [{"label": "X", "correct": True, "count": 1}] * 3 + [
        {"label": "Y", "correct": False, "count": 0}
    ]
    result = scores(rows)
    assert result["exact"] == 3
    assert result["macro_exact"] == 0.5
    assert result["empty"] == 1


def test_published_sample_digests():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "ua_samples.json"
    pins = json.loads(path.read_text())
    assert len(set(pins.values())) == len(pins) == 32
    assert set(pins.values()) & set(PHOTOS) == {PHOTOS[0]}
