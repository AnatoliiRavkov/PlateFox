from unittest.mock import Mock

import numpy as np

from platevision import PlateRecognizer
from platevision.types import Detection, PlateResult


def result(x, confidence):
    return PlateResult(
        "TEST",
        "TEST",
        confidence,
        1.0,
        confidence,
        None,
        None,
        None,
        (x, 0, x + 100, 70),
        None,
        [],
        [],
        False,
        0.0,
    )


def test_compact_retry_matches_same_car_only():
    with PlateRecognizer(model="synthetic", compact_retry=True) as reader:
        reader.detector.net.cfg = {"decoder": "end2end"}
        reader._detect = Mock(return_value=[[Detection((0, 0, 100, 70), 0.3)]])
        better = result(3, 0.93)
        reader._predict = Mock(return_value=[[result(220, 0.999), better]])
        strong = result(220, 0.995)
        out = [result(0, 0.8), strong]
        reader._retry_compact(np.zeros((340, 480, 3), np.uint8), out, 0.0)
        assert out == [better, strong]


def test_compact_retry_empty_frame_requires_high_score():
    with PlateRecognizer(model="synthetic", compact_retry=True) as reader:
        reader.detector.net.cfg = {"decoder": "end2end"}
        reader._detect = Mock(return_value=[[Detection((0, 0, 100, 70), 0.3)]])
        reader._predict = Mock(return_value=[[result(0, 0.85)]])
        out = []
        reader._retry_compact(np.zeros((340, 480, 3), np.uint8), out, 0.0)
        assert not out
