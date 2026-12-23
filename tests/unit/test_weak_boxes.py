from types import SimpleNamespace

import numpy as np
import pytest

from platefox.recognizer import PlateRecognizer
from platefox.types import Detection


def _reader(confidences):
    calls = []

    def predict(frames, groups, start):
        calls.append([d.bbox for d in groups[0]])
        return [[SimpleNamespace(recognition_confidence=c, bbox=d.bbox, plate_type=None)
                 for d, c in zip(groups[0], confidences, strict=False)]]

    return SimpleNamespace(threshold=0.7, weak_box_ocr=0.95, transit=None, _predict=predict), calls


def test_weak_box_kept_only_on_confident_ocr_and_without_overlap():
    reader, calls = _reader([0.97, 0.9])
    strong = Detection((0, 0, 100, 20), 0.8)
    overlapping = Detection((5, 0, 100, 20), 0.35)
    readable = Detection((200, 50, 300, 70), 0.33)
    uncertain = Detection((400, 50, 500, 70), 0.32)
    results = [[]]
    frame = np.zeros((100, 600, 3), np.uint8)
    PlateRecognizer._weak_boxes(reader, [frame], [[strong]], [[overlapping, readable, uncertain]], results, 0.0)
    assert calls == [[readable.bbox, uncertain.bbox]]
    assert [p.bbox for p in results[0]] == [readable.bbox]


def test_weak_box_ocr_validates_range():
    for value in (1.5, 0, "on"):
        with pytest.raises(ValueError):
            PlateRecognizer(weak_box_ocr=value)


def test_weak_box_ocr_is_off_by_default():
    with PlateRecognizer() as reader:
        assert reader.weak_box_ocr is None
