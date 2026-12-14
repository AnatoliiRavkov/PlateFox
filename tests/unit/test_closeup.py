from types import SimpleNamespace

import numpy as np

from platefox.recognizer import PlateRecognizer


def _reader(confidence):
    calls = []

    def predict(frames, groups, start):
        calls.append(groups[0][0].bbox)
        return [[SimpleNamespace(recognition_confidence=confidence)]]

    reader = SimpleNamespace(threshold=0.7, _predict=predict)
    return reader, calls


def test_closeup_reads_only_empty_plate_shaped_frames():
    reader, calls = _reader(0.95)
    frames = [np.zeros((50, 235, 3), np.uint8), np.zeros((480, 640, 3), np.uint8),
              np.zeros((50, 235, 3), np.uint8)]
    results = [[], [], ["already found"]]
    PlateRecognizer._closeup(reader, frames, results, 0.0)
    assert calls == [(0, 0, 235, 50)]
    assert len(results[0]) == 1 and results[1] == [] and results[2] == ["already found"]


def test_closeup_rejects_uncertain_reading():
    reader, _ = _reader(0.8)
    results = [[]]
    PlateRecognizer._closeup(reader, [np.zeros((50, 235, 3), np.uint8)], results, 0.0)
    assert results == [[]]
