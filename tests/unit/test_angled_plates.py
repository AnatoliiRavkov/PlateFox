"""Plates seen from the side: foreshortened crops and corners that cut the outer letters."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from platefox.geometry import PlateRectifier
from platefox.recognizer import PlateRecognizer
from platefox.types import Detection


@pytest.mark.parametrize(("width", "readable"), [(130, True), (118, True), (90, False), (70, False)])
def test_foreshortened_plate_is_not_dropped(width, readable):
    pytest.importorskip("cv2")
    from platefox.standard import sequence_tensor

    # No bright quadrilateral to rectify: only the width to height ratio decides.
    noise = np.random.default_rng(1).integers(0, 255, (41, width, 3), np.uint8)
    assert (sequence_tensor(Image.fromarray(noise)) is not None) is readable


def _run(first, others):
    replies = iter(others)
    calls = []

    def recognize_batch(crops):
        calls.append(len(crops))
        return [next(replies) for _ in crops]

    reader = SimpleNamespace(ocr=SimpleNamespace(recognize_batch=recognize_batch), rectifier=PlateRectifier())
    frame = np.zeros((100, 300, 3), np.uint8)
    d = Detection((50, 40, 150, 62), .9, [(50, 40), (150, 40), (150, 62), (50, 62)])
    predictions, crops = [first], ["first"]
    PlateRecognizer._read_margins(reader, [frame], [(0, d)], crops, predictions)
    return predictions[0][0], calls


def read(text, score):
    return text, [score] * len(text), []


def test_margins_replace_a_cut_letter_when_two_crops_agree():
    pytest.importorskip("cv2")
    assert _run(read("AB5174YA", .94), [read("AB5174YB", .999), read("AB5174YB", .998)]) == ("AB5174YB", [2])


def test_margins_keep_the_first_reading_without_agreement():
    pytest.importorskip("cv2")
    assert _run(read("AB5174YA", .94), [read("AB5174YB", .999), read("AB5174XB", .999)])[0] == "AB5174YA"
    assert _run(read("AB5174YA", .94), [read("AB5174YB", .97), read("AB5174YB", .97)])[0] == "AB5174YA"


def test_margins_are_skipped_for_sure_and_hopeless_readings():
    for score in (.99, .5):
        assert _run(read("AB5174YA", score), [])[1] == []
