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
    assert _run(read("AB1234YA", .94), [read("AB1234YB", .999), read("AB1234YB", .998)]) == ("AB1234YB", [2])


def test_margins_keep_the_first_reading_without_agreement():
    pytest.importorskip("cv2")
    assert _run(read("AB1234YA", .94), [read("AB1234YB", .999), read("AB1234XB", .999)])[0] == "AB1234YA"
    assert _run(read("AB1234YA", .94), [read("AB1234YB", .97), read("AB1234YB", .97)])[0] == "AB1234YA"


def test_margins_are_skipped_for_sure_and_hopeless_readings():
    for score in (.99, .5):
        assert _run(read("AB1234YA", score), [])[1] == []


def _steep(text, score, size=(60, 32)):
    seen = []

    def recognize_batch(crops):
        seen.extend(crop.size for crop in crops)
        return [read(text, score) for _ in crops]

    reader = SimpleNamespace(ocr=SimpleNamespace(recognize_batch=recognize_batch))
    predictions = [("", [], []), read("AB1234CD", .99)]
    PlateRecognizer._read_steep(reader, [Image.new("RGB", size), Image.new("RGB", size)], predictions)
    return predictions[0][0], seen


def test_steep_crop_is_stretched_and_read():
    assert _steep("CE1234OA", 1.) == ("CE1234OA", [(96, 32)])


def test_steep_reading_needs_high_confidence():
    assert _steep("CE1234OA", .9)[0] == ""


def test_square_and_wide_crops_are_not_stretched():
    assert _steep("CE1234OA", 1., (40, 32))[1] == []
    assert _steep("CE1234OA", 1., (100, 32))[1] == []
