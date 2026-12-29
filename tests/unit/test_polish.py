"""Polish plates are a separate profile: other profiles keep their answers."""

import numpy as np
import pytest

from platefox.hub import PROFILES
from platefox.recognizer import PlateRecognizer
from platefox.types import Detection
from platefox.validator import PlateValidator


@pytest.mark.parametrize("text, kind", [
    ("WA12345", "standard"), ("WA1234C", "standard"), ("WA123CE", "standard"), ("WA1C234", "standard"),
    ("WA1CE23", "standard"), ("WPR12345", "standard"), ("WPRC123", "standard"), ("WPR12C3", "standard"),
    ("WPRCE12", "standard"), ("W1FOXY", "individual"),
    ("WPR12", None), ("KONIEC", None), ("WA1234O", None), ("1234567", None),
])
def test_polish_formats(text, kind):
    assert PlateValidator("PL").classify(text) == ("PL", kind)


def test_polish_rules_are_used_only_when_asked():
    assert PlateValidator().classify("WA12345") == (None, None)
    assert PlateValidator("UA").classify("WA12345") == ("UA", None)
    both = PlateValidator(extra=("PL",))
    assert both.classify("WA12345") == ("PL", "standard")
    assert both.classify("AA1234BB") == ("UA", "standard")


@pytest.mark.parametrize("text, expected", [
    ("WA12345", ("PL", "standard")), ("AA1234BB", ("UA", "standard")), ("KONIEC", None)])
def test_profile_answers_only_known_formats(text, expected):
    assert PROFILES["pl"] == ("detector-large", "polish")
    with PlateRecognizer(offline=True) as r:
        r._known_formats = True
        r.validator = PlateValidator(extra=("PL",))
        r.ocr.recognize_batch = lambda crops: [(text, [.99]*len(text), [])]
        out = r._predict([np.zeros((60, 200, 3), np.uint8)], [[Detection((10, 10, 190, 50), .9)]], 0.)[0]
    assert [(p.country, p.plate_type) for p in out] == ([expected] if expected else [])


@pytest.mark.parametrize("wider, expected", [
    ("AA1234CB", ("AA1234CB", "UA")),   # the box had cut the last letter
    ("AA1234C", ("AA1234C", "PL")),     # a real Polish plate
    ("AA1239CB", ("AA1234C", "PL")),    # a different text is no evidence
])
def test_cut_ukrainian_plate_is_not_polish(wider, expected):
    with PlateRecognizer(offline=True) as r:
        r._known_formats = True
        r.validator = PlateValidator(extra=("PL",))
        reads = iter(["AA1234C", wider, wider])
        r.ocr.recognize_batch = lambda crops: [(t, [.99]*len(t), []) for _, t in zip(crops, reads, strict=False)]
        out = r._predict([np.zeros((60, 200, 3), np.uint8)], [[Detection((10, 10, 190, 50), .9)]], 0.)[0]
    assert [(p.text, p.country) for p in out] == [expected]
