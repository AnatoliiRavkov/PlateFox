"""ua-auto rereads a UA-1995 text only while it could still be chosen."""
from types import SimpleNamespace

import numpy as np
import pytest

import platefox.standard
from platefox.ocr import PlateOCR

ALPHABET = "ABCEHIKMOPTX0123456789"


def output(text, sure):
    p = np.full((len(text), len(ALPHABET)), (1 - sure) / (len(ALPHABET) - 1), np.float32)
    p[range(len(text)), [ALPHABET.index(c) for c in text]] = sure
    return p


def network(text, sure, slots, **cfg):
    calls = []

    def run(items):
        calls.append(len(items))
        return iter([[output(text, sure)] for _ in items])

    return SimpleNamespace(run=run, calls=calls, cfg={"decoder": "ua_cnn", "alphabet": ALPHABET, "size": [128, 24],
                                                      "slots": slots, **cfg})


@pytest.mark.parametrize(("sure", "legacy_calls"), [(.99, 1), (.6, 2)])
def test_sure_modern_text_skips_the_reread(monkeypatch, sure, legacy_calls):
    monkeypatch.setattr(platefox.standard, "sequence_tensor", lambda crop: crop)
    modern = network("AA1234BB", sure, "LLDDDDLL", perspective_retry=True)
    legacy = network("12345AB", .5, "DDDDDLL")
    result = PlateOCR(modern, legacy=legacy).recognize_batch([np.zeros((1, 24, 128), np.float32), None])
    assert result[0][0] == "AA1234BB"
    assert "12345AB" in result[0][2]  # still offered as an alternative
    assert result[1] == ("", [], [])
    assert len(legacy.calls) == legacy_calls
    assert modern.calls[0] == 5
    assert modern.calls.count(5) == 1  # the five views are read once
