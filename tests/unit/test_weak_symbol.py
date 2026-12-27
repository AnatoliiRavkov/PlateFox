"""A text with one very unsure symbol is not returned by the Ukrainian profiles."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from platefox import PlateRecognizer
from platefox.types import Detection


@pytest.mark.parametrize(("weakest", "profile", "threshold", "kept"), [
    (.3, True, .7, False),
    (.6, True, .7, True),
    (.3, False, .7, True),  # other readers are not changed
    (.3, True, .2, True),  # the caller asked for weak texts
])
def test_text_with_a_weak_symbol(monkeypatch, weakest, profile, threshold, kept):
    with PlateRecognizer(preprocessing="opencv", recognition_threshold=threshold) as reader:
        reader._margin_retry = profile
        monkeypatch.setattr(reader.ocr, "recognize_batch",
                            lambda crops: [("AA1234BB", [.99] * 7 + [weakest], [[] for _ in range(8)]) for _ in crops])
        found, = reader._predict([np.full((200, 500, 3), 255, np.uint8)], [[Detection((20, 20, 420, 110), .9)]], 0)
        assert bool(found) is kept
