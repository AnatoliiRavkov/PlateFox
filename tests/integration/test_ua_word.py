import os

import numpy as np
import pytest

from benchmarks.ua_extra import fixtures
from platevision import PlateRecognizer


def test_word_skip_blank_and_close():
    pytest.importorskip("cv2")
    image = np.full((80, 300, 3), 255, dtype=np.uint8)
    with PlateRecognizer(offline=True) as reader:
        assert reader.recognize_ua_word(image) is None
        assert reader.letters is None
    with pytest.raises(RuntimeError):
        reader.recognize_ua_word(image)


def test_custom_illustration_and_photos():
    cache = os.getenv("PLATEVISION_EXTRA_CACHE")
    models = os.getenv("PLATEVISION_ROAD_CACHE")
    if not cache or not models:
        pytest.skip("Set public extra fixture and model caches")
    photos, word = fixtures(cache)
    with PlateRecognizer(
        model="balanced", model_dir=models, offline=True, return_crop=True
    ) as reader:
        p = reader.recognize_ua_word(word)
        assert p.text == "ПЕТРО"
        assert len(p.char_confidences) == 5
        assert p.crop.shape[:2] == (p.bbox[3], p.bbox[2])
        assert not reader.ua_cyrillic
        for path, label in photos:
            assert [r.text for r in reader.recognize(path)] == [label]
