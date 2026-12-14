import os
from pathlib import Path

import pytest
from PIL import Image

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.cyrillic import lower_pair


def test_no_letters_on_blank_crop():
    pytest.importorskip("cv2")
    assert not lower_pair(Image.new("RGB", (120, 100), "white"))


def test_cyrillic_pair_and_latin_preservation():
    cache = os.getenv("PLATEVISION_ROAD_CACHE")
    photos = os.getenv("PLATEVISION_UA_DATA")
    if not cache or not photos:
        pytest.skip("Requires cached public photos and road models")
    rows = [r for r in dataset(Path(photos), False) if r[0] in {"28.jpeg", "29.jpeg"}]
    assert len(rows) == 2
    with PlateRecognizer(
        model="balanced",
        model_dir=cache,
        offline=True,
        preprocessing="opencv",
        ua_stacked=True,
        ua_cyrillic=True,
    ) as reader:
        for _, _, label, data in rows:
            (plate,) = reader.recognize(data)
            assert plate.text == label
            assert len(plate.char_confidences) == len(label)
            if label.endswith("ЖЦ"):
                assert plate.alternatives
                assert plate.text not in plate.alternatives
