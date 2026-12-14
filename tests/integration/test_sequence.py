import json
import random

import numpy as np
import pytest
from PIL import Image

from platevision import PlateRecognizer
from platevision.cli import main
from training.generate import render


def test_sequence_independent_of_segmentation(monkeypatch):
    cv2 = pytest.importorskip("cv2")

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected component segmentation")

    monkeypatch.setattr(cv2, "connectedComponentsWithStats", forbidden)
    blank = Image.new("RGB", (520, 112), "white")
    texts = ["AA0000BB", "KA0013BM", "BH1234CE", "AA1111AA"]
    images = [render(text, random.Random(4)) for text in texts]
    with PlateRecognizer(ua_sequence=True, offline=True) as reader:
        assert reader.recognize_plate(np.asarray(blank)) is None
        predictions = reader.ocr.recognize_batch(images + [blank] + images)
        assert [p[0] for p in predictions] == texts + [""] + texts
        assert all(len(p[1]) == len(p[0]) for p in predictions)
        assert reader.detector.net.session is None


def test_sequence_cli(tmp_path):
    pytest.importorskip("cv2")
    crop = tmp_path / "plate.png"
    output = tmp_path / "prediction.json"
    render("AA1234BB", random.Random(4)).save(crop)
    main(
        ["recognize", str(crop), "--cropped", "--ua-sequence", "--output", str(output)]
    )
    assert json.loads(output.read_bytes())[0]["text"] == "AA1234BB"


def test_reject_multiple_readers():
    with pytest.raises(ValueError, match="Choose one"):
        PlateRecognizer(ua_sequence=True, ua_standard=True)
