import random

import numpy as np
import pytest
from PIL import Image

from platevision import PlateRecognizer
from training.generate import render


def test_ua_standard_offline_batch():
    pytest.importorskip("cv2")
    texts = ["AA1234BB", "BH1234CE", "KA0013BM"]
    images = [render(text, random.Random(4)) for text in texts]
    blank = Image.new("RGB", (160, 40), "white")
    with PlateRecognizer(ua_standard=True, offline=True) as reader:
        assert reader.recognize_plate(np.asarray(blank)) is None
        preds = reader.ocr.recognize_batch([images[0], blank, *images[1:]])
        assert [p[0] for p in preds] == [texts[0], "", *texts[1:]]
        result = reader.recognize_plate(np.asarray(images[0])[:, :, ::-1])
        assert result.text == texts[0]
        assert len(result.char_confidences) == 8
        assert reader.detector.net.session is None


def test_ua_standard_skips_global_weights(tmp_path, monkeypatch):
    from platevision.model_manager import ModelManager

    manager = ModelManager(tmp_path)
    calls = []
    monkeypatch.setattr(manager, "fetch", lambda *args: calls.append(args))
    paths = manager.upstream("balanced", detector_only=True)
    assert len(calls) == len(paths) == 1
    assert paths[0].name == "detector.json"
    assert not (paths[0].parent / "ocr.json").exists()
