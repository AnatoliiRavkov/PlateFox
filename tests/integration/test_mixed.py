import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from platevision import PlateRecognizer


def test_mixed_network_offline():
    pytest.importorskip("cv2")
    im = np.full((90, 160, 3), 255, np.uint8)
    im[12:78, 20:33] = 0
    im[12:78, 110:123] = 0
    with PlateRecognizer(offline=True) as reader:
        assert reader.mixed is None
        reader.recognize_ua_word(im, digits=True)
        assert len(reader.mixed.cfg["alphabet"]) == 43
        assert reader.letters is None
        assert reader.mixed.session is not None
    assert reader.mixed.session is None


def test_mixed_font():
    root = os.environ.get("PLATEVISION_FONTS")
    if not root:
        pytest.skip("Requires benchmark font")
    im = Image.new("RGB", (470, 110), "white")
    font = ImageFont.truetype(str(Path(root) / "ibmplexsans.ttf"), 90)
    font.set_variation_by_axes([400, 95])
    for i, c in enumerate("КИЇВ7"):
        ImageDraw.Draw(im).text(
            (55 + i * 90, 88), c, fill="black", anchor="ms", font=font
        )
    with PlateRecognizer(offline=True) as reader:
        p = reader.recognize_ua_word(np.asarray(im), digits=True)
        assert p.text == "КИЇВ7"
        assert "КИЇ87" in p.alternatives
        assert len(p.char_confidences) == 5
