"""Check the optimized OpenCV preparation against original RGB and mask semantics."""

import numpy as np
import pytest
from PIL import Image

from platevision.preprocessing import read
from platevision.standard import rectify


@pytest.mark.parametrize("channels", [3, 4])
def test_bgr_view_to_rgb(channels):
    rng = np.random.default_rng(526)
    pixels = rng.integers(0, 256, (63, 160, channels), dtype=np.uint8)
    source = pixels[1:-1:2, ::-2]
    result = read(source)
    assert result.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(result), source[:, :, 2::-1])


@pytest.mark.parametrize("width", [128, 400, 514])
def test_plate_mask_threshold(width, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(83)
    rgb = rng.integers(0, 256, (70, width, 3), dtype=np.uint8)
    rgb[0, :3] = [[150, 255, 195], [150, 255, 196], [240, 255, 0]]
    image = Image.fromarray(rgb)
    gray = np.asarray(image.convert("L"))
    if width < 400:
        size = (400, round(70 * 400 / width))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)
        rgb = cv2.resize(rgb, size)
    _, expected = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    expected[rgb[:, :, 2].astype(np.int16) - rgb[:, :, 0] > 45] = 0
    original = cv2.findContours
    observed = []

    def capture(mask, *args):
        observed.append(mask.copy())
        return original(mask, *args)

    monkeypatch.setattr(cv2, "findContours", capture)
    rectify(image)
    np.testing.assert_array_equal(observed[0], expected)
