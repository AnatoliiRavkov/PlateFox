import numpy as np
import pytest
from PIL import Image

from platevision.cnn import retry_original


def test_original_retry_preserves_order_and_skips_confident_rows(monkeypatch):
    pytest.importorskip("cv2")
    crop = Image.fromarray(np.tile(np.arange(128, dtype=np.uint8), (24, 1)))
    weak = np.tile([0.6, 0.4], (7, 1))
    strong = np.tile([0.99, 0.01], (7, 1))
    better = strong[:, ::-1]

    def predict(net, rows):
        assert len(rows) == 3
        return iter([[better], [weak], [weak]])

    monkeypatch.setattr("platevision.cnn.perspective", predict)
    flat = Image.new("L", (128, 24))
    result = list(retry_original(None, [crop, crop, flat], [[strong], [weak], [weak]]))
    for (actual,), expected in zip(result, [strong, better, weak], strict=True):
        np.testing.assert_array_equal(actual, expected)
