import numpy as np
import pytest
from PIL import Image

from platefox.cnn import retry_original


def test_original_retry_preserves_order_and_skips_confident_rows(monkeypatch):
    pytest.importorskip("cv2")
    crop = Image.fromarray(np.tile(np.arange(128, dtype=np.uint8), (24, 1)))
    weak = np.tile([0.6, 0.4], (7, 1))
    strong = np.tile([0.99, 0.01], (7, 1))
    better = strong[:, ::-1]

    def predict(net, rows):
        assert len(rows) == 3
        return iter([[better], [weak], [weak]])

    monkeypatch.setattr("platefox.cnn.perspective", predict)
    flat = Image.new("L", (128, 24))
    result = list(retry_original(None, [crop, crop, flat], [[strong], [weak], [weak]]))
    for (actual,), expected in zip(result, [strong, better, weak], strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_vertical_retry_chooses_best_and_keeps_batch_order(monkeypatch):
    pytest.importorskip("cv2")
    crop = Image.fromarray(np.tile(np.arange(128, dtype=np.uint8), (24, 1)))
    strong = np.tile([0.999, 0.001], (7, 1))
    uncertain = np.tile([0.96, 0.04], (7, 1))
    better = np.tile([0.02, 0.98], (7, 1))
    best = np.tile([0.015, 0.985], (7, 1))

    def predict(net, rows):
        if not rows:
            return iter(())
        assert len(rows) == 3
        return iter([[better], [best], [uncertain]])

    monkeypatch.setattr("platefox.cnn.perspective", predict)
    result = list(
        retry_original(
            None, [crop] * 33, [[strong]] * 32 + [[uncertain]], trim_vertical=True
        )
    )
    assert all(row[0] is strong for row in result[:32])
    assert result[32][0] is best


def test_vote_requires_complete_text_majority():
    from platefox.cnn import _confirmed_vote

    primary = np.tile([0.99, 0.01], (7, 1))
    proposal = primary.copy()
    proposal[:2] = [0.01, 0.99]
    views = [proposal] * 8 + [primary] * 4
    updated = _confirmed_vote(primary, views)
    assert updated.argmax(-1).tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert _confirmed_vote(primary, views[:6]) is primary
    left, right = primary.copy(), primary.copy()
    left[0] = right[1] = [0.01, 0.99]
    split = [proposal] * 4 + [left] * 4 + [right] * 4
    assert _confirmed_vote(primary, split) is primary


def test_vote_reuses_views_within_crop_only(monkeypatch):
    pytest.importorskip("cv2")
    crop = Image.fromarray(np.tile(np.arange(128, dtype=np.uint8), (24, 1)))
    weak = np.tile([0.6, 0.4], (7, 1))
    calls = []

    def predict(net, rows):
        calls.append(len(rows))
        return iter([[weak]] * len(rows))

    monkeypatch.setattr("platefox.cnn.perspective", predict)
    result = list(
        retry_original(
            None, [crop, crop], [[weak], [weak]], trim_vertical=True, glyph_vote=True
        )
    )
    assert calls == [6, 4, 14]
    assert len(result) == 2
