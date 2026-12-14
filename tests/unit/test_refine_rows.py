"""Check that retries only affect low-confidence rows in a mixed batch."""

import numpy as np
import pytest

from platevision import cnn


def test_refine_rows_preserves_order(monkeypatch):
    pytest.importorskip("cv2")
    rows = [np.full((1, 24, 128), i, np.float32) for i in range(6)]

    def initial(net, group):
        for i in range(len(group)):
            yield [np.array([[0.99, 0.01] if i == 2 else [0.6, 0.4]])]

    def retry(net, variants):
        for image in variants:
            assert image[0, 12, 64] != 2
            yield [np.array([[0.1, 0.9]])]

    monkeypatch.setattr(cnn, "perspective", initial)
    monkeypatch.setattr(cnn, "ensemble", retry)
    assert [p.argmax() for (p,) in cnn.refine_rows(None, rows)] == [1, 1, 0, 1, 1, 1]
    assert list(cnn.refine_rows(None, [])) == []


def test_adaptive_rows_only_retries_weak_glyphs(monkeypatch):
    class Net:
        def run(self, rows):
            for i in rows:
                yield [
                    np.array([[1.0, 0.0], [0.6, 0.4] if i in (1, 32) else [0.0, 1.0]])
                ]

    seen = []

    def retry(net, rows):
        seen.extend(rows)
        for _ in rows:
            yield [np.eye(2)]

    monkeypatch.setattr(cnn, "refine_rows", retry)
    outputs = list(cnn.adaptive_rows(Net(), list(range(35)), 0.99))
    assert seen == [1, 32]
    assert len(outputs) == 35
    assert all(np.array_equal(p, np.eye(2)) for (p,) in outputs)
    assert list(cnn.adaptive_rows(Net(), [], 0.99)) == []
    with pytest.raises(ValueError):
        list(cnn.adaptive_rows(Net(), [0], 1.1))
