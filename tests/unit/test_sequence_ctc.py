from typing import ClassVar

import numpy as np

from platevision.ocr import PlateOCR


def test_sequence_ctc_preserves_repeats_and_empty_positions(monkeypatch):
    class Network:
        cfg: ClassVar[dict] = {
            "decoder": "ctc",
            "alphabet": "A1_",
            "pad": "_",
            "preprocessing": "sequence_tensor",
            "views": 5,
        }

        def run(self, inputs):
            assert len(inputs) == 10
            for i in range(len(inputs)):
                tokens = [0, 0, 2, 0, 1, 2] if i < 5 else [1, 2, 1, 2, 0, 2]
                yield [np.eye(3, dtype=np.float32)[tokens]]

    monkeypatch.setattr("platevision.standard.sequence_tensor", lambda x: x)
    row = np.zeros((1, 24, 128), np.float32)
    result = PlateOCR(Network()).recognize_batch([row, None, row])
    assert [item[0] for item in result] == ["AA1", "", "11A"]
    assert [len(item[1]) for item in result] == [3, 0, 3]


def test_blank_weight_normalizes_scores_without_mutation():
    import pytest

    from platevision.ocr import weighted_ctc

    probs = np.array([[0.4, 0.6], [0.01, 0.99], [0.9, 0.1]])
    original = probs.copy()
    assert weighted_ctc(probs, "A_", 1)[0] == "A"
    text, scores, _ = weighted_ctc(probs, "A_", 1, 0.25)
    assert text == "AA"
    assert scores == pytest.approx([0.4 / 0.55, 0.9 / 0.925])
    np.testing.assert_array_equal(probs, original)
    for weight in (0, -1, np.nan):
        with pytest.raises(ValueError):
            weighted_ctc(probs, "A_", 1, weight)
