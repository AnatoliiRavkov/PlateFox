from time import perf_counter
from unittest.mock import Mock

import numpy as np
import pytest

from platevision import PlateRecognizer
from platevision.types import PlateResult


def plate(x, confidence):
    return PlateResult(
        "TEST",
        "TEST",
        confidence,
        1.0,
        confidence,
        None,
        None,
        None,
        (x, 0, x + 100, 70),
        None,
        [],
        [],
        False,
        0.0,
    )


def test_selective_fallback_keeps_neighbors_and_batch_indices():
    frames = [np.zeros((20, 20, 3), np.uint8) for _ in range(3)]
    strong, weak, better = plate(200, 0.99), plate(0, 0.8), plate(5, 0.97)
    backup = Mock()
    backup.recognize_batch.return_value = [[plate(400, 0.99), better], [plate(0, 0.92)]]
    with PlateRecognizer(model="synthetic", fallback=backup) as reader:
        results = [[strong], [weak, strong], []]
        reader._fallback_batch(frames, results, perf_counter())
        assert results[0] == [strong]
        assert results[1] == [better, strong]
        assert len(results[2]) == 1
        selected = backup.recognize_batch.call_args.args[0]
        assert (
            len(selected) == 2 and selected[0] is frames[1] and selected[1] is frames[2]
        )
    backup.close.assert_not_called()


def test_fallback_threshold_and_no_match():
    with pytest.raises(ValueError):
        PlateRecognizer(fallback_threshold=1.2)
    backup = Mock()
    backup.recognize_batch.return_value = [[plate(300, 1.0), plate(0, 0.71)]]
    with PlateRecognizer(model="synthetic", fallback=backup) as reader:
        weak = plate(0, 0.8)
        results = [[weak]]
        reader._fallback_batch([None], results, perf_counter())
        assert results == [[weak]]
