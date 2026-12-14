import numpy as np
import pytest

from training.compact_light import adverse_crop


def test_adverse_seed_and_exposure():
    pytest.importorskip("cv2")
    source = np.full((160, 240, 3), 200, np.uint8)
    original = source.copy()
    result = adverse_crop(source, 83)
    assert result.dtype == source.dtype and result.shape == source.shape
    assert 0 < result.mean() < source.mean()
    assert result.std() > 0
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(result, adverse_crop(source, 83))
    assert not np.array_equal(result, adverse_crop(source, 84))


def test_motion_spreads_vertical_edge():
    pytest.importorskip("cv2")
    source = np.zeros((160, 240, 3), np.uint8)
    source[:, 120:] = 255
    result = adverse_crop(source, 11)
    assert result[:, 119].mean() > result[:, 100].mean() + 10
