"""Table and histogram shortcuts for 8-bit crops give the same numbers as the plain formulas."""
import numpy as np
import pytest

pytest.importorskip("cv2")
from platefox.fields import _layouts, _levels
from platefox.preprocessing import byte_levels, ink_map


def images(count=300):
    rng = np.random.default_rng(3)
    for _ in range(count):
        h, w = rng.integers(1, 60, 2)
        yield rng.integers(0, rng.integers(1, 257), (h, w), np.uint8)


@pytest.mark.parametrize("low, high", [(5, 95), (7, 90), (5, 90), (0, 100)])
def test_levels_equal_numpy_percentiles(low, high):
    for gray in images():
        np.testing.assert_allclose(byte_levels(gray, low, high), np.percentile(gray, [low, high]), rtol=0, atol=1e-9)


def test_ink_map_equals_the_formula():
    for gray in images():
        low, high = byte_levels(gray, 5, 95)
        want = np.clip((high - gray.astype(np.float32)) / max(1, high - low), 0, 1)
        np.testing.assert_allclose(ink_map(gray, high, max(1, high - low)), want, rtol=0, atol=1e-6)


def test_part_of_a_larger_picture():
    gray = np.random.default_rng(1).integers(0, 256, (160, 240), np.uint8)
    part = gray[20:61, 35:90]
    np.testing.assert_allclose(byte_levels(part, 7, 90), np.percentile(part, [7, 90]), rtol=0, atol=1e-9)
    assert ink_map(part, 200, 100).shape == part.shape


def test_field_rows_keep_their_values():
    import cv2
    gray = np.random.default_rng(2).integers(40, 220, (160, 240), np.uint8)
    low, high = _levels(gray[:, 35:225])
    ink = np.clip((high - gray.astype(np.float32)) / max(25, high - low), 0, 1).astype(np.float32)
    row = next(_layouts(gray))
    assert row.shape == (1, 24, 128) and row.dtype == np.float32
    np.testing.assert_allclose(row[0, :, :34], cv2.resize(ink[2:77, 40:120], (34, 24), interpolation=cv2.INTER_AREA),
                               rtol=0, atol=1e-6)
