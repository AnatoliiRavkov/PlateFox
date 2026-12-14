import numpy as np
import pytest

from platefox.contours import estimate
from platefox.geometry import PlateRectifier
from platefox.preprocessing import read
from platefox.types import Detection


def test_observed_corners_and_local_warp():
    cv2 = pytest.importorskip("cv2")
    image = np.zeros((360, 640, 3), np.uint8)
    truth = np.int32([[130, 125], [414, 84], [422, 154], [140, 195]])
    cv2.fillConvexPoly(image, truth, (245, 240, 220))
    box = (130, 84, 423, 196)
    corners = estimate(image, box)
    assert np.max(np.abs(np.asarray(corners) - truth)) <= 3
    det = Detection(box, 0.94, corners)
    rect = PlateRectifier(0.04)
    assert np.array_equal(rect.crop(image, det), rect.crop(read(image), det))


def test_blank_and_degenerate_fallback():
    pytest.importorskip("cv2")
    image = np.zeros((160, 320, 3), np.uint8)
    box = (20, 20, 290, 90)
    assert estimate(image, box) is None
    assert PlateRectifier().crop(image, Detection(box, 0.9, [(20, 20)] * 4)).size == (
        270,
        70,
    )


@pytest.mark.parametrize("padding", [0, 0.1])
def test_local_warp_at_edge_matches_pillow(padding):
    pytest.importorskip("cv2")
    frame = np.random.default_rng(7).integers(0, 256, (72, 120, 3), dtype=np.uint8)
    det = Detection(
        (1, 3, 114, 65), 0.95, [(2.5, 6.2), (111.8, 3.2), (114.3, 59.7), (1.2, 64.8)]
    )
    rect = PlateRectifier(padding)
    np.testing.assert_array_equal(rect.crop(frame, det), rect.crop(read(frame), det))
