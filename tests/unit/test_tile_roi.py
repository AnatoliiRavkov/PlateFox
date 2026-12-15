from typing import ClassVar

import numpy as np
import pytest

from platefox.detector import PlateDetector


class Fake:
    """Report one plate at the center of every network input."""
    cfg: ClassVar = {"decoder": "end2end", "size": [64, 64], "layout": "NCHW", "color": "RGB", "scale": 1 / 255,
                     "format": "xyxy_score"}

    def run(self, inputs):
        self.count = len(inputs)
        return [[np.array([[24., 28., 40., 36., .9]], np.float32)] for _ in inputs]


def windows(**kw):
    return PlateDetector(Fake(), **kw)._windows(1920, 1080)


def test_windows_without_roi_are_unchanged():
    assert windows() == [(0, 0, 1920, 1080)]
    assert windows(tile_size=960) == [(x, y, x + 960, y + 960) for y in (0, 120) for x in (0, 480, 960)]


def test_roi_adds_whole_frame_and_limits_tiles():
    got = windows(tile_size=720, tile_roi=(0, .25, 1, .9))
    assert got[0] == (0, 0, 1920, 1080)
    assert len(got) > 1
    assert all(t >= 270 and b <= 972 for _, t, _, b in got[1:])
    assert got[1][0] == 0 and got[-1][2] == 1920


def test_boxes_return_to_frame_coordinates():
    net = Fake()
    found = PlateDetector(net, tile_size=720, tile_roi=(.5, .25, 1, 1)).detect_batch(
        [np.zeros((1080, 1920, 3), np.uint8)])[0]
    assert net.count == len(PlateDetector(net, tile_size=720, tile_roi=(.5, .25, 1, 1))._windows(1920, 1080))
    centers = {((d.bbox[0] + d.bbox[2]) // 2, (d.bbox[1] + d.bbox[3]) // 2) for d in found}
    assert (960, 540) in centers
    assert any(abs(x - 1320) <= 1 and abs(y - 630) <= 1 for x, y in centers)


@pytest.mark.parametrize("kw", [{"tile_roi": (0, 0, 1, 1)}, {"tile_size": 640, "tile_roi": (0, .5, 1, .5)},
                                {"tile_size": 640, "tile_roi": (0, 0, 2, 1)}])
def test_invalid_roi(kw):
    with pytest.raises(ValueError):
        PlateDetector(Fake(), **kw)
