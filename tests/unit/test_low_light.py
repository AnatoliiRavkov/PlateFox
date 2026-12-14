from typing import ClassVar

import numpy as np
import pytest

pytest.importorskip("cv2")

from PIL import Image

from platefox.detector import PlateDetector, low_light


def test_low_light_only_for_dim_frames_and_keeps_shape():
    dark = np.full((40, 60, 3), 30, np.uint8)
    dark[10:20, 10:40] = 60
    assert low_light(np.full((40, 60, 3), 150, np.uint8)) is None
    out = low_light(dark)
    assert out.shape == dark.shape and out.dtype == np.uint8
    assert out[15, 20].mean() > dark[15, 20].mean()
    assert dark[0, 0, 0] == 30  # input untouched
    pil = low_light(Image.fromarray(dark))
    assert isinstance(pil, Image.Image) and pil.size == (60, 40)


class Network:
    cfg: ClassVar[dict] = {"decoder": "packed", "size": [256, 256], "color": "GRAY",
                           "layout": "NCHW", "scale": 1/255}

    def __init__(self):
        self.calls = []

    def run(self, inputs):
        self.calls.append(len(inputs))
        out = []
        for data in inputs:
            lifted = set(np.unique(np.round(data * 255)).tolist()) != {20., 90.}
            rows = [[100, 100, 140, 120, .7 if lifted else .2],   # confirmed
                    [10, 10, 40, 30, .9 if lifted else .01]]       # unsupported
            out.append([np.array(rows, np.float32)])
        return out


def test_retry_requires_original_support_and_averages_scores():
    frame = np.full((256, 256, 3), 20, np.uint8)
    frame[::7] = 90
    net = Network()
    det = PlateDetector(net)
    [group] = det.detect_low_light([frame])
    assert [d.bbox for d in group] == [(100, 100, 140, 120)]
    assert group[0].confidence == pytest.approx(.45)
    assert net.calls == [1, 1]
    # Same result when original proposals are not precomputed.
    net.calls.clear()
    [again] = det.retry_low_light([frame], [[]])
    assert [(d.bbox, d.confidence) for d in again] == [(d.bbox, d.confidence) for d in group]
    assert net.calls == [2]


def test_bright_frames_skip_retry():
    net = Network()
    det = PlateDetector(net)
    frame = np.full((256, 256, 3), 200, np.uint8)
    assert det.detect_low_light([frame]) == det.detect_batch([frame])
    assert det.retry_low_light([frame], [[]]) == [[]]
