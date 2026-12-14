from typing import ClassVar

import numpy as np

from platefox.detector import PlateDetector


def test_zoom_batch_offsets_and_threshold():
    class Network:
        cfg: ClassVar[dict] = {"decoder": "packed", "size": [256, 256], "color": "GRAY",
               "layout": "NCHW", "scale": 1/255}

        def run(self, inputs):
            if len(inputs) == 2:
                return [[np.array([[120, 124, 136, 132, score]])] for score in (.8, .2)]
            assert len(inputs) == 1
            return [[np.array([[112, 120, 144, 136, .9, 112, 120, 144, 120,
                                144, 136, 112, 136], [0, 0, 10, 10, .99, 0, 0,
                                10, 0, 10, 10, 0, 10]])]]

    frames = [np.zeros((256, 256, 3), np.uint8)] * 2
    first, second = PlateDetector(Network()).detect_zoom(frames)
    fast = PlateDetector(Network(), zoom_threshold=.25).detect_zoom(frames)
    assert fast == [first, []]
    assert len(first) == len(second) == 1
    assert first[0].confidence == .8
    assert second[0].confidence == .9
    assert second[0].bbox == (120, 124, 136, 132)
    assert second[0].corners[0] == (120, 124)


def test_zoom_merge_does_not_mutate_baseline():
    from platefox.types import Detection

    detector = PlateDetector(None)
    base = [[]]
    d = Detection((10, 20, 30, 40), .7)
    candidates = [[(.55, d)]]
    assert detector._merge_zoom(base, candidates, .55, .7) == [[d]]
    assert detector._merge_zoom(base, candidates, .6, .7) == [[]]
    assert detector._merge_zoom(base, candidates, .55, .8) == [[]]
    assert base == [[]]
