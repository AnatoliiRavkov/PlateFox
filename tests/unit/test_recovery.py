import itertools
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from platefox.detector import tile_starts
from platefox.preprocessing import recover_frame, restore_crop
from platefox.stream import stream


def test_tiling_avoids_partial_edge():
    assert tile_starts(960, 576) == [0, 384]
    assert tile_starts(576, 576) == [0]
    assert tile_starts(300, 576) == [0]
    assert tile_starts(1920, 720) == [0, 400, 800, 1200]
    assert tile_starts(1920, 720, .84) == [0, 600, 1200]
    starts = tile_starts(1920, 640)
    assert starts[-1] == 1280
    assert all(0 < b - a <= 480 for a, b in itertools.pairwise(starts))


def test_recovery_copy():
    pytest.importorskip("cv2")
    frame = np.full((50, 120, 3), 34, np.uint8)
    bright = recover_frame(frame)
    assert bright.mean() > frame.mean() and frame.max() == 34
    assert recover_frame(bright) is bright
    assert np.array_equal(restore_crop(Image.fromarray(frame), 2), frame)


def test_live_skip_conversion(monkeypatch):
    items = [Mock() for _ in range(3)]

    def feed(*args, **kwargs):
        assert kwargs["defer_conversion"]
        yield from items

    monkeypatch.setattr("platefox.stream.latest", feed)
    monkeypatch.setattr("platefox.stream.monotonic", lambda: 1.0)
    reader = Mock(stop=Event())
    reader.recognize.return_value = []
    assert list(stream(reader, "rtsp://example.invalid", fps=5)) == []
    items[0].to_ndarray.assert_called_once_with(format="bgr24")
    for frame in items[1:]:
        frame.to_ndarray.assert_not_called()
