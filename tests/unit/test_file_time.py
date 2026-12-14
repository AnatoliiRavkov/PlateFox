from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from platevision.stream import frames, stream
from platevision.types import PlateResult


def test_file_sampling_and_reuse(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "timing.mkv"
    with av.open(str(path), "w") as container:
        encoder = container.add_stream("ffv1", rate=24)
        encoder.width, encoder.height = 80, 48
        encoder.pix_fmt = "bgr0"
        for index in range(144):
            pixels = np.full((48, 80, 3), 30 if index < 72 else 40, np.uint8)
            container.mux(
                encoder.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24"))
            )
        container.mux(encoder.encode())
    times = [t for t, _ in frames(path, fps=5, with_time=True)]
    assert len(times) == 30
    assert times[::5] == pytest.approx(list(range(6)), abs=0.001)
    reader = Mock(stop=Event())
    reader.recognize.return_value = [
        PlateResult(
            "TEST",
            "TEST",
            0.9,
            1.0,
            0.9,
            None,
            None,
            None,
            (0, 0, 50, 12),
            None,
            [0.9],
            [],
            False,
            1.0,
        )
    ]
    results = list(
        stream(reader, path, fps=5, deduplication_seconds=2, reuse_identical=True)
    )
    assert reader.recognize.call_count == 2
    assert [r.track_id for r in results] == [1, 1, 1]
    reader.recognize.reset_mock()
    assert len(list(stream(reader, path, fps=5, deduplication_seconds=2))) == 3
    assert reader.recognize.call_count == 30
