"""Wide frames go to the detector as a larger picture without empty bars."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from platefox import PlateRecognizer
from platefox.cli import main
from platefox.preprocessing import wide_size, wide_tensor
from platefox.runtime import Network

CFG = {"size": [512, 512], "color": "GRAY", "scale": 1 / 255}


def test_only_wide_frames_change():
    assert wide_size(1920, 1080, 576, 512 * 512) == (576, 352, 0, 16)
    assert wide_size(1080, 1920, 576, 512 * 512) == (352, 576, 16, 0)
    assert wide_size(1600, 1200, 576, 512 * 512) is None
    assert wide_size(1000, 1000, 576, 512 * 512) is None


@pytest.mark.parametrize("shape", [(1080, 1920, 3), (1920, 1080, 3), (600, 800, 3), (90, 1000, 3)])
def test_transform_points_back_to_the_frame(shape):
    frame = np.zeros(shape, np.uint8)
    h, w = shape[:2]
    y, x = h // 2, w // 2
    frame[y - h // 20:y + h // 20, x - w // 20:x + w // 20] = 255
    data, (px, py, sx, sy) = wide_tensor(frame, CFG, 576)
    assert all(side % 32 == 0 for side in data.shape[1:])
    rows, cols = np.nonzero(data[0] > .9)
    assert abs((cols.mean() + .5 - px) / sx - x) < .01 * w
    assert abs((rows.mean() + .5 - py) / sy - y) < .03 * h


def test_mixed_shapes_keep_their_order():
    net = Network.__new__(Network)
    net.cfg = {"input": "image"}
    batches = []

    def run(_, feed):
        batches.append(feed["image"].shape)
        return [feed["image"].sum((1, 2, 3))]
    net.load = lambda: SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(shape=["N", 1, "H", "W"], type="tensor(float)", name="image")], run=run)
    items = [np.full((1, 2, s), i, np.float32) for i, s in enumerate((2, 2, 4, 2))]
    assert [float(o[0]) for o in net.run(items)] == [0, 4, 16, 12]
    assert batches == [(2, 1, 2, 2), (1, 1, 2, 4), (1, 1, 2, 2)]


@pytest.mark.parametrize("profile, side", [("ua-balanced", 576), ("ua-accurate", 576), ("ua-dashcam", 512),
                                           ("ua-1995", None)])
def test_profiles(profile, side):
    try:
        reader = PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True, device="cpu")
    except (FileNotFoundError, RuntimeError, ImportError):
        pytest.skip("Models are not installed")
    with reader:
        frames = [np.zeros((1080, 1920, 3), np.uint8), np.zeros((600, 800, 3), np.uint8)]
        assert reader.recognize(frames) == [[], []]
        assert reader.detector.net.wide == side

def test_doctor_runs_the_free_input(capsys):
    if not Path("local/hub-installed/ua-auto").is_dir():
        pytest.skip("Models are not installed")
    main(["doctor", "--model", "ua-auto", "--model-dir", "local/hub-installed"])
    assert "inference OK" in capsys.readouterr().out
