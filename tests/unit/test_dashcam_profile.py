"""ua-dashcam presets: road tiles and a strict threshold, both overridable."""
from pathlib import Path

import pytest

from platefox import PlateRecognizer
from platefox.cli import main
from platefox.hub import PROFILES, catalog
from platefox.model_manager import ModelManager

HUB = Path("local/hub-installed")
ROAD = HUB / catalog("ua-dashcam")["road"]["sha256"]
installed = pytest.mark.skipif(not ROAD.exists(), reason="Local unpublished weights required")


def reader(**kw):
    pytest.importorskip("cv2")
    return PlateRecognizer(model_dir=HUB, offline=True, device="cpu", **kw)


def test_profiles_with_the_larger_ocr():
    assert [n for n, roles in PROFILES.items() if "road" in roles] == ["ua-balanced", "ua-accurate", "ua-auto", "ua-dashcam"]
    assert PROFILES["ua-nano"] == ("detector", "modern")


def test_profiles_with_the_larger_detector():
    assert [n for n, roles in PROFILES.items() if "detector-large" in roles] == ["ua-balanced", "ua-auto", "pl"]
    assert all(("detector" in roles) != ("detector-large" in roles) for roles in PROFILES.values())
    cfg = catalog("ua-balanced")["detector-large"]
    assert cfg["license"] == "CC-BY-4.0" and cfg["source"].endswith("/ua-models-v6/platefox-ua-detector-large-v1.onnx")


def test_unpublished_weights_are_never_downloaded(tmp_path, monkeypatch, capsys):
    cfg = catalog("ua-dashcam")["road"]
    if cfg["license"] != "LicenseRef-Pending":
        pytest.skip("Weights are published")
    monkeypatch.setattr("platefox.hub.catalog", lambda name: {"road": cfg})
    monkeypatch.setattr("platefox.model_manager.urlopen", lambda *a, **kw: pytest.fail("Unexpected network"))
    with pytest.raises(FileNotFoundError, match="pending"):
        ModelManager(tmp_path, auto_download=True).install_profile("ua-dashcam")
    main(["models", "list"])
    lines = [x for x in capsys.readouterr().out.splitlines() if "not published" in x]
    assert [x.split()[0] for x in lines] == ["ua-dashcam"]


def test_default_threshold_is_unchanged():
    with PlateRecognizer() as r:
        assert r.threshold == .7 and r.detector.tile is None


@installed
def test_presets():
    with reader(model="ua-dashcam") as r:
        assert r.threshold == .98 and r.weak_box_ocr == .98
        assert r.detector.tile == 720 and tuple(r.detector.roi) == (0, .28, 1, .94)
        assert [w[0] for w in r.detector._windows(1920, 1080)] == [0, 0, 600, 1200]


@installed
def test_explicit_values_win():
    with reader(model="ua-dashcam", recognition_threshold=.7, tile_size=960, tile_roi=(0, 0, 1, 1),
                weak_box_ocr=1.) as r:
        assert r.threshold == .7 and r.weak_box_ocr == 1.
        assert r.detector.tile == 960 and tuple(r.detector.roi) == (0, 0, 1, 1)
        assert r.detector.stride == .75


@installed
def test_accurate_profile_is_stricter_by_default():
    with reader(model="ua-accurate") as r:
        assert r.threshold == .9
    with reader(model="ua-accurate", recognition_threshold=.7) as r:
        assert r.threshold == .7
