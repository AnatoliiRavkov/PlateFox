"""The optional INT8 networks for ua-balanced and ua-auto."""
import numpy as np
import pytest

from platefox import PlateRecognizer
from platefox.hub import catalog
from platefox.recognizer import INT8_PROFILES


def reader(profile, **options):
    pytest.importorskip("cv2")
    try:
        return PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True, **options)
    except FileNotFoundError:
        pytest.skip("Models are not installed")


def test_catalog_keeps_the_contract_of_the_source_networks():
    quick = catalog("ua-int8")
    usual = catalog("ua-balanced")
    for role, source in (("detector-large-int8", "detector-large"), ("road-int8", "road")):
        assert quick[role]["parent_sha256"] == usual[source]["sha256"]
        assert quick[role]["sha256"] != usual[source]["sha256"]
        for key in ("alphabet", "color", "decoder", "input", "outputs", "scale", "size", "format"):
            assert quick[role][key] == usual[source][key]


@pytest.mark.parametrize("model", ["synthetic", "ua-nano", "ua-accurate", "ua-dashcam", ("a.json", "b.json")])
def test_other_models_are_refused(model, tmp_path):
    with pytest.raises(ValueError, match="int8"):
        PlateRecognizer(model=model, int8=True, model_dir=tmp_path, offline=True)


def test_weights_are_published():
    for cfg in catalog("ua-int8").values():
        assert cfg["license"] == "CC-BY-4.0"
        assert cfg["source"].endswith("/ua-models-v9/" + cfg["file"])


@pytest.mark.parametrize("profile", INT8_PROFILES)
def test_only_the_option_switches_networks(profile):
    with reader(profile, device="cpu") as usual, reader(profile, device="cpu", int8=True) as quick:
        assert "int8" not in usual.detector.net.path.name + usual.ocr.net.path.name
        assert "int8" in quick.detector.net.path.name and "int8" in quick.ocr.net.path.name
        assert quick.detector.net.wide == usual.detector.net.wide == 576
        frames = [np.zeros((1080, 1920, 3), np.uint8), np.zeros((600, 800, 3), np.uint8)]
        assert quick.recognize(frames) == [[], []]
        assert quick.detector.net.wide == 576


def test_accelerators_keep_the_usual_networks(monkeypatch):
    monkeypatch.setattr("platefox.recognizer.provider", lambda device: "CUDAExecutionProvider")
    with reader("ua-balanced", device="cpu", int8=True) as r:
        assert "int8" not in r.detector.net.path.name + r.ocr.net.path.name
