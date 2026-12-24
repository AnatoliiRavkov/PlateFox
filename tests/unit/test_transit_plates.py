"""White-on-red transit plates (12 AB 3456): color check, inverted reading, weak boxes."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from platefox.cli import main
from platefox.detector import Detection
from platefox.hub import EXTRAS, PROFILES, catalog
from platefox.preprocessing import flatten_plate, red_corners, red_plate
from platefox.recognizer import PlateRecognizer


def crop(color, size=(120, 30)):
    return Image.new("RGB", size, color)


@pytest.mark.parametrize(("color", "expected"), [
    ((205, 40, 80), True), ((90, 20, 30), True), ((230, 230, 230), False),
    ((240, 200, 60), False), ((235, 150, 40), False), ((40, 60, 160), False), ((25, 10, 10), False)])
def test_red_background(color, expected):
    assert red_plate(crop(color)) is expected


@pytest.mark.parametrize(("color", "expected"), [
    ((60, 45, 48), True), ((200, 165, 172), True), ((230, 230, 230), False),
    ((240, 200, 60), False), ((235, 150, 40), False), ((40, 60, 160), False)])
def test_loose_red_check_accepts_dark_and_pale_plates(color, expected):
    assert not red_plate(crop(color))
    assert red_plate(crop(color), .25, 8, .08) is expected
    seen = []
    reader = SimpleNamespace(transit=SimpleNamespace(
        recognize_batch=lambda crops: seen.extend(crops) or [("12AB3456", [.99] * 8, [])] * len(crops)))
    assert bool(PlateRecognizer._read_red(reader, [crop(color)], [("", [], [])])) is expected
    assert bool(seen) is expected


def test_small_red_area_is_not_a_transit_plate():
    image = crop((230, 230, 230))
    image.paste((205, 40, 80), (0, 0, 30, 30))
    assert not red_plate(image)


def test_only_red_crops_go_to_the_transit_reader_inverted():
    seen = []

    def recognize_batch(crops):
        seen.extend(c.getpixel((0, 0)) for c in crops)
        return [("12AB3456", [.99] * 8, [])] * len(crops)

    reader = SimpleNamespace(transit=SimpleNamespace(recognize_batch=recognize_batch))
    predictions = [("AB1234CD", [.9] * 8, []), ("", [], [])]
    red = PlateRecognizer._read_red(reader, [crop((230, 230, 230)), crop((205, 40, 80))], predictions)
    assert red == {1}
    assert seen == [(50, 215, 175)]
    assert [p[0] for p in predictions] == ["AB1234CD", "12AB3456"]


def test_ordinary_ocr_manifest_is_refused(tmp_path):
    pytest.importorskip("cv2")
    with pytest.raises((ValueError, OSError)):
        PlateRecognizer(transit_manifest=tmp_path / "missing.json")

def test_transit_weights_are_a_separate_download(capsys):
    assert EXTRAS == {"ua-transit": ("transit",)}
    assert not any("transit" in roles for roles in PROFILES.values())
    cfg = catalog("ua-transit")["transit"]
    assert cfg["slots"] == "DDLLDDDD" and cfg["license"] == "CC-BY-4.0"
    assert cfg["source"].endswith("/ua-models-v5/platefox-ua-transit-v3.onnx")
    main(["models", "list"])
    assert "ua-transit" in capsys.readouterr().out


def test_transit_plates_need_the_opencv_pipeline(tmp_path):
    with pytest.raises(ValueError, match="transit_plates"):
        PlateRecognizer(transit_plates=True, model_dir=tmp_path, offline=True)


def test_missing_transit_weights_are_not_downloaded_silently(tmp_path, monkeypatch):
    from platefox.model_manager import ModelManager

    monkeypatch.setattr("platefox.model_manager.urlopen", lambda *a, **kw: pytest.fail("Unexpected network"))
    with pytest.raises(FileNotFoundError):
        ModelManager(tmp_path).install_profile("ua-transit")


def _red(text, score, size=(120, 30)):
    seen = []

    def recognize_batch(crops):
        seen.extend(c.size for c in crops)
        return [(text, [score] * 8, [])] * len(crops)

    reader = SimpleNamespace(transit=SimpleNamespace(recognize_batch=recognize_batch))
    predictions = [("AB1234CD", [.9] * 8, [])]
    found = PlateRecognizer._read_red(reader, [crop((205, 40, 80), size)], predictions)
    return found, predictions[0][0], seen


def test_unsure_transit_reading_keeps_the_ordinary_one():
    assert _red("T1AB2345", .8)[:2] == (set(), "AB1234CD")
    assert _red("T1AB2345", .99)[:2] == ({0}, "T1AB2345")


def test_red_plate_seen_from_the_side_is_stretched():
    assert _red("T1AB2345", .99, (60, 30))[2] == [(90, 30)]


def _scene(points, size=(400, 200)):
    cv2 = pytest.importorskip("cv2")
    frame = np.full((size[1], size[0], 3), 150, np.uint8)
    cv2.fillConvexPoly(frame, np.array(points), (60, 40, 205))  # BGR
    return frame


def test_corners_are_found_by_red_area():
    points = [(100, 60), (300, 80), (300, 130), (100, 110)]
    frame = _scene(points)
    corners = red_corners(frame, (120, 65, 280, 125))
    assert np.abs(corners - np.array(points)).max() < 4
    assert np.abs(red_corners(Image.fromarray(frame[..., ::-1]), (120, 65, 280, 125)) - corners).max() < 1e-3
    view = flatten_plate(frame, corners, .02)
    assert view.width == round(4.6 * view.height)
    assert red_plate(view, .85)


def test_no_corners_without_a_red_plate():
    assert red_corners(_scene([(0, 0), (1, 0), (0, 1)]), (120, 65, 280, 125)) is None


@pytest.mark.parametrize(("answers", "expected"), [
    ([("T1AB2345", .99)], "T1AB2345"),
    ([("T1AB2346", .96), ("T1AB2345", .98), ("T1AB2345", .9), ("", 0)], "T1AB2345"),
    ([("T1AB2346", .96), ("T1AB2345", .97), ("T7AB2345", .9), ("", 0)], "AB1234CD"),
    ([("T1AB2345", .8), ("T1AB2345", .9), ("", 0), ("", 0)], "AB1234CD"),
])
def test_unsure_red_reading_needs_a_second_equal_one(answers, expected):
    frame = _scene([(100, 60), (300, 80), (300, 130), (100, 110)])
    queue = [(text, [score] * 8, []) for text, score in answers]
    reader = SimpleNamespace(transit=SimpleNamespace(recognize_batch=lambda crops: [queue.pop(0) for _ in crops]))
    predictions = [("AB1234CD", [.9] * 8, [])]
    PlateRecognizer._read_red(reader, [crop((205, 40, 80))], predictions, [frame],
                              [(0, Detection((120, 65, 280, 125), .8))])
    assert predictions[0][0] == expected
    assert not queue
