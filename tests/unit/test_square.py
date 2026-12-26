"""Two-row 1995 plates: layout of the row, abstention and routing. No downloaded weights."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from platefox import PlateRecognizer
from platefox.square import CAR, PLACES, TRACTOR, VIEWS, normalize, read_square, relay
from platefox.types import Detection

ALPHABET = "ABCEHIKMOPTX0123456789"


class Net:
    """Answers per layout; ``shaky`` views of a layout read another first digit."""

    def __init__(self, car, tractor, shaky=0, top=.99):
        self.cfg = {"alphabet": ALPHABET, "preprocessing": "square_1995"}
        self.answers, self.shaky, self.top, self.calls = (car, tractor), shaky, top, 0

    def run(self, rows):
        self.calls += 1
        out = []
        for k in range(len(rows)):
            text = self.answers[k // len(VIEWS)]
            if k % len(VIEWS) >= len(VIEWS) - self.shaky:
                text = "9" + text[1:]
            p = np.full((7, len(ALPHABET)), (1 - self.top) / (len(ALPHABET) - 1), np.float32)
            p[range(7), [ALPHABET.index(c) for c in text]] = self.top
            out.append([p])
        return out


def plate():
    return Image.new("RGB", (150, 100), "white")


@pytest.mark.parametrize("layout", [CAR, TRACTOR])
def test_both_rows_land_in_their_places(layout):
    gray = np.full((160, 240), 230, np.uint8)
    for x, y, r, b in layout:
        gray[y + 10:b - 10, x + 10:r - 10] = 20
    row = relay(normalize(gray, layout), layout=layout)
    assert row.shape == (1, 24, 128)
    for start, stop in PLACES:
        assert row[0, 8:16, (start + stop) // 2].min() > .9
    assert row[0, :, :PLACES[0][0]].max() == 0  # the flag side stays empty


def test_equal_readings_of_both_layouts_are_accepted():
    (text, scores, _), = read_square(Net("12345AB", "12345AB"), [plate()])
    assert text == "12345AB" and len(scores) == 7 and min(scores) > .9


@pytest.mark.parametrize("net", [
    Net("12345AB", "12345BB"),  # the layouts disagree
    Net("12345AB", "12345AB", shaky=4),  # shifted views disagree
    Net("12345AB", "12345AB", top=.5),  # unsure symbols
])
def test_no_answer_without_agreement(net):
    assert read_square(net, [plate()]) == [("", [], [])]


def test_only_unread_square_crops_are_tried():
    with PlateRecognizer(preprocessing="opencv") as reader:
        reader.square_net = Net("12345AB", "12345AB")
        sure = ("AA1234BB", [.99] * 8, [])
        predictions = [("", [], []), sure, ("", [], [])]
        crops = [plate(), plate(), Image.new("RGB", (400, 90))]
        assert reader._read_square(crops, predictions) == {0}
        assert [p[0] for p in predictions] == ["12345AB", "AA1234BB", ""]
        reader.square_net = None


def test_result_is_marked_as_1995_format():
    with PlateRecognizer(preprocessing="opencv") as reader:
        reader.square_net = Net("12345AB", "12345AB")
        frame = np.full((200, 300, 3), 255, np.uint8)
        (found,), = reader._predict([frame], [[Detection((50, 40, 200, 140), .9)]], 0)
        assert found.text == "12345AB" and found.plate_type == "ua_1995_candidate"
        reader.square_net = None


def test_wrong_manifest_is_rejected():
    root = Path(__file__).parents[2] / "src/platefox/models"
    with pytest.raises(ValueError, match="square_1995"):
        PlateRecognizer(preprocessing="opencv", square_1995_manifest=root / "glyph.json")


@pytest.mark.parametrize(("size", "score", "kept"), [
    ((150, 100), .8, False),  # weak one-row reading of a two-row plate
    ((150, 100), .97, True),  # one-row plate seen from the side
    ((400, 90), .8, False),
    ((400, 90), .92, True),
])
@pytest.mark.parametrize("ukrainian", [True, False])
def test_weak_one_row_1995_text_is_dropped(monkeypatch, size, score, kept, ukrainian):
    kept = kept or not ukrainian  # other readers keep the ordinary threshold
    with PlateRecognizer(preprocessing="opencv") as reader:
        assert not reader._ocr_1995
        reader._ocr_1995 = ukrainian
        monkeypatch.setattr(reader.ocr, "recognize_batch",
                            lambda crops: [("12345AB", [score] * 7, [[] for _ in range(7)]) for _ in crops])
        frame = np.full((200, 500, 3), 255, np.uint8)
        (found,), = [reader._predict([frame], [[Detection((20, 20, 20 + size[0], 20 + size[1]), .9)]], 0)]
        assert [p.text for p in found] == (["12345AB"] if kept else [])
