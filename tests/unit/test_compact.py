import numpy as np
import pytest
from PIL import Image, ImageDraw

from platevision.stacked import compact_views, recover_compact


@pytest.mark.parametrize("three", [False, True])
def test_compact_order(three):
    image = Image.new("RGB", (240, 160), "white")
    draw = ImageDraw.Draw(image)
    for xs, y in [
        ([75, 130] if three else [53, 90], 6),
        ([56, 92, 128, 164], 57 if three else 90),
        ([75, 130] if three else [151, 188], 112 if three else 6),
    ]:
        for x in xs:
            draw.rectangle((x, y, x + 14, y + (40 if three else 55)), fill="black")
    rows = compact_views(image)
    assert rows
    assert all(row.shape == (1, 24, 128) and row.dtype == np.float32 for row in rows)

    def runs(part):
        return np.count_nonzero(np.diff(np.r_[False, part > 0.5].astype(int)) == 1)

    assert any(
        [runs(row[0, 12, a:b]) for a, b in [(3, 32), (37, 92), (96, 125)]] == [2, 4, 2]
        for row in rows
    )


def test_skip_blank_and_wide():
    crops = [Image.new("RGB", size, "white") for size in [(120, 90), (400, 100)]]
    predictions = [("OK", [1.0, 1.0], [])] * 2
    recover_compact(crops, predictions, None)
    assert predictions[0][0] == "OK"


def test_individual_glyphs_keep_suffix_after_digits():
    image = Image.new("RGB", (240, 160), "white")
    draw = ImageDraw.Draw(image)
    for y in (12, 94):
        for x in (45, 85, 140, 184):
            draw.rectangle((x, y, x + 22, y + 46), outline="black", width=4)
            if y == 12 and x >= 140:
                draw.line((x, y + 23, x + 22, y + 23), fill="black", width=6)
    row = compact_views(image)[0][0]
    assert all(row[12, x] < 0.1 for x in (10, 26, 43, 57, 71, 85))
    assert all(row[12, x] > 0.8 for x in (102, 118))


def test_narrow_letter_retains_side_margins():
    image = Image.new("RGB", (240, 160), "white")
    draw = ImageDraw.Draw(image)
    for y in (12, 94):
        for x in (45, 85, 140, 184):
            draw.rectangle((x, y, x + 22, y + 46), outline="black", width=4)
    draw.rectangle((85, 12, 107, 58), fill="white")
    draw.rectangle((94, 12, 97, 58), fill="black")
    letter = compact_views(image)[0][0, 12, 20:32]
    assert 1 <= np.count_nonzero(letter > 0.5) <= 4
    assert letter[0] == letter[-1] == 0


def test_compact_retry_uses_original_box_after_bad_warp(monkeypatch):
    from time import perf_counter
    from unittest.mock import Mock

    from platevision import PlateRecognizer
    from platevision.types import Detection

    frame = Image.new("RGB", (200, 120), "white")
    det = Detection((10, 10, 190, 110), 0.9, [(10, 40), (190, 40), (190, 80), (10, 80)])

    def recover(crops, predictions, network):
        if crops[0].size == (180, 100):
            predictions[0] = ("AB1234CE", [0.95] * 8, [])

    monkeypatch.setattr("platevision.stacked.recover_compact", recover)
    with PlateRecognizer(
        model="synthetic", ua_stacked=True, return_crop=True
    ) as reader:
        reader.ocr = Mock()
        reader.ocr.net.cfg = {"decoder": "ua_cnn"}
        reader.ocr.recognize_batch.return_value = [("", [], [])]
        result = reader._predict([frame], [[det]], perf_counter())[0][0]
        assert result.text == "AB1234CE"
        assert result.crop.shape[:2] == (100, 180)


def test_incompatible_compact_reader():
    from platevision import PlateRecognizer
    from platevision.recognizer import BUILTIN

    with pytest.raises(ValueError, match="compatible UA CNN"):
        PlateRecognizer(model="synthetic", compact_ocr_manifest=BUILTIN / "glyph.json")
