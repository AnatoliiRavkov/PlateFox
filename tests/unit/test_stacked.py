from unittest.mock import Mock

from PIL import Image

from platevision.geometry import PlateRectifier
from platevision.stacked import recover_rows
from platevision.types import Detection


def retry(text, variants):
    image = Image.new("RGB", (120, 160))
    tasks = [(0, Detection((0, 0, 120, 100), 0.9))]
    crops = [image.crop(tasks[0][1].bbox)]
    predictions = [(text, [0.9] * len(text), [])]
    engine = Mock()
    engine.recognize_batch.return_value = [(t, [0.95] * len(t), []) for t in variants]
    recover_rows([image], tasks, crops, predictions, PlateRectifier(), engine)
    return predictions[0], tasks[0][1], crops[0], engine


def test_recover_cyrillic_from_custom_ocr():
    result, box, crop, engine = retry("1234", ["", "1234ЖЦ", ""])
    assert result == ("1234ЖЦ", [0.95] * 6, ["1234"])
    assert box.bbox == (0, 0, 120, 135)
    assert crop.size == (120, 135)
    engine.recognize_batch.assert_called_once()


def test_no_guess_on_disagreement():
    result, box, _, _ = retry("12345", ["12345BX", "12345BI", "99999BX"])
    assert result[0] == "12345"
    assert result[2] == ["12345BI", "12345BX"]
    assert box.bbox[-1] == 100


def test_skip_complete_plate():
    result, _, _, engine = retry("12345BX", [])
    engine.recognize_batch.assert_not_called()
    assert result[0] == "12345BX"
