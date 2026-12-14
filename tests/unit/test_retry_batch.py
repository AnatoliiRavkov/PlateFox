from time import perf_counter
from unittest.mock import Mock

from PIL import Image

from platevision import PlateRecognizer
from platevision.types import Detection


def test_retry_batches_only_weak_crops():
    with PlateRecognizer(model="synthetic", retry=True, validate=False) as reader:
        predict = Mock(side_effect=[
            [("A", [.2], []), ("B", [.9], []), ("C", [.3], [])],
            [("D", [.8], []), ("E", [.1], [])],
        ])
        reader.ocr.recognize_batch = predict
        frames = [Image.new("RGB", (100, 40)) for _ in range(3)]
        groups = [[Detection((0, 0, 90, 30), .8)] for _ in frames]
        rows = reader._predict(frames, groups, perf_counter())
        assert [[p.text for p in row] for row in rows] == [["D"], ["B"], []]
        assert [len(call.args[0]) for call in predict.call_args_list] == [3, 2]


def test_recovery_retries_marginal_perspective_crop_only():
    with PlateRecognizer(model="synthetic", recover=True, validate=False, return_crop=True) as reader:
        predict = Mock(side_effect=[
            [("A", [.8], []), ("B", [.99], [])],
            [("C", [.93], [])],
        ])
        reader.ocr.recognize_batch = predict
        frame = Image.new("RGB", (140, 60))
        det = Detection((20, 10, 120, 50), .9, [(20, 10), (120, 10), (120, 50), (20, 50)])
        rows = reader._predict([frame, frame], [[det], [det]], perf_counter())
        assert [row[0].text for row in rows] == ["C", "B"]
        assert rows[0][0].crop.shape[1] > rows[1][0].crop.shape[1]
        assert len(predict.call_args_list[1].args[0]) == 1
