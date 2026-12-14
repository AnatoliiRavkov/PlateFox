"""Guard the stable public API listed in docs/api-stability.md."""
import inspect
from dataclasses import fields

import platefox
from platefox import Detection, PlateRecognizer, PlateResult

STABLE_ARGS = [
    "device", "country", "model", "detection_threshold", "recognition_threshold",
    "iou_threshold", "padding", "tile_size", "validate", "return_crop", "retry",
    "model_dir", "offline", "auto_download", "intra_op_num_threads",
    "inter_op_num_threads", "countries_dir",
]


def test_recognizer_stable_arguments_keep_order_and_defaults():
    params = list(inspect.signature(PlateRecognizer.__init__).parameters.values())[1:]
    assert [p.name for p in params[:len(STABLE_ARGS)]] == STABLE_ARGS
    names = {p.name: p for p in params}
    assert "preprocessing" in names
    defaults = {k: names[k].default for k in ("device", "country", "model", "offline")}
    assert defaults == {"device": "auto", "country": "auto", "model": "synthetic", "offline": False}


def test_recognizer_methods_and_exports():
    assert set(platefox.__all__) == {"Detection", "PlateRecognizer", "PlateResult"}
    for name in ("recognize", "recognize_batch", "recognize_plate", "detect",
                 "annotate", "stream", "close", "__enter__", "__exit__"):
        assert callable(getattr(PlateRecognizer, name))


def test_result_fields():
    assert [f.name for f in fields(PlateResult)] == [
        "text", "raw_text", "confidence", "detection_confidence", "recognition_confidence",
        "country", "country_confidence", "plate_type", "bbox", "corners", "char_confidences",
        "alternatives", "corrected", "processing_ms", "track_id", "crop"]
    assert [f.name for f in fields(Detection)] == ["bbox", "confidence", "corners",
                                                   "contour_estimated"]
    assert {"corrected_text", "to_dict", "to_json"} <= set(dir(PlateResult))
