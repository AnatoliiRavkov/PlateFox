import re

import numpy as np
import pytest

from platevision.geometry import PlateRectifier, letterbox
from platevision.model_manager import ModelManager, profile_configs
from platevision.preprocessing import bgr_tensor, read, read_bgr
from platevision.runtime import tensor
from platevision.types import Detection


@pytest.mark.parametrize("model,size", [("nano",384),("balanced",512),("accurate",640)])
def test_pins(model, size, tmp_path):
    det, ocr = profile_configs(model)
    assert det["size"] == [size, size]
    assert ocr["size"] == [128,64] and len(ocr["alphabet"]) == 37
    for cfg in (det,ocr):
        assert re.fullmatch("[a-f0-9]{64}", cfg["sha256"])
        assert cfg["source"].endswith(cfg["file"])
    with pytest.raises(FileNotFoundError):
        ModelManager(tmp_path,offline=True).upstream(model, trust_first_download=True)


@pytest.mark.parametrize("color", ["RGB", "BGR"])
@pytest.mark.parametrize("shape", [(37,113,3),(111,47,3)])
def test_direct_tensor(shape,color):
    pytest.importorskip("cv2")
    frame = np.empty(shape, np.uint8)
    frame[:] = (7,41,193)
    original = frame.copy()
    cfg = dict(size=[64,64],color=color,scale=1/255,layout="NCHW")
    assert read_bgr(frame) is frame
    direct, transform = bgr_tensor(frame,cfg)
    padded, reference = letterbox(read(frame),cfg["size"])
    assert transform == reference and direct.flags.c_contiguous
    np.testing.assert_allclose(direct,tensor(padded,cfg),atol=1e-6)
    np.testing.assert_array_equal(frame,original)
    d = Detection((1,2,21,24),.8)
    rectifier = PlateRectifier(.2)
    np.testing.assert_array_equal(rectifier.crop(frame,d),rectifier.crop(read(frame),d))


def test_invalid_opencv_image():
    pytest.importorskip("cv2")
    for value in (b"",b"broken",np.empty((3,3,2),np.uint8)):
        with pytest.raises(ValueError):
            read_bgr(value)
