"""Run the actual seven-slot ONNX model for available local profiles."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("profile", ["pilot", "full"])
def test_ua1995_model_batch(profile):
    path = Path("local/ua1995") / profile / "ocr.json"
    if not path.exists():
        pytest.skip(f"UA-1995 {profile} not installed")
    import onnxruntime as ort

    cfg = json.loads(path.read_text(encoding="utf8"))
    data = (path.parent / cfg["file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == cfg["sha256"]
    assert cfg["slots"] == "DDDDDLL"
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1995).random((2, 1, 24, 128), dtype=np.float32)
    probs = session.run(None, {cfg["input"]: x})[0]
    assert probs.shape == (2, 7, len(cfg["alphabet"]))
    np.testing.assert_allclose(probs.sum(-1), 1, atol=1e-5)
    for row in probs.argmax(-1):
        text = "".join(cfg["alphabet"][i] for i in row)
        assert text[:5].isdigit() and text[5:].isalpha()
