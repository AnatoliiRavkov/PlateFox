from types import SimpleNamespace

import numpy as np
import pytest

from platefox.ocr import PlateOCR, choose_ua_format, ua_prefix_margin


def test_format_margin_and_tie():
    m = ("AA1234BB", [0.98] * 8, [])
    l = ("12345AB", [0.999] * 7, [])
    sharp = np.tile([0.999, 0.001], (8, 1))
    flat = np.tile([0.55, 0.45], (7, 1))
    margin = ua_prefix_margin(sharp, flat)
    assert choose_ua_format(m, l, margin) == (m[0], m[1], [l[0]])
    assert choose_ua_format(m, l, -margin)[0] == l[0]
    assert choose_ua_format(m, l, 0)[0] == l[0]
    assert choose_ua_format(m, ("", [], []), -margin) == m


def test_formats_reject_swapped_networks():
    cfg = {"decoder": "ua_cnn", "slots": "DDDDDLL"}
    with pytest.raises(ValueError, match="LLDDDDLL"):
        PlateOCR(SimpleNamespace(cfg=cfg), legacy=SimpleNamespace(cfg=cfg))
