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


def test_route_reads_one_network_unless_margin_is_unclear():
    base = {"decoder": "ua_cnn", "size": [128, 24], "alphabet": "AB12"}
    sharp, flat = np.tile([.999, .001], (8, 1)), np.tile([.55, .45], (8, 1))

    class Net:
        def __init__(self, slots, confident):
            self.cfg = {**base, "slots": slots}
            self.confident = confident

        def run(self, rows):
            # Row marker 0: modern prefix, 1: legacy prefix, 2: ambiguous.
            return [[sharp if self.confident(int(r.flat[0])) else flat] for r in rows]

    ocr = PlateOCR(Net("LLDDDDLL", lambda k: k in (0, 2)),
                   legacy=Net("DDDDDLL", lambda k: k in (1, 2)), route=(-1, 1))
    calls = {}
    ocr._read_rows = lambda crops, rows: calls.setdefault("modern", crops) and [("M", [1.], [])] * len(crops)
    ocr.legacy._read_rows = lambda crops, rows: calls.setdefault("legacy", crops) and [("L", [1.], [])] * len(crops)
    ocr._both = lambda crops, rows: calls.setdefault("both", crops) and [("B", [1.], [])] * len(crops)
    rows = [np.full((1, 2, 2), k, np.float32) for k in (0, 1, 2)] + [None]
    out = ocr._routed(["c0", "c1", "c2", "c3"], rows)
    assert [o[0] for o in out] == ["M", "L", "B", ""]
    assert calls == {"modern": ["c0"], "legacy": ["c1"], "both": ["c2"]}
    with pytest.raises(ValueError, match="route"):
        PlateOCR(Net("LLDDDDLL", bool), route=(-1, 1))


def test_formats_reject_swapped_networks():
    cfg = {"decoder": "ua_cnn", "slots": "DDDDDLL"}
    with pytest.raises(ValueError, match="LLDDDDLL"):
        PlateOCR(SimpleNamespace(cfg=cfg), legacy=SimpleNamespace(cfg=cfg))


def test_format_prior_prefers_common_region_codes():
    from platefox.ocr import choose_ua_format, ua_format_prior, ua_modern_probability

    prior = ua_format_prior()
    modern = ("KA1234BC", [0.95] * 8, [])
    legacy = ("41234BC", [0.95] * 7, [])
    # Same confidences: the modern region code KA is common, legacy suffix BC is not.
    assert ua_modern_probability(modern, legacy, 0.0, prior) > 0
    assert choose_ua_format(modern, legacy, 0.0, prior)[0] == "KA1234BC"
    legacy_plate = ("12345AE", [0.99] * 7, [])
    doubtful = ("II2345AE", [0.6] * 8, [])
    assert choose_ua_format(doubtful, legacy_plate, -4.0, prior)[0] == "12345AE"

def test_formats_may_use_different_alphabets():
    class Net:
        def __init__(self, slots, alphabet):
            self.cfg = {"decoder": "ua_cnn", "size": [128, 24], "slots": slots, "alphabet": alphabet}

        def run(self, rows):
            count = len(self.cfg["alphabet"])
            return [[np.eye(count)[[count - 1] * len(self.cfg["slots"])]] for _ in rows]

    ocr = PlateOCR(Net("LLDDDDLL", "AB12Y"), legacy=Net("DDDDDLL", "AB12"))
    rows = [np.zeros((1, 24, 128), np.float32)]
    assert ocr._read_rows(["crop"], rows)[0][0] == "Y" * 8
    assert ocr.legacy._read_rows(["crop"], rows)[0][0] == "2" * 7
