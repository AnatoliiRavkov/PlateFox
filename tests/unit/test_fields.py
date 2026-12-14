from types import SimpleNamespace

import numpy as np
import pytest

from platevision.fields import combine, fields, recover_fields


def test_compact_fields_shape():
    pytest.importorskip("cv2")
    rgb = np.full((160, 240, 3), 255, np.uint8)
    rgb[12:60, 45:78] = 0
    two, three = fields(rgb)
    assert two.shape == three.shape == (1, 24, 128)
    assert two.dtype == np.float32
    assert two[0, :, :34].max() == 1
    assert not two[0, :, 35:].any()


def test_field_consensus_rejects_unreliable_rows():
    assert combine(np.full((3, 8, 2), 0.5)) is None
    probs = np.tile(np.array([[[0.99, 0.01]], [[0.4, 0.6]], [[0.9, 0.1]]]), (1, 8, 1))
    result = combine(probs)
    assert np.allclose(result.sum(axis=1), 1.0)
    assert np.all(result[:, 0] > 0.95)


def test_confident_frame_skips_field_detector():
    recover_fields(None, None, [SimpleNamespace(recognition_confidence=0.999)], 0.0)


def test_histogram_matches_interpolated_percentiles():
    pytest.importorskip("cv2")
    from platevision.fields import _levels

    rng = np.random.default_rng(53)
    for shape in [(160, 190), (3, 7), (4, 100)]:
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        np.testing.assert_allclose(_levels(image), np.percentile(image, [6, 86]))


def test_reject_empty_field_budget():
    from platevision import PlateRecognizer

    with pytest.raises(ValueError, match="field_candidates"):
        PlateRecognizer(field_candidates=0)


def test_cool_cast_does_not_erase_main_field():
    pytest.importorskip("cv2")
    from PIL import Image

    from platevision.stacked import compact_views

    rgb = np.full((160, 240, 3), (180, 210, 245), dtype=np.uint8)
    for y in (10, 89):
        for x in (48, 85, 147, 186):
            rgb[y : y + 55, x : x + 16] = (15, 28, 65)
    two, _ = fields(rgb)
    assert two.max() > 0.9
    assert compact_views(Image.fromarray(rgb))


def test_whole_field_tiebreak_is_bounded():
    from platevision.fields import _prefer_field

    def plate(width, confidence):
        return SimpleNamespace(
            bbox=(0, 0, width, 100), recognition_confidence=confidence
        )

    assert _prefer_field(plate(112, 0.992), plate(112, 0.978))
    assert not _prefer_field(plate(112, 0.992), plate(112, 0.96))
    assert not _prefer_field(plate(112, 0.999), plate(112, 0.99))
    assert not _prefer_field(plate(180, 0.982), plate(180, 0.971))


def test_three_row_consensus():
    from platevision.fields import row_consensus

    p = np.full((9, 8, 3), 1 / 3)
    for i, span in enumerate((slice(2), slice(2, 6), slice(6, 8))):
        p[3 * i : 3 * i + 3, span] = np.eye(3)[i]
    np.testing.assert_array_equal(row_consensus(p).argmax(-1), [0, 0, 1, 1, 1, 1, 2, 2])
    with pytest.raises(ValueError):
        row_consensus(p[:2])


def test_three_row_requires_fields():
    from platevision import PlateRecognizer

    with pytest.raises(ValueError, match="field_ocr_manifest"):
        PlateRecognizer(three_row_retry=True)


def test_cached_rows_ignore_other_vehicle():
    from platevision.fields import recover_three_rows

    plate = SimpleNamespace(bbox=(0, 0, 100, 100), recognition_confidence=0.8)
    other = SimpleNamespace(bbox=(200, 0, 300, 100), confidence=0.99)
    output = [plate]
    recover_three_rows(None, np.zeros((100, 300, 3), np.uint8), output, 0, [other])
    assert output == [plate]


def test_wide_retry_requires_multiple_crops(monkeypatch):
    from PIL import Image

    from platevision.fields import recover_three_rows

    pytest.importorskip("cv2")
    plate = SimpleNamespace(bbox=(0, 0, 150, 100), recognition_confidence=0.85)
    crop = Image.new("RGB", (240, 160))
    net = SimpleNamespace(
        cfg={"alphabet": "AB"},
        run=lambda rows: [(np.tile([1.0, 0.0], (8, 1)),) for _ in rows],
    )
    reader = SimpleNamespace(
        rectifier=SimpleNamespace(crop=lambda *_: crop), field_net=net
    )
    output = [plate]
    candidate = SimpleNamespace(bbox=plate.bbox, confidence=0.8)
    recover_three_rows(reader, np.asarray(crop), output, 0, [candidate])
    assert output == [plate]


def test_crop_vote_requires_three_separate_groups():
    from platevision.fields import _crop_vote

    same = np.tile([0.9, 0.1], (20, 8, 1))
    wrong = np.tile([0.01, 0.99], (100, 8, 1))
    assert _crop_vote([same, same, wrong]) is None
    index, pooled = _crop_vote([wrong, same, same, same])
    assert index == 1
    np.testing.assert_allclose(pooled, same[0])


@pytest.mark.parametrize("agree", [True, False])
def test_two_row_vote_needs_confirmation(agree):
    from PIL import Image

    from platevision.fields import _two_row_vote

    pytest.importorskip("cv2")
    anchor = np.tile([0.99, 0.01], (8, 1))
    second = anchor.copy()
    if not agree:
        second[-1] = second[-1, ::-1]
    outputs = iter([anchor, second])
    net = SimpleNamespace(run=lambda rows: [(next(outputs),)] * len(rows))
    vote = _two_row_vote(net, [Image.new("RGB", (240, 160))] * 2)
    assert (vote is not None) == agree


def test_zoom_rows_require_whole_sequence_across_crops():
    from platevision.fields import _supported_rows

    groups = np.tile([0.999, 0.001], (2, 4, 8, 1))
    assert _supported_rows(groups) is not None
    groups[1, :, 3] = [0.1, 0.9]
    assert _supported_rows(groups) is None
    groups[:] = [0.8, 0.2]
    assert _supported_rows(groups) is None
