import numpy as np

from platevision.cnn import ensemble


def test_cnn_alignment_groups():
    class Net:
        def run(self, images):
            assert len(images) <= 30
            for x in images:
                result = np.full((8, 22), 0.001, np.float32)
                result[:, int(x.mean())] = 0.979
                yield [result]

    rows = [np.full((1, 24, 128), n, np.float32) for n in range(9)]
    outputs = list(ensemble(Net(), rows))
    assert len(outputs) == 9
    for i, (probs,) in enumerate(outputs):
        assert (probs.argmax(1) == i).all()
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)


def test_retry_only_uncertain_rows():
    import pytest

    pytest.importorskip("cv2")
    from platevision.cnn import perspective

    calls = []

    class Net:
        def run(self, images):
            calls.append(len(images))
            for x in images:
                p = np.zeros((8, 22), np.float32)
                if x.mean() < 0.5:
                    p[:, 0] = 1
                elif len(calls) == 1:
                    p[:, 1:3] = 0.5
                else:
                    p[:, 3] = 1
                yield [p]

    rows = [np.full((1, 24, 128), i, np.float32) for i in (0, 1, 0)]
    result = list(perspective(Net(), rows))
    assert calls == [15, 6]
    assert [item[0][0].argmax() for item in result] == [0, 3, 0]
