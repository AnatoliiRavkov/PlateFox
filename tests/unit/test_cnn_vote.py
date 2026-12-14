import numpy as np

from platevision import cnn


def test_whole_row_vote(monkeypatch):
    def row(confidence, letter):
        probs = np.zeros((8, 22), np.float32)
        probs[:, letter] = confidence
        probs[:, letter + 1] = 1 - confidence
        return probs

    p = [row(0.99, 0), row(0.65, 1), row(0.6, 2), row(0.63, 3)]
    q = [row(0.95, 4), row(0.51, 5), row(0.63, 6)]
    calls = []

    def predict(net, rows):
        calls.append(rows)
        for prob in net:
            yield [prob]

    monkeypatch.setattr(cnn, "perspective", predict)
    votes = list(cnn.vote(p, q, [10, 11, 12, 13]))
    assert calls == [[10, 11, 12, 13], [11, 12, 13]]
    assert votes[0][1] is None
    assert votes[1][0] is q[0] and votes[1][1] is p[1]
    assert votes[2][0] is p[2]
    assert votes[3][0] is p[3]
