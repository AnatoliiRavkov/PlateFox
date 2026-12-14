from benchmarks.detector_threshold import select


def test_threshold_counts_misses_and_breaks_ties():
    best, baseline = select([(0.35, True), (0.29, False), (0.8, True)], 3)
    assert best == (0.8, 0.35, 2, 2)
    assert baseline == (0.5, 0.4, 1, 1)
