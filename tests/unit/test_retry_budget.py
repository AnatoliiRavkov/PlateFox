from types import SimpleNamespace

import pytest

from platefox.fields import _two_row_vote, spend


def test_spend_is_unbounded_without_budget_and_never_overdraws():
    reader = SimpleNamespace(_retry_left=None)
    assert spend(reader, 10_000)
    reader._retry_left = 100
    assert spend(reader, 60)
    assert not spend(reader, 45)  # would overflow: step skipped, budget kept
    assert reader._retry_left == 40
    assert spend(reader, 40)
    assert reader._retry_left == 0


def test_two_row_vote_stops_before_running_the_network():
    class Net:
        def run(self, rows):
            pytest.fail("network must not run without budget")

    assert _two_row_vote(Net(), [object()], lambda views: False) is None


def test_retry_views_validation():
    from platefox import PlateRecognizer

    with pytest.raises(ValueError, match="retry_views"):
        PlateRecognizer(retry_views=-1)
