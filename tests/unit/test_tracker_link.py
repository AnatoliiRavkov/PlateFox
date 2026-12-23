from platefox.tracker import Tracker
from platefox.types import PlateResult


def plate(text, x, y=100, confidence=.9):
    return PlateResult(text, text, confidence, .9, .9, None, None, None, (x, y, x + 60, y + 15), None,
                       [], [], False, 0.)


def ids(*frames, **options):
    tracker = Tracker(deduplicate=False, **options)
    return [[e.track_id for e in tracker.update(list(f), now=n)] for n, f in enumerate(frames)]


def test_same_text_keeps_track_after_a_jump():
    assert ids([plate("AB1234CE", 0)], [plate("AB1234CE", 300)]) == [[1], [1]]


def test_near_box_with_similar_text_keeps_track_and_vote():
    tracker = Tracker()
    tracker.update([plate("AB1234CE", 0)], now=0)
    assert tracker.update([plate("AB1284CE", 5, 120, .6)], now=1) == []
    assert len(tracker.tracks) == 1


def test_near_box_with_other_text_starts_a_track():
    assert ids([plate("AB1234CE", 0)], [plate("KH5678OP", 5, 120)]) == [[1], [2]]


def test_far_box_with_similar_text_starts_a_track():
    assert ids([plate("AB1234CE", 0)], [plate("AB1284CE", 300)]) == [[1], [2]]


def test_same_text_twice_in_one_frame_stays_two_tracks():
    frame = [plate("AB1234CE", 0), plate("AB1234CE", 300)]
    assert [sorted(f) for f in ids(frame, frame)] == [[1, 2], [1, 2]]


def test_same_text_after_the_track_expired_is_new():
    assert ids([plate("AB1234CE", 0)], [], [], [plate("AB1234CE", 300)], max_track_age=1)[-1] == [2]
