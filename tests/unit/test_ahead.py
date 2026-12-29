"""Files are decoded ahead of recognition without changing what the caller sees."""
from threading import Event, active_count

import pytest

from platefox.runtime import Network
from platefox.stream import ahead


def test_keeps_order_and_ends():
    before = active_count()
    assert list(ahead(iter_close(range(50)), Event())) == list(range(50))
    assert active_count() == before


def iter_close(items):
    yield from items


def test_error_reaches_the_caller_after_good_frames():
    def broken():
        yield 1
        yield 2
        raise ValueError("bad packet")

    reader = ahead(broken(), Event())
    assert [next(reader), next(reader)] == [1, 2]
    with pytest.raises(ValueError, match="bad packet"):
        next(reader)


def test_early_close_ends_the_thread_and_closes_the_file():
    closed, made = [], []

    def endless():
        try:
            while True:
                made.append(1)
                yield len(made)
        finally:
            closed.append(True)

    before = active_count()
    reader = ahead(endless(), Event())
    assert next(reader) == 1
    reader.close()
    assert closed == [True]
    assert active_count() == before
    assert len(made) <= 5  # bounded memory


def test_waiting_frames_are_dropped_after_stop():
    stop = Event()
    reader = ahead(iter_close(range(10)), stop)
    assert next(reader) == 0
    stop.set()
    assert list(reader) == []


def test_networks_do_not_spin_between_calls():
    class Manager:
        def resolve(self, manifest):
            return {}, manifest

    assert Network("x.onnx", Manager(), "cpu", 2, 1).allow_spinning is False
