"""Whole videos: passes with times, regions, time ranges and marked copies."""
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from platefox.stream import frames, upright
from platefox.types import PlateResult
from platefox.video import VideoPlate, _merge, iter_video, read_video


def plate(text, x=10, confidence=.9):
    return PlateResult(text, text, confidence, .9, .9, None, None, None, (x, 8, x + 30, 18), [(x, 8.)],
                       [], [], False, 0.)


class Reader:
    """Returns plates by the gray level of the frame."""

    def __init__(self, plates):
        self.stop, self.plates, self.shapes = Event(), plates, []

    def recognize(self, image):
        self.shapes.append(image.shape)
        return self.plates(int(image[0, 0, 0]) // 10)

    def annotate(self, image, plates):
        return 255 - image


@pytest.fixture
def clip(tmp_path):
    """Four seconds at 20 fps; the gray level is ten times the current second, plus ten."""
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mkv"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=20)
        stream.width, stream.height, stream.pix_fmt = 80, 48, "bgr0"
        for i in range(80):
            pixels = np.full((48, 80, 3), 15 + 10 * (i // 20), np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")))
        out.mux(stream.encode())
    return path


def test_one_result_per_pass_with_times(clip):
    reader = Reader(lambda second: {1: [plate("AA1111AA")], 2: [plate("AA1111AA", 12)], 4: [plate("BB2222BB")]}.get(second, []))
    done = []
    found = read_video(reader, clip, fps=5, progress=done.append)
    assert [p.text for p in found] == ["AA1111AA", "BB2222BB"]
    assert found[0].start == 0 and found[0].end == pytest.approx(1.8, abs=.06) and found[0].readings == 10
    assert found[1].start == pytest.approx(3, abs=.06) and found[1].crop.shape == (10, 30, 3)
    assert len(reader.shapes) == 20 and done[-1] == 1 and done == sorted(done)
    assert {"text", "start", "end", "bbox"} <= set(found[0].to_dict())


def test_rare_readings_are_dropped_and_votes_win(clip):
    count = iter(range(100))
    reader = Reader(lambda second: [plate("AA1111AB" if next(count) == 3 else "AA1111AA")])
    assert [(p.text, p.readings) for p in read_video(reader, clip)] == [("AA1111AA", 19)]
    assert read_video(reader, clip, min_readings=21) == []


def test_part_of_the_video_and_region(clip):
    reader = Reader(lambda second: [plate("AA1111AA")])
    seen = list(iter_video(reader, clip, fps=5, start=1, end=3, roi=(.5, .25, 1, 1)))
    assert seen[0].time == pytest.approx(1) and seen[-1].time < 3 and len(seen) == 10
    assert set(reader.shapes) == {(36, 40, 3)}
    assert seen[0].plates[0].bbox == (50, 20, 80, 30) and seen[0].plates[0].corners == [(50, 20.)]
    assert seen[0].image.shape == (48, 80, 3)


def test_all_frames_repeat_the_last_plates(clip):
    reader = Reader(lambda second: [plate("AA1111AA")])
    seen = list(iter_video(reader, clip, fps=5, all_frames=True))
    assert len(seen) == 80 and sum(f.analyzed for f in seen) == len(reader.shapes) == 20
    assert all(f.plates for f in seen) and not any(f.readings for f in seen if not f.analyzed)


def test_marked_copy_keeps_every_frame_and_time(clip, tmp_path):
    av = pytest.importorskip("av")
    target = tmp_path / "marked.mp4"
    read_video(Reader(lambda second: [plate("AA1111AA")]), clip, target, start=1)
    times = [t for t, _ in frames(target, with_time=True)]
    assert len(times) == 60 and times[0] == 0 and times[-1] == pytest.approx(2.95, abs=.01)
    with av.open(str(target)) as video:
        assert next(video.decode(video=0)).to_ndarray(format="bgr24").mean() > 200


def test_marked_copy_without_h264(clip, tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    real = av.codec.Codec

    def codec(name, mode):
        if name == "libx264":
            raise ValueError(name)
        return real(name, mode)

    monkeypatch.setattr(av.codec, "Codec", codec)
    target = tmp_path / "marked.mp4"
    read_video(Reader(lambda second: []), clip, target)
    with av.open(str(target)) as video:
        assert video.streams.video[0].codec_context.name == "mpeg4"
    assert [t for t, _ in frames(target, with_time=True)][-1] == pytest.approx(3.95, abs=.01)


def test_next_vehicle_on_the_same_spot_is_a_new_pass(clip):
    reader = Reader(lambda second: [plate("AA1111AA" if second < 3 else "BC5678KM")])
    assert [(p.text, p.readings) for p in read_video(reader, clip)] == [("AA1111AA", 10), ("BC5678KM", 10)]


def test_wrong_arguments(clip):
    reader = Reader(lambda second: [])
    for bad in ({"fps": 0}, {"roi": (0, 0, 0, 1)}, {"start": 2, "end": 1}, {"min_readings": 0}):
        with pytest.raises(ValueError):
            read_video(reader, clip, **bad)
    with pytest.raises(ValueError, match="different output"):
        read_video(reader, clip, clip)
    for live in (0, "rtsp://127.0.0.1/x"):
        with pytest.raises(ValueError, match="needs a file"):
            read_video(reader, live)
        with pytest.raises(ValueError, match="need a video file"):
            list(iter_video(reader, live, start=1))


def test_passes_merge_only_within_the_gap():
    def one(start, end, confidence=.9):
        return VideoPlate("AA1111AA", confidence, start, end, start, 2, plate("AA1111AA"))
    assert [(p.start, p.end, p.readings, p.confidence) for p in _merge([one(0, 1), one(4, 5, .95), one(30, 31)], 5)] == [
        (0, 5, 4, .95), (30, 31, 2, .9)]


@pytest.mark.parametrize("rotation,first", [(0, 0), (-90, 2), (90, 1), (180, 3)])
def test_sideways_phone_video_is_turned(rotation, first):
    pixels = np.arange(4, dtype=np.uint8).reshape(2, 2, 1).repeat(3, 2)
    frame = SimpleNamespace(rotation=rotation, to_ndarray=lambda format: pixels)
    assert upright(frame)[0, 0, 0] == first
