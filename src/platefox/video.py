"""Work with whole videos: frame by frame, or one result per passing plate."""

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path
from time import monotonic

import numpy as np

from .stream import ahead, frames, latest
from .tracker import Tracker, vote
from .types import PlateResult

Roi = tuple[float, float, float, float]


@dataclass
class VideoFrame:
    """One frame with the plates seen on it."""

    index: int
    time: float
    image: np.ndarray = field(repr=False)
    plates: list[PlateResult]
    readings: list[PlateResult]
    events: list[PlateResult]
    analyzed: bool = True


@dataclass
class VideoPlate:
    """One plate that passed through the video."""

    text: str
    confidence: float
    start: float
    end: float
    best_time: float
    readings: int
    best: PlateResult
    crop: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        """Flat metadata without pixels, ready for CSV or JSON. Times are seconds from the start."""
        return {"text": self.text, "confidence": round(self.confidence, 4), "start": round(self.start, 3),
                "end": round(self.end, 3), "best_time": round(self.best_time, 3), "readings": self.readings,
                "plate_type": self.best.plate_type, "country": self.best.country, "bbox": list(self.best.bbox)}


def is_live(source) -> bool:
    """Cameras and network addresses have no end and no seekable timeline."""
    return isinstance(source, int) or "://" in str(source)


def duration(source) -> float | None:
    """Length of a file in seconds, if the container knows it."""
    import av
    with av.open(str(source)) as video:
        stream = video.streams.video[0]
        if stream.duration and stream.time_base:
            return float(stream.duration * stream.time_base)
        return video.duration / 1e6 if video.duration else None


def _area(shape, roi):
    """Pixel box of a fractional region, never empty."""
    height, width = shape[:2]
    l, t, r, b = roi
    x, y = min(int(l * width), width - 1), min(int(t * height), height - 1)
    return x, y, max(x + 1, round(r * width)), max(y + 1, round(b * height))


def _read(recognizer, image, roi):
    """Recognize the region and return coordinates of the whole frame."""
    if roi is None:
        return recognizer.recognize(image)
    x, y, r, b = _area(image.shape, roi)
    out = []
    for p in recognizer.recognize(np.ascontiguousarray(image[y:b, x:r])):
        box = p.bbox[0] + x, p.bbox[1] + y, p.bbox[2] + x, p.bbox[3] + y
        out.append(replace(p, bbox=box, corners=[(u + x, v + y) for u, v in p.corners] if p.corners else p.corners))
    return out


def iter_video(recognizer, source, fps: float | None = 5., roi: Roi | None = None, start: float = 0.,
               end: float | None = None, all_frames: bool = False, reconnect: bool = True,
               timeout: float = 5., **options) -> Iterator[VideoFrame]:
    """Yield frames of a file, camera or network stream with tracked plates.

    fps limits how many frames per second are read, None reads every frame. With all_frames the
    skipped frames of a file are yielded too, repeating the last known plates. ``plates`` carry the
    text voted over the track and ``readings`` the text of this frame alone. ``events`` are the same
    confirmed results that stream() returns. options go to the tracker.
    """
    if timeout <= 0 or (fps is not None and fps <= 0):
        raise ValueError("Expected positive timeout and fps")
    if roi is not None and not (len(roi) == 4 and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        raise ValueError("roi must be (left, top, right, bottom) fractions in [0, 1]")
    if start < 0 or (end is not None and end <= start):
        raise ValueError("Expected 0 <= start < end")
    live = is_live(source)
    if live and (start or end is not None):
        raise ValueError("start and end need a video file")
    deferred = live and not isinstance(source, int)
    tracker = Tracker(**options)
    if live:
        iterator = latest(source, recognizer.stop, timeout, reconnect, defer_conversion=deferred)
    else:
        iterator = ahead(frames(source, timeout, None if all_frames else fps, recognizer.stop, with_time=True,
                                start=start, end=end), recognizer.stop)
    begin, due, index = monotonic(), 0., -1
    last: list[PlateResult] = []
    try:
        with closing(iterator):
            for item in iterator:
                now, image = (monotonic() - begin, item) if live else item
                if live or all_frames:
                    ready = fps is None or now >= due - 1e-6
                    if ready and fps is not None:
                        # Keep the file grid even when the frame rate is not a multiple of fps.
                        due = now + 1 / fps if live or now - due > 1 / fps else due + 1 / fps
                else:
                    ready = True
                if live and not ready:
                    continue
                if deferred:
                    image = image.to_ndarray(format="bgr24")
                index += 1
                if not ready:
                    yield VideoFrame(index, now, image, last, [], [], False)
                    continue
                events = tracker.update(_read(recognizer, image, roi), now=now)
                readings, last = [], []
                for key, (seen, history, _, _) in tracker.tracks.items():
                    if seen == tracker.frame:
                        current, best = history[-1], vote(history)
                        readings.append(current)
                        last.append(replace(best, bbox=current.bbox, corners=current.corners, track_id=key))
                yield VideoFrame(index, now, image, last, readings, events)
    finally:
        tracker.finish()


class _Writer:
    """Silent H.264 file, or MPEG-4 if this FFmpeg build has no H.264 encoder. Keeps frame times."""

    def __init__(self, path):
        import av
        self.av, self.file, self.stream, self.last = av, av.open(str(path), "w"), None, -1

    def add(self, image, time):
        height, width = (n // 2 * 2 for n in image.shape[:2])
        if self.stream is None:
            for codec in ("libx264", "mpeg4"):
                try:
                    self.av.codec.Codec(codec, "w")
                    break
                except (ValueError, self.av.error.FFmpegError):
                    continue
            self.stream = self.file.add_stream(codec, rate=30)
            self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
            self.stream.codec_context.time_base = Fraction(1, 1000)
            if codec == "mpeg4":
                self.stream.bit_rate = max(1_000_000, 4 * width * height)
        frame = self.av.VideoFrame.from_ndarray(
            np.ascontiguousarray(image[:self.stream.height, :self.stream.width]), format="bgr24")
        self.last = max(self.last + 1, round(1000 * time))
        frame.pts, frame.time_base = self.last, Fraction(1, 1000)
        self.file.mux(self.stream.encode(frame))

    def close(self):
        try:
            if self.stream is not None:
                self.file.mux(self.stream.encode())
        finally:
            self.file.close()


class _Pass:
    """Readings of one track and the clearest crop for every text."""

    def __init__(self):
        self.history: list[PlateResult] = []
        self.times: list[float] = []
        self.best: dict[str, tuple[PlateResult, float, np.ndarray]] = {}

    def similar(self, text):
        return any(SequenceMatcher(None, text, known, autojunk=False).ratio() >= .6 for known in self.best)

    def add(self, plate, time, image):
        self.history.append(replace(plate, crop=None))
        self.times.append(time)
        if plate.text not in self.best or plate.confidence > self.best[plate.text][0].confidence:
            l, t, r, b = plate.bbox
            self.best[plate.text] = self.history[-1], time, image[max(0, t):b, max(0, l):r].copy()

    def result(self) -> VideoPlate:
        text = vote(self.history).text
        best, time, crop = self.best[text]
        return VideoPlate(text, best.confidence, self.times[0], self.times[-1], time,
                          sum(p.text == text for p in self.history), best, crop)


def _merge(plates, gap):
    """Join passes of the same text separated by at most gap seconds."""
    out: list[VideoPlate] = []
    for p in sorted(plates, key=lambda p: p.start):
        same = next((q for q in reversed(out) if q.text == p.text and p.start - q.end <= gap), None)
        if same is None:
            out.append(p)
            continue
        if p.confidence > same.confidence:
            same.confidence, same.best_time, same.best, same.crop = p.confidence, p.best_time, p.best, p.crop
        same.end, same.readings = max(same.end, p.end), same.readings + p.readings
    return out


def read_video(recognizer, source, output: str | Path | None = None, min_readings: int = 2,
               merge_gap: float = 5., progress: Callable[[float], object] | None = None,
               fps: float | None = 5., **options) -> list[VideoPlate]:
    """Read a video file and return one result per passing plate, in order of appearance.

    A plate needs min_readings equal readings. The same text seen again within merge_gap seconds
    counts as one pass. output writes a marked copy without sound. progress receives 0 to 1.
    fps, roi, start, end and tracker options are those of iter_video().
    """
    if is_live(source):
        raise ValueError("read_video() needs a file. Use iter_video() or stream() for cameras")
    if min_readings < 1 or merge_gap < 0:
        raise ValueError("Expected min_readings >= 1 and merge_gap >= 0")
    if output is not None and Path(output).resolve() == Path(source).resolve():
        raise ValueError("Choose a different output path")
    begin, stop = options.get("start") or 0., options.get("end")
    length = duration(source) if progress else None
    if length is not None and stop is not None:
        length = min(length, stop)
    passes: dict[int, list[_Pass]] = {}
    writer = _Writer(output) if output is not None else None
    try:
        for frame in iter_video(recognizer, source, fps=fps, all_frames=writer is not None, **options):
            for plate in frame.readings:
                groups = passes.setdefault(plate.track_id or 0, [])
                # The next vehicle may stop on the same spot and continue the track with another text.
                same = next((g for g in groups if g.similar(plate.text)), None)
                if same is None:
                    same = _Pass()
                    groups.append(same)
                same.add(plate, frame.time, frame.image)
            if writer:
                writer.add(recognizer.annotate(frame.image, frame.plates) if frame.plates else frame.image,
                           frame.time - begin)
            if progress and length and length > begin:
                progress(min(1., (frame.time - begin) / (length - begin)))
    finally:
        if writer:
            writer.close()
    if progress:
        progress(1.)
    return [p for p in _merge([p.result() for g in passes.values() for p in g], merge_gap) if p.readings >= min_readings]
