import logging
import math
from contextlib import closing
from copy import deepcopy
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np

from .tracker import Tracker

LOG = logging.getLogger(__name__)


def upright(frame):
    """BGR pixels turned the way a player shows them: phones store portrait video sideways."""
    pixels = frame.to_ndarray(format="bgr24")
    turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
    return np.ascontiguousarray(np.rot90(pixels, turns)) if turns else pixels


def frames(source, timeout=5., fps=None, stop=None, defer_conversion=False, with_time=False,
           start=0., end=None):
    """Decode files in timestamp order or use FFmpeg network timeouts.

    start and end select a part of a file in seconds. Times count from the start of the file.
    """
    if isinstance(source,int):
        import cv2
        cap = cv2.VideoCapture(source)
        try:
            while cap.isOpened() and not (stop and stop.is_set()):
                ok,frame = cap.read()
                if not ok:
                    break
                yield frame
            raise ConnectionError("Camera disconnected")
        finally:
            cap.release()
    import av
    network = "://" in str(source)
    with av.open(str(source),timeout=(timeout,timeout) if network else None) as video:
        track = video.streams.video[0]
        shift = float(track.start_time * track.time_base) if track.start_time and track.time_base else 0.
        cut = not network and (start or end is not None)
        if start and not network:
            video.seek(int((start + shift) * 1_000_000))
        origin = None
        slot = 0
        previous = None
        for frame in video.decode(video=0):
            if stop and stop.is_set():
                break
            t = None
            if not network and (fps or with_time or cut):
                t = None if frame.time is None else frame.time - shift
                if t is None:
                    period = 1 / float(video.streams.video[0].average_rate or 25)
                    t = previous + period if previous is not None else 0.
                if previous is not None:
                    t = max(previous, t)
                previous = t
                if t < start - 1e-6:
                    continue
                if end is not None and t >= end:
                    break
                if origin is None:
                    origin = t
                if fps:
                    current = math.floor((t - origin) * fps + 1e-6)
                    if current < slot:
                        continue
                    slot = current + 1
            pixels = frame if defer_conversion else upright(frame)
            yield (t, pixels) if with_time else pixels


def ahead(iterator, stop, size=2):
    """Run a file decoder in its own thread, so the next frames are ready when recognition ends.

    Keeps every item and its order. At most ``size`` items wait in memory. Errors reach the caller.
    """
    done = Event()
    queue = Queue(maxsize=size)

    def put(item):
        while not done.is_set():
            try:
                queue.put(item, timeout=.1)
                return True
            except Full:
                continue
        return False

    def reader():
        try:
            with closing(iterator):
                for item in iterator:
                    if not put((item, None)):
                        return
        except BaseException as exc:  # noqa: BLE001 - raised again in the caller's thread
            put((None, exc))
        else:
            put(None)

    worker = Thread(target=reader, daemon=True)
    worker.start()
    try:
        while (entry := queue.get()) is not None:
            if stop.is_set():
                return
            item, error = entry
            if error is not None:
                raise error
            yield item
    finally:
        done.set()
        worker.join()


def latest(source,stop,timeout,reconnect,defer_conversion=False):
    """Bound live latency to one queued frame. Never log the source URL."""
    done = Event()
    queue = Queue(maxsize=1)
    errors = []

    def reader():
        while not (done.is_set() or stop.is_set()):
            try:
                with closing(frames(source,timeout,stop=done,defer_conversion=defer_conversion)) as it:
                    for frame in it:
                        if done.is_set() or stop.is_set():
                            return
                        try:
                            queue.put_nowait(frame)
                        except Full:
                            try:
                                queue.get_nowait()
                            except Empty:
                                LOG.debug("Consumer caught up")
                            queue.put_nowait(frame)
            except (OSError,ValueError,RuntimeError) as exc:
                if not reconnect:
                    errors.append(type(exc).__name__)
                    return
                LOG.warning("Capture interrupted, reconnecting")
            # Propagate worker failures by type only, since messages may contain credentials.
            except Exception as exc:  # noqa: BLE001
                errors.append(type(exc).__name__)
                return
            if not reconnect or done.wait(.5):
                return

    worker = Thread(target=reader,daemon=True)
    worker.start()
    try:
        while not stop.is_set() and (worker.is_alive() or not queue.empty()):
            try:
                yield queue.get(timeout=.1)
            except Empty:
                continue
        if errors:
            raise ConnectionError("Capture failed: "+errors[0])
    finally:
        done.set()
        worker.join(timeout+1)


def stream(recognizer,source,fps=None,reconnect=True,timeout=5.,reuse_identical=False,**options):
    """Track by media time for files. Optionally reuse OCR on byte-identical frames."""
    if timeout<=0 or (fps is not None and fps<=0):
        raise ValueError("Expected positive timeout and fps")
    live = isinstance(source,int) or "://" in str(source)
    tracker = Tracker(**options)
    deferred = live and not isinstance(source,int)
    iterator = latest(source,recognizer.stop,timeout,reconnect,defer_conversion=deferred) if live else ahead(frames(source,timeout,fps,recognizer.stop,with_time=True),recognizer.stop)
    previous = None
    cached = []
    due = 0.
    try:
        with closing(iterator):
            for frame in iterator:
                now = None
                if not live:
                    now, frame = frame
                if live and fps:
                    if monotonic()<due:
                        continue
                    due = monotonic()+1/fps
                if deferred:
                    frame = frame.to_ndarray(format="bgr24")
                if reuse_identical and previous is not None and np.array_equal(previous, frame):
                    results = deepcopy(cached)
                    for result in results:
                        result.processing_ms = 0.
                else:
                    results = recognizer.recognize(frame)
                    if reuse_identical:
                        previous = frame.copy()
                        cached = deepcopy(results)
                yield from tracker.update(results, now=now)
    finally:
        tracker.finish()


def video(recognizer,source,output):
    """Transcode a local video to annotated silent MPEG-4."""
    import av
    with av.open(str(source)) as inp, av.open(str(output),"w") as dest:
        src = inp.streams.video[0]
        enc = dest.add_stream("mpeg4",rate=src.average_rate or 25)
        enc.width,enc.height = src.width,src.height
        enc.pix_fmt = "yuv420p"
        for frame in inp.decode(video=0):
            arr = frame.to_ndarray(format="bgr24")
            marked = recognizer.annotate(arr,recognizer.recognize(arr))
            dest.mux(enc.encode(av.VideoFrame.from_ndarray(marked,format="bgr24")))
        dest.mux(enc.encode())
