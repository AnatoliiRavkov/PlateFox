import logging
from contextlib import closing
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

from .tracker import Tracker

LOG = logging.getLogger(__name__)


def frames(source, timeout=5., fps=None, stop=None):
    """Decode files in timestamp order or use FFmpeg network timeouts."""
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
        due = 0.
        for i,frame in enumerate(video.decode(video=0)):
            if stop and stop.is_set():
                break
            if not network and fps:
                t = frame.time if frame.time is not None else i/float(video.streams.video[0].average_rate or 25)
                if t<due-1e-6:
                    continue
                due = t+1/fps
            yield frame.to_ndarray(format="bgr24")


def latest(source,stop,timeout,reconnect):
    """Bound live latency to one queued frame. Never log the source URL."""
    done = Event()
    queue = Queue(maxsize=1)
    errors = []

    def reader():
        while not (done.is_set() or stop.is_set()):
            try:
                with closing(frames(source,timeout,stop=done)) as it:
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
            except Exception as exc:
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


def stream(recognizer,source,fps=None,reconnect=True,timeout=5.,**options):
    """Process a file or live stream, with a tracker isolated per invocation."""
    if timeout<=0 or (fps is not None and fps<=0):
        raise ValueError("Expected positive timeout and fps")
    live = isinstance(source,int) or "://" in str(source)
    tracker = Tracker(**options)
    iterator = latest(source,recognizer.stop,timeout,reconnect) if live else frames(source,timeout,fps,recognizer.stop)
    due = 0.
    try:
        with closing(iterator):
            for frame in iterator:
                if live and fps:
                    if monotonic()<due:
                        continue
                    due = monotonic()+1/fps
                yield from tracker.update(recognizer.recognize(frame))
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
