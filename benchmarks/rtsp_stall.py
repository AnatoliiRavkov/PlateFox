"""Probe PyAV RTSP timeouts against a loopback server that accepts but never replies."""

import json
import socket
from threading import Event, Thread
from time import monotonic

from platefox.stream import latest


def probe(reconnect):
    """Measure a stalled handshake, optionally requiring a second connection."""
    stop = Event()
    accepted = []
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        server.settimeout(0.1)
        port = server.getsockname()[1]

        def stall():
            sockets = []
            try:
                while not stop.is_set():
                    try:
                        conn, _ = server.accept()
                    except socket.timeout:
                        continue
                    sockets.append(conn)
                    accepted.append(monotonic())
                    if reconnect and len(sockets) >= 2:
                        stop.set()
            finally:
                for conn in sockets:
                    conn.close()

        worker = Thread(target=stall, daemon=True)
        worker.start()
        start = monotonic()
        error = None
        try:
            list(latest(f"rtsp://127.0.0.1:{port}/unresponsive", stop, 0.5, reconnect))
        except ConnectionError as exc:
            error = str(exc)
        finally:
            stop.set()
            worker.join(2)
        elapsed = monotonic() - start
        if worker.is_alive() or len(accepted) < 1 + int(reconnect) or elapsed > 6:
            raise RuntimeError("RTSP timeout or reconnect check failed")
        if not reconnect and (not error or "rtsp://" in error):
            raise RuntimeError("Expected sanitized capture failure")
        return {
            "reconnect": reconnect,
            "connections": len(accepted),
            "seconds": round(elapsed, 3),
        }


if __name__ == "__main__":
    print(json.dumps([probe(False), probe(True)]))
