"""Small local HTTP service: send a photo, get plates as JSON. Standard library only.

python examples/http_server.py
curl --data-binary @car.jpg http://127.0.0.1:8000/

It has no login. Keep it on 127.0.0.1 or put it behind a server that has one.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from platefox import PlateRecognizer

LIMIT = 20 * 1024 * 1024


def create(reader, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                size = 0
            if not 0 < size <= LIMIT:
                return self.answer(413, {"error": "send an image up to 20 MB"})
            try:
                plates = reader.recognize(self.rfile.read(size))
            except (OSError, ValueError):
                return self.answer(400, {"error": "not an image"})
            self.answer(200, {"plates": [p.to_dict() for p in plates]})

        def answer(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return HTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        print(f"http://127.0.0.1:{args.port}/  Ctrl+C to stop")
        try:
            create(reader, args.port).serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
