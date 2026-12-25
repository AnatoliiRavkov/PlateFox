"""Run the example scripts on a generated video with the bundled model."""
import json
import random
import runpy
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from PIL import Image

from training.generate import render

EXAMPLES = Path(__file__).parents[2] / "examples"
MODEL = ["--model", "synthetic"]
PLATE = "AA1234BB"


def run(name, *args):
    runpy.run_path(str(EXAMPLES / name))["main"]([str(a) for a in args])


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    """A plate that grows for two seconds, and one of its frames as a photo."""
    av = pytest.importorskip("av")
    folder = tmp_path_factory.mktemp("media")
    crop = render(PLATE, random.Random(3))
    with av.open(str(folder / "clip.mp4"), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt, stream.bit_rate = 960, 540, "yuv420p", 8_000_000
        for i in range(20):
            scene = Image.new("RGB", (960, 540), (70, 80, 90))
            width = 220 + 8 * i
            scene.paste(crop.resize((width, width * 112 // 520)), (200 + 5 * i, 200))
            out.mux(stream.encode(av.VideoFrame.from_image(scene)))
        out.mux(stream.encode())
    scene.save(folder / "photo.png")
    return folder


def test_command_line_reports_plates(media, tmp_path, capsys):
    from platefox.cli import main
    main(["video", str(media / "clip.mp4")])
    assert [p["text"] for p in json.loads(capsys.readouterr().out)] == [PLATE]
    main(["video", str(media / "clip.mp4"), "--report", str(tmp_path / "p.csv"), "--crops", str(tmp_path / "crops"),
          "--output", str(tmp_path / "out.mp4"), "--roi", "0", "0.2", "1", "1"])
    assert PLATE in (tmp_path / "p.csv").read_text("utf8")
    assert len(list((tmp_path / "crops").iterdir())) == 1 and (tmp_path / "out.mp4").stat().st_size > 1000


def test_photo_examples(media, tmp_path, capsys):
    run("image.py", media / "photo.png", "--marked", tmp_path / "m.png", *MODEL)
    run("batch.py", media / "photo.png", media / "photo.png", *MODEL)
    assert capsys.readouterr().out.count(PLATE) == 3 and (tmp_path / "m.png").exists()


@pytest.mark.parametrize("name,expected", [("video.py", PLATE), ("video_frames.py", "Most plates at once: 1"),
                                           ("video_direction.py", "approaching")])
def test_video_examples(media, capsys, name, expected):
    run(name, media / "clip.mp4", *MODEL)
    assert expected in capsys.readouterr().out


def test_search_accepts_cyrillic_and_a_misread_character(media, capsys):
    run("video_search.py", "АА1234ВВ", media / "clip.mp4", *MODEL)
    run("video_search.py", "AA1239BB", media / "clip.mp4", *MODEL)
    run("video_search.py", "KH7777OP", media / "clip.mp4", *MODEL)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[-1] for line in lines] == ["exact", "similar"]


def test_folder_resumes_and_skips_broken_files(media, tmp_path, capsys):
    source = tmp_path / "card"
    source.mkdir()
    (source / "a.mp4").write_bytes((media / "clip.mp4").read_bytes())
    (source / "b.mp4").write_bytes(b"broken")
    table = tmp_path / "plates.csv"
    run("video_folder.py", source, table, *MODEL)
    run("video_folder.py", source, table, *MODEL)
    assert table.read_text("utf8").count(PLATE) == 1
    assert capsys.readouterr().out.count("b.mp4: skipped") == 2


def test_snapshots(media, tmp_path):
    run("video_snapshots.py", media / "clip.mp4", tmp_path, *MODEL)
    assert PLATE in (tmp_path / "index.html").read_text("utf8")
    assert Image.open(tmp_path / "0000-frame.jpg").size == (960, 540)


def test_blur_makes_the_plate_unreadable(media, tmp_path):
    from platefox import PlateRecognizer
    run("video_blur.py", media / "clip.mp4", tmp_path / "safe.mp4", *MODEL)
    run("video_blur.py", media / "photo.png", tmp_path / "safe.png", *MODEL)
    with PlateRecognizer() as reader:
        assert reader.read_video(tmp_path / "safe.mp4", min_readings=1) == []
        assert reader.recognize(tmp_path / "safe.png") == []


def test_gate(media, tmp_path, capsys):
    allowed = tmp_path / "allowed.txt"
    allowed.write_text("аа 1234 вв\n", "utf8")
    run("gate.py", allowed, media / "clip.mp4", "--confidence", ".3", *MODEL)
    allowed.write_text("KH7777OP\n", "utf8")
    run("gate.py", allowed, media / "clip.mp4", "--confidence", ".3", *MODEL)
    assert capsys.readouterr().out.split() == ["OPEN", PLATE, "DENIED", PLATE]


def test_database(media, tmp_path, capsys):
    run("sqlite_log.py", "log", tmp_path / "p.db", media / "clip.mp4", *MODEL)
    run("sqlite_log.py", "show", tmp_path / "p.db")
    assert capsys.readouterr().out.count(PLATE) == 1


def test_server_and_webhook(media, monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from platefox import PlateRecognizer
    with PlateRecognizer() as reader:
        server = runpy.run_path(str(EXAMPLES / "http_server.py"))["create"](reader, 0)
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/"
        with urlopen(url, (media / "photo.png").read_bytes(), timeout=30) as answer:
            assert [p["text"] for p in json.load(answer)["plates"]] == [PLATE]
        with pytest.raises(HTTPError, match="400"):
            urlopen(url, b"text", timeout=30)
        server.shutdown()
        server.server_close()
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    receiver = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=receiver.serve_forever, daemon=True).start()
    monkeypatch.setenv("PLATE_WEBHOOK", f"http://127.0.0.1:{receiver.server_port}/")
    run("webhook.py", media / "clip.mp4", *MODEL)
    receiver.shutdown()
    receiver.server_close()
    assert [e["text"] for e in got] == [PLATE]


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.py")), ids=lambda p: p.name)
def test_examples_compile_and_are_listed(path):
    compile(path.read_text("utf8"), str(path), "exec")
    assert path.name in (EXAMPLES / "README.md").read_text("utf8")
