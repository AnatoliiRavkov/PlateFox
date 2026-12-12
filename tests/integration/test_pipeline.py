import csv
import json

import numpy as np
import pytest

from platevision import PlateRecognizer
from platevision.cli import main
from platevision.model_manager import BUILTIN
from training.generate import scene


@pytest.fixture
def photo(tmp_path):
    im,labels = scene(20000,count=2)
    path = tmp_path/"тест.jpg"
    im.save(path,quality=90)
    return path,{item["text"] for item in labels}


def test_pipeline(photo):
    path,expected = photo
    with PlateRecognizer(device="cpu",offline=True,return_crop=True) as r:
        assert r.ocr.net.session is None
        results = r.recognize([path,path.read_bytes(),str(path)])
        for group in results:
            assert {p.text for p in group}==expected
            for p in group:
                assert r.recognize_plate(p.crop).text==p.text
                assert json.loads(p.to_json())["country"]=="UA"
                assert p.corners is None
        assert r.annotate(path,results[0]).shape==(1080,1920,3)
        assert len(r.detect(path))==2
        assert not r.recognize(np.zeros((60,100,3),np.uint8))
    with pytest.raises(RuntimeError):
        r.detect(path)


def test_corners(photo):
    path,expected = photo
    with PlateRecognizer(corner_model=BUILTIN/"corners.json") as r:
        plates = r.recognize(path)
        assert {p.text for p in plates}==expected
        assert all(len(p.corners)==4 for p in plates)


def test_cli(photo,capsys):
    path,expected = photo
    main(["doctor"])
    assert "inference OK" in capsys.readouterr().out
    main(["models","verify"])
    for ext in ["json","jsonl","csv"]:
        out = path.with_suffix("."+ext)
        main(["recognize",str(path),"--output",str(out),"--annotate",str(path.with_suffix(".png"))])
        with out.open(encoding="utf8") as f:
            rows = csv.DictReader(f) if ext=="csv" else json.load(f) if ext=="json" else map(json.loads,f)
            assert {r["text"] for r in rows}==expected


def test_video(tmp_path):
    av = pytest.importorskip("av")
    src,dst = tmp_path/"car.mp4",tmp_path/"marked.mp4"
    im,labels = scene(20001,(640,360))
    with av.open(str(src),"w") as container:
        stream = container.add_stream("mpeg4",rate=5)
        stream.width,stream.height = im.size
        for i in range(5):
            container.mux(stream.encode(av.VideoFrame.from_image(im)))
        container.mux(stream.encode())
    with PlateRecognizer() as r:
        results = list(r.stream(src,min_confirmations=2))
        assert [p.text for p in results]==[labels[0]["text"]]
    main(["video",str(src),"--output",str(dst)])
    with av.open(str(dst)) as container:
        assert len(list(container.decode(video=0)))==5
