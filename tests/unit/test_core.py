import hashlib
import io
import json
from threading import Event

import numpy as np
import pytest
from PIL import Image

from platevision.detector import iou, nms
from platevision.geometry import letterbox, order, PlateRectifier
from platevision.model_manager import ModelManager
from platevision.ocr import beam_search, decode
from platevision.preprocessing import read
from platevision.runtime import provider
from platevision.stream import latest
from platevision.tracker import Tracker
from platevision.types import Detection, PlateResult
from platevision.validator import PlateValidator


def test_geometry():
    im = Image.new("RGB",(101,51))
    padded,(x,y,sx,sy) = letterbox(im,(320,320))
    assert padded.size==(320,320) and x==0
    assert (320-2*y)/sy==pytest.approx(51)
    assert 320/sx==101
    assert PlateRectifier(.1).crop(im,Detection((0,0,20,20),1)).size==(22,22)
    corners = [[2,1],[50,3],[48,27],[4,25]]
    assert order(corners[::-1]).tolist()==corners
    with pytest.raises(ValueError):
        order([[0,0]]*4)


def test_warp():
    d = Detection((0,0,60,40),1,[(2,1),(50,3),(48,27),(4,25)])
    assert PlateRectifier().crop(Image.new("RGB",(60,40)),d).size==(48,24)


def test_nms():
    a,b,c = [Detection((x,0,x+10,10),p) for x,p in [(0,.9),(1,.8),(30,.5)]]
    assert nms([c,b,a],.5)==[a,c]
    assert iou(a.bbox,b.bbox)==pytest.approx(9/11)


def test_decoders():
    probs = np.eye(3)[[1,1,0,1,2]]
    assert decode(probs,"_AB",0,True)[0]=="AAB"
    assert decode(probs,"_AB",0)[0]=="AAAB"
    assert beam_search(probs,"_AB",0)[0]=="AAB"
    assert decode(np.array([[.6,.4],[.6,.4]]),"_A",0,True,3)[0]=="A"
    assert decode(np.array([[.2,.8]]),"БА")==("А",[.8],["Б"])


def test_validator():
    v = PlateValidator("UA")
    for score,alt,expected in [(.3,[],"AAO123BB"),(.99,["AA0123BB"],"AAO123BB"),
                               (.3,["AA0123BB"],"AA0123BB")]:
        assert v.validate("AAO123BB",[score]*8,alt)[0]==expected
    assert PlateValidator().classify("CUSTOM")== (None,None)
    assert v.classify("AA1234BB")==("UA","standard")
    assert v.classify("AA1234ZA")[1]=="electric_candidate"


def test_cache(tmp_path,monkeypatch):
    data = b"test payload"
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr("platevision.model_manager.urlopen",lambda *a,**kw:io.BytesIO(data))
    manager = ModelManager(tmp_path,auto_download=True)
    args = "https://example.org/model","a.onnx",sha
    path = manager.fetch(*args)
    path.write_bytes(b"broken")
    with pytest.raises(FileNotFoundError):
        ModelManager(tmp_path,offline=True).fetch(*args)
    assert manager.fetch(*args).read_bytes()==data
    with pytest.raises(ValueError):
        manager.fetch(*args[:2],"f"*64)
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps({"schema":2}))
    with pytest.raises(ValueError):
        manager.resolve(path)


@pytest.mark.parametrize("bad",[b"",b"bad",np.array([]),np.zeros((3,3,2),np.uint8)])
def test_invalid(bad):
    with pytest.raises((OSError,ValueError)):
        read(bad)


def test_provider(monkeypatch,caplog):
    monkeypatch.setattr("platevision.runtime.ort.get_available_providers",lambda:["CPUExecutionProvider"])
    assert provider("cuda")=="CPUExecutionProvider" and "unavailable" in caplog.text


def test_tracking():
    events = []
    t = Tracker(min_confirmations=2,max_track_age=0,callback=lambda e,p:events.append(e))

    def plate(x,text="AA1234BB",confidence=.91):
        return PlateResult(text,text,confidence,1,confidence,None,None,None,(x,0,x+50,12),
                           None,[],[],False,0)
    assert not t.update([plate(0),plate(100)],0)
    assert {p.track_id for p in t.update([plate(1),plate(101)],1)}=={1,2}
    assert not t.update([plate(2,"AA1234BG",.6)],2)
    assert t.update([plate(3)],7)[0].text=="AA1234BB"
    t.finish()
    assert events.count("plate_lost")==2 and "plate_updated" in events


def test_reconnect(monkeypatch,caplog):
    calls = []
    def broken(*args,**kw):
        calls.append(True)
        if len(calls)==1:
            raise OSError("secret")
        yield 42
    monkeypatch.setattr("platevision.stream.frames",broken)
    gen = latest("rtsp://secret",Event(),1,True)
    assert next(gen)==42
    gen.close()
    assert len(calls)>=2 and "secret" not in caplog.text
