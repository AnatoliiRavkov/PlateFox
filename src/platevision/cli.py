import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import PlateRecognizer, __version__
from .benchmark import measure
from .model_manager import BUILTIN, ModelManager
from .preprocessing import read
from .stream import video


def save(rows,path):
    """Serialize results as JSON, JSONL or CSV."""
    if not path:
        print(json.dumps(rows,ensure_ascii=False))
        return
    with path.open("w",encoding="utf8",newline="") as f:
        if path.suffix.lower()==".csv":
            writer = csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["image","text","confidence"])
            writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v) if isinstance(v,(list,tuple)) else v for k,v in row.items()})
        elif path.suffix.lower()==".jsonl":
            for row in rows:
                print(json.dumps(row,ensure_ascii=False),file=f)
        else:
            json.dump(rows,f,ensure_ascii=False,indent=2)


def main(argv=None):
    """Entry point for platevision."""
    parser = argparse.ArgumentParser(prog="platevision")
    parser.add_argument("--version",action="version",version=__version__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    for name in ("recognize","stream","video","benchmark","doctor"):
        p = sub.add_parser(name)
        p.add_argument("--model",default="synthetic")
        p.add_argument("--country",default="auto")
        p.add_argument("--device",default="auto")
        if name in ("recognize","video","stream"):
            p.add_argument("source")
        if name in ("video","recognize"):
            p.add_argument("--output",type=Path,required=name=="video")
        if name=="stream":
            p.add_argument("--fps",type=float,default=5.)
        if name=="recognize":
            p.add_argument("--annotate",type=Path)
            p.add_argument("--crops",type=Path)
        if name=="benchmark":
            p.add_argument("--image")
            p.add_argument("--runs",type=int,default=30)
    p = sub.add_parser("models")
    p.add_argument("--trust-first-download",action="store_true")
    p.add_argument("action",choices=["list","download","verify","info","clear"])
    p.add_argument("profile",nargs="?",default="synthetic",choices=["nano","balanced","accurate","synthetic"])
    a = parser.parse_args(argv)
    if a.cmd=="models":
        manager = ModelManager(auto_download=a.action=="download")
        if a.action=="list":
            print("synthetic (bundled), nano, balanced, accurate (experimental)")
            return
        if a.action=="clear" and a.profile=="synthetic":
            parser.error("Bundled assets are read-only. Specify a cached profile.")
        paths = [BUILTIN/"region.json",BUILTIN/"glyph.json"] if a.profile=="synthetic" else manager.upstream(a.profile,a.trust_first_download)
        for path in paths:
            if a.action=="clear":
                cfg = json.loads(path.read_text())
                file = manager.root/cfg["sha256"]/cfg["file"]
                if file.resolve().parent.parent != manager.root.resolve() or file.suffix!=".onnx":
                    raise ValueError("Invalid cache path")
            else:
                cfg,file = manager.resolve(path)
            if a.action=="clear":
                others = [p for p in manager.root.glob("*/*.json") if p!=path]
                if not any(json.loads(p.read_text()).get("sha256")==cfg["sha256"] for p in others):
                    file.unlink(missing_ok=True)
                path.unlink()
            else:
                print(json.dumps(cfg) if a.action=="info" else f"{file.name} OK")
        return
    with PlateRecognizer(model=a.model,device=a.device,country=a.country,
                         return_crop=bool(getattr(a,"crops",None))) as r:
        if a.cmd=="doctor":
            try:
                import cv2
                cv = cv2.__version__
            except ImportError:
                cv = None
            for part in (r.detector,r.ocr):
                session = part.net.load()
                shape = [x if isinstance(x,int) else 1 for x in session.get_inputs()[0].shape[1:]]
                list(part.net.run([np.zeros(shape)]))
            print(json.dumps(dict(python=sys.version,os=platform.platform(),arch=platform.machine(),
                                  ort=ort.__version__,opencv=cv,providers=ort.get_available_providers(),
                                  models="SHA256 and inference OK")))
        elif a.cmd=="benchmark":
            image = a.image or np.zeros((1080,1920,3),np.uint8)
            print(json.dumps(measure(r,image,a.runs) | {"input":"file" if a.image else "blank 1080p"}))
        elif a.cmd=="video":
            if Path(a.source).resolve()==a.output.resolve():
                parser.error("Choose a different output path")
            video(r,a.source,a.output)
        elif a.cmd=="stream":
            for result in r.stream(int(a.source) if a.source.isdecimal() else a.source,fps=a.fps):
                print(result.to_json(),flush=True)
        else:
            root = Path(a.source)
            if a.annotate and a.annotate.resolve()==root.resolve():
                parser.error("Use a different annotation destination")
            if a.output and a.output.suffix.lower() not in (".json",".jsonl",".csv"):
                parser.error("Expected .json, .jsonl or .csv")
            files = [root] if not root.is_dir() else sorted(p for p in root.iterdir()
                if p.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".webp",".tiff"))
            rows = []
            for path in files:
                results = r.recognize(path)
                rows.extend(dict(image=str(path),**item.to_dict()) for item in results)
                if a.annotate:
                    target = a.annotate/path.name if root.is_dir() else a.annotate
                    target.parent.mkdir(parents=True,exist_ok=True)
                    read(r.annotate(path,results)).save(target)
                if a.crops:
                    a.crops.mkdir(parents=True,exist_ok=True)
                    for i,item in enumerate(results):
                        read(item.crop).save(a.crops/f"{path.name}-{i}.png")
                        read(path).crop(item.bbox).save(a.crops/f"{path.name}-{i}-raw.png")
            save(rows,a.output)
