import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import PlateRecognizer, __version__
from .benchmark import measure
from .hub import PACKAGES, catalog
from .model_manager import BUILTIN, ModelManager
from .preprocessing import read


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
    """Entry point for platefox."""
    parser = argparse.ArgumentParser(prog="platefox")
    parser.add_argument("--version",action="version",version=__version__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    for name in ("recognize","stream","video","benchmark","doctor"):
        p = sub.add_parser(name)
        p.add_argument("--model",default="synthetic")
        p.add_argument("--model-dir",type=Path)
        p.add_argument("--country",default="auto")
        p.add_argument("--device",default="auto")
        p.add_argument("--preprocessing",choices=["pillow","opencv"],default="pillow")
        p.add_argument("--ua-stacked",action="store_true",help="Retry compact numeric-first plates")
        ua = p.add_mutually_exclusive_group()
        ua.add_argument("--ocr-manifest",type=Path,help="Use a local OCR JSON manifest with the selected detector")
        p.add_argument("--detector-manifest",type=Path,help="Use a local detector JSON manifest")
        p.add_argument("--ua-1995-manifest",type=Path,help="Compare a seven-slot legacy UA CNN with the modern OCR")
        p.add_argument("--secondary-ocr",type=Path,help="Retry weak UA CNN rows with a second local manifest")
        p.add_argument("--refine-corners",action="store_true",help="Estimate missing corners from plate contours")
        p.add_argument("--corner-model",type=Path,help="Local corner regressor manifest")
        p.add_argument("--multiscale",action="store_true",help="Combine full-frame and tiled detection")
        ua.add_argument("--ua-standard",action="store_true",help="Use experimental UA LLDDDDLL single-row OCR")
        ua.add_argument("--ua-sequence",action="store_true",help="Read a whole standard UA row without character segmentation")
        p.add_argument("--recover",action="store_true",help="Retry empty frames with exposure correction, deblurring and tiles")
        p.add_argument("--ua-cyrillic",action="store_true",help="Try Cyrillic lower pair on compact numeric-first plates")
        p.add_argument("--transit-plates",action="store_true",help="Also read red UA transit plates (experimental, needs models download ua-transit)")
        p.add_argument("--int8",action="store_true",help="Faster networks for ua-balanced, ua-auto, ua-dashcam and ua-nano on a CPU (experimental, needs models download ua-int8)")
        p.add_argument("--threads",type=int,default=min(2,os.cpu_count() or 1),help="CPU threads per network (default: 2, or 1 on a single core)")
        if name in ("recognize","video","stream"):
            p.add_argument("source")
        if name=="recognize":
            p.add_argument("--output",type=Path)
        if name=="video":
            p.add_argument("--output",type=Path,help="Write a marked copy of the video, without sound")
            p.add_argument("--report",type=Path,help="Write the list of plates as .csv, .json or .jsonl instead of printing it")
            p.add_argument("--crops",type=Path,help="Save the clearest crop of every plate to this folder")
            p.add_argument("--fps",type=float,default=5.,help="Frames to read per second of video, 0 for all")
            p.add_argument("--roi",type=float,nargs=4,metavar=("LEFT","TOP","RIGHT","BOTTOM"),help="Part of the frame to search, fractions from 0 to 1")
            p.add_argument("--start",type=float,default=0.,help="First second to read")
            p.add_argument("--end",type=float,help="Stop at this second")
            p.add_argument("--min-readings",type=int,default=2,help="Equal readings needed to report a plate")
        if name=="stream":
            p.add_argument("--fps",type=float,default=5.)
        if name=="recognize":
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--cropped",action="store_true",help="Skip detection and read a plate crop")
            mode.add_argument("--ua-word",action="store_true",help="Input is a cropped Ukrainian letters-only plate")
            mode.add_argument("--ua-mixed",action="store_true",help="Input is a cropped Ukrainian word with digits")
            p.add_argument("--annotate",type=Path)
            p.add_argument("--crops",type=Path)
        if name=="benchmark":
            p.add_argument("--image")
            p.add_argument("--runs",type=int,default=30)
    p = sub.add_parser("models")
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--trust-first-download",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--from-dir",type=Path,help="Import pinned PlateFox weights from local files")
    p.add_argument("action",choices=["list","download","verify","info","clear"])
    p.add_argument("profile",nargs="?",default="synthetic",choices=["nano","balanced","accurate","synthetic",*PACKAGES])
    a = parser.parse_args(argv)
    if a.cmd=="models":
        manager = ModelManager(a.model_dir,auto_download=a.action=="download")
        if a.action=="list":
            print("synthetic (bundled), nano, balanced, accurate (external)")
            for name in PACKAGES:
                parts = catalog(name).values()
                pending = any(c["license"]=="LicenseRef-Pending" for c in parts)
                print(name, sum(c["bytes"] for c in parts), "bytes", *["(weights not published)"]*pending)
            return
        if a.action=="clear" and a.profile=="synthetic":
            parser.error("Bundled assets are read-only. Specify a cached profile.")
        if a.from_dir and (a.action!="download" or a.profile not in PACKAGES):
            parser.error("--from-dir requires download and a PlateFox UA profile")
        if a.profile in PACKAGES:
            if a.action=="info":
                print(json.dumps(catalog(a.profile),indent=2))
                return
            if a.action=="clear":
                paths=[manager.root/a.profile/(role+".json") for role in PACKAGES[a.profile]]
                paths=[path for path in paths if path.is_file()]
            else:
                paths=list(manager.install_profile(a.profile,a.from_dir).values())
        else:
            paths = [BUILTIN/"region.json",BUILTIN/"glyph.json"] if a.profile=="synthetic" else manager.upstream(a.profile,a.trust_first_download)
        for path in paths:
            if a.action=="clear":
                if a.profile in PACKAGES:
                    cfg = catalog(a.profile)[path.stem]
                else:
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
                         ua_cyrillic=a.ua_cyrillic,
                         ua_standard=a.ua_standard,
                         ua_sequence=a.ua_sequence,
                         ocr_manifest=a.ocr_manifest,
                         detector_manifest=a.detector_manifest,
                         secondary_ocr=a.secondary_ocr,
                         ua_1995_manifest=a.ua_1995_manifest,
                         refine_corners=a.refine_corners,multiscale=a.multiscale,
                         corner_model=a.corner_model,
                         recover=a.recover,transit_plates=a.transit_plates,int8=a.int8,
                         model_dir=a.model_dir,
                         preprocessing=a.preprocessing,intra_op_num_threads=a.threads,ua_stacked=a.ua_stacked,
                         return_crop=bool(getattr(a,"crops",None))) as r:
        if a.cmd=="doctor":
            try:
                import cv2
                cv = cv2.__version__
            except ImportError:
                cv = None
            nets=[r.detector.net,r.ocr.net,r.compact_net,r.field_net]
            if r.ocr.legacy:
                nets.append(r.ocr.legacy.net)
            if r.transit:
                nets.append(r.transit.net)
            for net in nets:
                if net is None:
                    continue
                session = net.load()
                sides = dict(zip("WH",net.cfg.get("size") or ()))  # named in a detector with a free input size
                shape = [x if isinstance(x,int) else sides.get(x,1) for x in session.get_inputs()[0].shape[1:]]
                list(net.run([np.zeros(shape)]))
            print(json.dumps({"python": sys.version,"os": platform.platform(),"arch": platform.machine(),
                                  "ort": ort.__version__,"opencv": cv,"providers": ort.get_available_providers(),
                                  "models": "SHA256 and inference OK"}))
        elif a.cmd=="benchmark":
            image = a.image or np.zeros((1080,1920,3),np.uint8)
            print(json.dumps(measure(r,image,a.runs) | {"input":"file" if a.image else "blank 1080p"}))
        elif a.cmd=="video":
            if a.output and Path(a.source).resolve()==a.output.resolve():
                parser.error("Choose a different output path")
            if a.report and a.report.suffix.lower() not in (".json",".jsonl",".csv"):
                parser.error("Expected .json, .jsonl or .csv")
            shown = -1
            def progress(done):
                nonlocal shown
                if sys.stderr.isatty() and int(100*done)>shown:
                    shown = int(100*done)
                    print(f"\r{shown}%",end="\n" if done>=1 else "",file=sys.stderr,flush=True)
            plates = r.read_video(a.source,a.output,fps=a.fps or None,roi=a.roi,start=a.start,end=a.end,
                                  min_readings=a.min_readings,progress=progress)
            if a.crops:
                a.crops.mkdir(parents=True,exist_ok=True)
                for i,item in enumerate(plates):
                    read(item.crop).save(a.crops/f"{i:04d}-{item.best_time:.1f}s.png")
            save([item.to_dict() for item in plates],a.report)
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
                if a.cropped:
                    plate = r.recognize_plate(path)
                    results = [plate] if plate else []
                elif a.ua_word or a.ua_mixed:
                    word = r.recognize_ua_word(path,digits=a.ua_mixed)
                    results = [word] if word else []
                else:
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
