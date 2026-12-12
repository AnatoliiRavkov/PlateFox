from pathlib import Path
from typing import overload
from time import perf_counter
from threading import Event

import numpy as np
from PIL import ImageDraw

from .detector import PlateDetector
from .geometry import PlateRectifier
from .model_manager import BUILTIN, ModelManager
from .ocr import PlateOCR
from .preprocessing import read, Source, enhance
from .runtime import Network
from .types import Detection, PlateResult
from .validator import PlateValidator


class PlateRecognizer:
    """Offline ANPR pipeline. Default profile is the synthetic baseline."""
    def __init__(self, device="auto", country="auto", model="synthetic",
                 detection_threshold=.4, recognition_threshold=.7, iou_threshold=.45,
                 padding=0., tile_size=None, validate=True, return_crop=False,
                 retry=False, model_dir=None, offline=False, auto_download=False,
                 intra_op_num_threads=1, inter_op_num_threads=1, countries_dir=None,
                 corner_model=None):
        manager = ModelManager(model_dir,offline,auto_download)
        if model=="synthetic":
            paths = [BUILTIN/"region.json",BUILTIN/"glyph.json"]
        elif isinstance(model,(tuple,list)):
            paths = model
        elif Path(model).is_dir():
            paths = [Path(model)/name for name in ("detector.json","ocr.json")]
        else:
            paths = manager.upstream(model)
        detector, ocr = [Network(path,manager,device,intra_op_num_threads,inter_op_num_threads)
                         for path in paths]
        self.detector = PlateDetector(detector,detection_threshold,iou_threshold,tile_size)
        self.ocr = PlateOCR(ocr)
        self.rectifier = PlateRectifier(padding)
        self.corner_net = Network(corner_model,manager,device,intra_op_num_threads,inter_op_num_threads) if corner_model else None
        self.validator = PlateValidator(country,countries_dir) if validate else None
        self.threshold, self.retry, self.return_crop = recognition_threshold,retry,return_crop
        self.stop = Event()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self) -> None:
        """Signal streams to stop and release model sessions."""
        self.stop.set()
        if self.corner_net:
            self.corner_net.session = None
        for component in (self.detector,self.ocr):
            component.net.session = None

    def _check(self):
        if self.stop.is_set():
            raise RuntimeError("Recognizer closed")

    def detect(self, image: Source) -> list[Detection]:
        """Detect plates without running OCR."""
        self._check()
        return self._detect([read(image)])[0]

    def _detect(self,frames):
        groups = self.detector.detect_batch(frames)
        if self.corner_net:
            tasks = [(im,d) for im,group in zip(frames,groups) for d in group if d.corners is None]
            size = self.corner_net.cfg["size"]
            inputs = [np.asarray(im.crop(d.bbox).convert("L").resize(size)).ravel()/255 for im,d in tasks]
            for (_,d),out in zip(tasks,self.corner_net.run(inputs)):
                x,y,r,b = d.bbox
                predicted = np.clip(out[0].reshape(4,2),0,1)
                d.corners = [(float(x+a*(r-x)),float(y+c*(b-y))) for a,c in predicted]
        return groups

    @overload
    def recognize(self, image: Source) -> list[PlateResult]: ...

    @overload
    def recognize(self, image: list[Source]) -> list[list[PlateResult]]: ...

    def recognize(self, image: Source | list[Source]) -> list[PlateResult] | list[list[PlateResult]]:
        """Recognize one image or a list preserving input order."""
        if isinstance(image,list):
            return self.recognize_batch(image)
        return self.recognize_batch([image])[0]

    def recognize_plate(self, cropped_plate: Source) -> PlateResult | None:
        """Run OCR only. Return None for empty or low-scoring predictions."""
        self._check()
        start = perf_counter()
        im = read(cropped_plate)
        results = self._predict([im],[[Detection((0,0,*im.size),1.)]],start)[0]
        return results[0] if results else None

    def recognize_batch(self, images: list[Source]) -> list[list[PlateResult]]:
        """Batch detections and all their crops."""
        self._check()
        start = perf_counter()
        frames = [read(im) for im in images]
        return self._predict(frames,self._detect(frames),start)

    def _predict(self,frames,groups,start):
        output: list[list[PlateResult]] = [[] for _ in frames]
        tasks = [(i,d) for i,group in enumerate(groups) for d in group]
        crops = [self.rectifier.crop(frames[i],d) for i,d in tasks]
        predictions = self.ocr.recognize_batch(crops) if crops else []
        for (i,d),crop,(raw,scores,alts) in zip(tasks,crops,predictions):
            conf = sum(scores)/max(1,len(scores))
            if self.retry and conf<self.threshold:
                other = self.ocr.recognize_batch([enhance(crop,.85,1.25,1.4)])[0]
                new = sum(other[1])/max(1,len(other[1]))
                if new>conf:
                    raw,scores,alts = other
                    conf = new
            if not raw or conf<self.threshold:
                continue
            text,country,kind = self.validator.validate(raw,scores,alts) if self.validator else (raw,None,None)
            output[i].append(PlateResult(text,raw,d.confidence*conf,d.confidence,conf,
                country,None,kind,d.bbox,d.corners,scores,alts,text!=raw,
                (perf_counter()-start)*1000,crop=np.asarray(crop)[:,:,::-1].copy() if self.return_crop else None))
        return output

    def annotate(self, image: Source, results: list[PlateResult]) -> np.ndarray:
        """Draw results without modifying the input. Return BGR pixels."""
        im = read(image)
        draw = ImageDraw.Draw(im)
        for r in results:
            color = "lime" if r.confidence>=.85 else "orange"
            draw.rectangle(r.bbox,outline=color,width=2)
            for x,y in r.corners or []:
                draw.ellipse((x-3,y-3,x+3,y+3),fill="red")
            label = f"{r.text} {r.confidence:.2f} {r.country or ''} {r.track_id or ''}"
            pos = r.bbox[0],max(0,r.bbox[1]-19)
            draw.text(pos,label,fill=color,stroke_width=2,stroke_fill="black",font_size=15)
        return np.asarray(im)[:,:,::-1].copy()

    def stream(self, source, **options):
        """Iterate tracked results until EOF, close or cancellation."""
        from .stream import stream
        self._check()
        yield from stream(self,source,**options)
