from pathlib import Path
from threading import Event
from time import perf_counter
from typing import overload

import numpy as np
from PIL import ImageDraw, ImageOps

from .detector import PlateDetector
from .geometry import PlateRectifier
from .model_manager import BUILTIN, ModelManager
from .ocr import PlateOCR
from .preprocessing import Source, enhance, read, read_bgr
from .runtime import LOG, Network, provider
from .types import Detection, PlateResult
from .validator import PlateValidator

# Lowest detector score a weak_box_ocr proposal may have; readable weak val boxes all scored >= 0.3.
WEAK_FLOOR = .3
# The detector was not trained on red plates and scores them lower; OCR must then be this sure.
RED_FLOOR, RED_SURE = .2, .95
# The 1995 reader invents weak texts on other plates, mostly two-row ones. Correct texts rarely score lower;
# on nearly square crops the limit is the one for steep plates.
SURE_1995, SQUARE_SURE_1995 = .9, .95
# Long side of the detector input for photos that are not square, chosen on dashcam photos (BENCHMARK.md).
# ua-dashcam keeps its scale and only drops the empty bars: small plates are found in the tiles.
WIDE_SIDE = {"ua-balanced": 576, "ua-auto": 576, "ua-accurate": 576, "ua-nano": 576, "ua-dashcam": 512}
# ua-accurate makes twice as many mistakes on compact plates with INT8 networks (BENCHMARK.md).
INT8_PROFILES = ("ua-balanced", "ua-auto", "ua-dashcam", "ua-nano")
# A symbol below this is more likely wrong than right, whatever the mean confidence of the text.
SURE_SYMBOL = .5

def _is_1995(text):
    return len(text)==7 and text[:5].isdigit() and text[5:].isalpha()


class PlateRecognizer:
    """Offline ANPR pipeline. Default profile is the synthetic baseline."""
    def __init__(self, device="auto", country="auto", model="synthetic",
                 detection_threshold=.4, recognition_threshold: float | None=None, iou_threshold=.45,
                 padding=0., tile_size=None, validate=True, return_crop=False,
                 retry=False, model_dir=None, offline=False, auto_download=False,
                 intra_op_num_threads=1, inter_op_num_threads=1, countries_dir=None,
                 corner_model=None, preprocessing="pillow", ua_stacked: bool=False,
                 ua_cyrillic: bool=False, recover: bool=False, ua_standard: bool=False,
                 ua_sequence: bool=False, ocr_manifest: str | Path | None=None,
                 secondary_ocr: str | Path | None=None, refine_corners: bool=False,
                 multiscale: bool=False, detector_manifest: str | Path | None=None,
                 adaptive_zoom: bool=False, compact_ocr_manifest: str | Path | None=None,
                 zoom_threshold: float=.1, compact_retry: bool=False,
                 fallback: "PlateRecognizer | None"=None, fallback_threshold: float=.95,
                 field_ocr_manifest: str | Path | None=None,
                 field_candidates: int | None=None, three_row_retry: bool=False,
                 ua_1995_manifest: str | Path | None=None, low_light_retry: bool=False,
                 ua_format_route: tuple[float, float] | None=None,
                 retry_views: int | str | None="auto",
                 ua_format_prior: bool=True,
                 closeup_ocr: bool=True,
                 weak_box_ocr: float | None=None,
                 tile_roi: tuple[float, float, float, float] | None=None,
                 transit_plates: bool=False,
                 transit_manifest: str | Path | None=None,
                 square_1995_manifest: str | Path | None=None,
                 int8: bool=False):
        from .hub import PROFILES
        if int8 and model not in INT8_PROFILES:
            raise ValueError("int8 works with the profiles "+", ".join(INT8_PROFILES))
        manager = ModelManager(model_dir,offline,auto_download)
        self._margin_retry = False
        tile_stride = .75
        self._known_formats = model=="pl"  # a Polish text must look like a plate: signs and cut plates do not
        if isinstance(model,str) and model in PROFILES:
            if any((ua_standard,ua_sequence,ocr_manifest,detector_manifest,secondary_ocr,
                    ua_1995_manifest,compact_ocr_manifest,field_ocr_manifest)):
                raise ValueError("Choose a PlateFox profile or explicit model manifests")
            try:
                import cv2  # noqa: F401
            except ImportError as exc:
                raise ImportError("Install platefox[opencv] for PlateFox profiles") from exc
            assets=manager.install_profile(model)
            detector_manifest=assets.get("detector-large") or assets["detector"]
            ocr_manifest=assets.get("modern") or assets.get("road") or assets.get("polish") or assets["legacy"]
            if int8 and provider(device)!="CPUExecutionProvider":
                LOG.warning("int8 is for the CPU only, using the usual networks")
            elif int8:
                quick=manager.install_profile("ua-int8")
                detector_manifest=quick["detector-large-int8" if "detector-large" in assets else "detector-int8"]
                if "modern" not in assets:  # the small reader of ua-nano is not faster in INT8
                    ocr_manifest=quick["road-int8"]
            preprocessing="opencv"
            self._margin_retry = "road" in assets
            if model=="ua-auto":
                ua_1995_manifest=assets["legacy"]
            square_1995_manifest=square_1995_manifest or assets.get("square")
            if model=="ua-dashcam":
                # Selected on dashcam dev trips (BENCHMARK.md). tile_roi=(0, 0, 1, 1) tiles the whole frame.
                if tile_size is None:
                    # Three tiles across a 1080p frame instead of four; the whole-frame pass finds wide plates.
                    tile_size,tile_stride = 720,.84
                tile_roi=(0,.28,1,.94) if tile_roi is None else tile_roi
                recognition_threshold=.98 if recognition_threshold is None else recognition_threshold
                weak_box_ocr=.98 if weak_box_ocr is None else weak_box_ocr  # 1.0 switches it off in practice
            if model=="pl":
                recognition_threshold=.9 if recognition_threshold is None else recognition_threshold
            if model=="ua-accurate":
                compact_ocr_manifest=assets["compact"]
                field_ocr_manifest=assets["fields"]
                # Below 0.9 no reading on the earlier dashcam and compact photos was right (BENCHMARK.md).
                recognition_threshold=.9 if recognition_threshold is None else recognition_threshold
                adaptive_zoom=three_row_retry=True
                field_candidates=6 if field_candidates is None else field_candidates
                zoom_threshold=.25 if zoom_threshold==.1 else zoom_threshold
                # Selected on even ua_compact frames: caps the slow tail of field retries.
                retry_views=600 if retry_views=="auto" else retry_views
        recognition_threshold = .7 if recognition_threshold is None else recognition_threshold
        if three_row_retry and field_ocr_manifest is None:
            raise ValueError("three_row_retry requires field_ocr_manifest")
        self.three_row_retry = three_row_retry
        if retry_views == "auto":
            retry_views = None
        if retry_views is not None and (not isinstance(retry_views, int) or retry_views < 0):
            raise ValueError("retry_views must be a non-negative integer or None")
        self.retry_views = retry_views
        self.closeup_ocr = closeup_ocr
        if weak_box_ocr is not None and (isinstance(weak_box_ocr, str) or not 0 < weak_box_ocr <= 1):
            raise ValueError("weak_box_ocr must be in (0, 1] or None")
        self.weak_box_ocr = weak_box_ocr
        self._retry_left: int | None = None
        if field_candidates is not None and (not isinstance(field_candidates,int) or field_candidates < 1):
            raise ValueError("field_candidates must be a positive integer")
        self.field_candidates = field_candidates
        if not 0 <= fallback_threshold <= 1:
            raise ValueError("fallback_threshold must be in [0, 1]")
        self.fallback = fallback
        self.fallback_threshold = fallback_threshold
        self.compact_retry = compact_retry
        self.adaptive_zoom = adaptive_zoom
        self.low_light_retry = low_light_retry
        self.refine_corners = refine_corners
        self.multiscale = multiscale
        if sum((ua_standard,ua_sequence,ocr_manifest is not None))>1:
            raise ValueError("Choose one single-line UA OCR model")
        self.recover = recover
        self.ua_stacked = ua_stacked
        self._letter_args = (BUILTIN/"ua_letters.json",manager,device,
                             intra_op_num_threads,inter_op_num_threads)
        self.ua_cyrillic = ua_cyrillic
        self.letters = Network(*self._letter_args) if ua_cyrillic else None
        self.mixed: Network | None = None
        if detector_manifest is not None and (ocr_manifest is not None or ua_standard or ua_sequence):
            paths = [Path(detector_manifest)]
        elif model=="synthetic":
            paths = [BUILTIN/"region.json",BUILTIN/"glyph.json"]
        elif isinstance(model,(tuple,list)):
            paths = list(model)
        elif Path(model).is_dir():
            paths = [Path(model)/name for name in ("detector.json","ocr.json")]
        else:
            paths = manager.upstream(model,detector_only=ua_standard or ua_sequence or ocr_manifest is not None)
        if detector_manifest is not None:
            paths = [Path(detector_manifest), *paths[1:]]
        if ocr_manifest is not None:
            paths = [paths[0],Path(ocr_manifest)]
        if ua_standard or ua_sequence:
            paths = [paths[0],BUILTIN/("ua_sequence.json" if ua_sequence else "ua_standard.json")]
        detector, ocr = [Network(path,manager,device,intra_op_num_threads,inter_op_num_threads)
                         for path in paths]
        self.detector = PlateDetector(detector,detection_threshold,iou_threshold,tile_size,zoom_threshold,tile_roi,
                                      tile_stride)
        if isinstance(model,str) and detector.name == "CPUExecutionProvider":
            detector.wide = WIDE_SIDE.get(model)
        if preprocessing not in ("opencv", "pillow"):
            raise ValueError("Expected preprocessing='pillow' or 'opencv'")
        cfg = detector.cfg
        self.fast = (preprocessing == "opencv" and cfg["decoder"] == "end2end"
                     and cfg["layout"] == "NCHW" and cfg["color"] in ("RGB", "BGR", "GRAY"))
        secondary = Network(secondary_ocr,manager,device,intra_op_num_threads,inter_op_num_threads) if secondary_ocr else None
        legacy = Network(Path(ua_1995_manifest),manager,device,intra_op_num_threads,inter_op_num_threads) if ua_1995_manifest else None
        if ua_format_route is not None and legacy is None:
            raise ValueError("ua_format_route requires ua-auto or ua_1995_manifest")
        self.ocr = PlateOCR(ocr,secondary,legacy,ua_format_route,ua_format_prior,recognition_threshold)
        self._ocr_1995 = legacy is not None or ocr.cfg.get("slots") == "DDDDDLL"
        if transit_plates and transit_manifest is None:
            if not self.fast:
                raise ValueError("transit_plates requires a Ukrainian profile or preprocessing='opencv'")
            transit_manifest = manager.install_profile("ua-transit")["transit"]
        self.transit: PlateOCR | None = None
        if transit_manifest is not None:
            network = Network(Path(transit_manifest),manager,device,intra_op_num_threads,inter_op_num_threads)
            if network.cfg.get("slots") != "DDLLDDDD" or not self.fast:
                raise ValueError("Transit OCR requires a DDLLDDDD manifest and preprocessing='opencv'")
            self.transit = PlateOCR(network)
        self.square_net: Network | None = None
        if square_1995_manifest is not None:
            self.square_net = Network(Path(square_1995_manifest),manager,device,intra_op_num_threads,inter_op_num_threads)
            if self.square_net.cfg.get("preprocessing") != "square_1995" or not self.fast:
                raise ValueError("Two-row 1995 OCR requires a square_1995 manifest and preprocessing='opencv'")
        self.compact_net = None
        if compact_ocr_manifest is not None:
            compact = Network(Path(compact_ocr_manifest), manager, device,
                              intra_op_num_threads, inter_op_num_threads)
            if ocr.cfg["decoder"] != "ua_cnn" or any(
                compact.cfg.get(k) != ocr.cfg.get(k)
                for k in ("decoder", "size", "slots", "preprocessing")  # each reader decodes its own alphabet
            ):
                raise ValueError("Compact OCR requires compatible UA CNN manifests")
            self.compact_net = compact
            self.ua_stacked = True
        self.field_net = None
        if field_ocr_manifest is not None:
            field = Network(Path(field_ocr_manifest), manager, device,
                            intra_op_num_threads, inter_op_num_threads)
            if (self.compact_net is None or field.cfg["decoder"] != "ua_fields"
                    or field.cfg["alphabet"] != self.compact_net.cfg["alphabet"]
                    or field.cfg["size"] != [128, 24] or detector.cfg["format"] != "xyxy_score_tl_tr_br_bl"
                    or not self.fast):
                raise ValueError("Field OCR requires OpenCV, a corner detector and compatible compact OCR")
            self.field_net = field
        self.rectifier = PlateRectifier(padding)
        self.corner_net = Network(corner_model,manager,device,intra_op_num_threads,inter_op_num_threads) if corner_model else None
        self.validator = PlateValidator(country,countries_dir,("PL",) if self._known_formats else ()) if validate else None
        self.threshold, self.retry, self.return_crop = recognition_threshold,retry,return_crop
        self.stop = Event()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self) -> None:
        """Signal streams to stop and release model sessions."""
        self.stop.set()
        if self.field_net is not None:
            self.field_net.session = None
        if self.compact_net is not None:
            self.compact_net.session = None
        if self.ocr.legacy is not None:
            self.ocr.legacy.net.session = None
        if self.square_net is not None:
            self.square_net.session = None
        if self.transit is not None:
            self.transit.net.session = None
        if self.ocr.secondary is not None:
            self.ocr.secondary.session = None
        if self.letters:
            self.letters.session = None
        if self.mixed:
            self.mixed.session = None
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
        return self._detect([read_bgr(image) if self.fast else read(image)])[0]

    def _detect(self,frames,detector=None,weak=None):
        """``weak``, if a list, receives sub-threshold proposals (score >= floor) per frame."""
        det = self.detector
        floor = WEAK_FLOOR if self.transit is None else RED_FLOOR
        if weak is not None:
            weak[:] = [[] for _ in frames]
        if self.adaptive_zoom and detector is None:
            coarse = [] if weak is not None and det.zoom_threshold <= WEAK_FLOOR else None
            groups = det.detect_zoom(frames, coarse)
            if coarse:
                weak[:] = [[d for d in g if d.confidence >= floor] for g in coarse]
            if self.low_light_retry:
                groups = det.retry_low_light(frames, groups)
        elif self.low_light_retry and detector is None:
            groups = det.detect_low_light(frames)
        elif weak is not None and detector is None and det.threshold > floor:
            # One pass at the floor: NMS keeps stronger boxes, so the strong set is unchanged.
            found = PlateDetector(det.net,floor,det.iou,det.tile,det.zoom_threshold,det.roi,
                                  det.stride).detect_batch(frames)
            groups = [[d for d in g if d.confidence >= det.threshold] for g in found]
            weak[:] = [[d for d in g if d.confidence < det.threshold] for g in found]
        else:
            groups = (detector or det).detect_batch(frames)
        if self.multiscale and detector is None:
            from .detector import nms
            det = self.detector
            for i,frame in enumerate(frames):
                extent = max(frame.shape[:2] if isinstance(frame,np.ndarray) else frame.size)
                if extent <= max(det.net.cfg["size"]) or det.net.cfg["decoder"]=="region":
                    continue
                size = None if det.tile else max(max(det.net.cfg["size"]),round(.5*extent))
                second = PlateDetector(det.net,det.threshold,det.iou,size)
                groups[i] = nms(groups[i]+second.detect_batch([frame])[0],det.iou)
        if self.corner_net:
            tasks = [(im,d) for im,group in zip(frames,groups) for d in group if d.corners is None]
            size = self.corner_net.cfg["size"]
            cnn = self.corner_net.cfg["layout"]=="NCHW"
            inputs=[]
            for im,d in tasks:
                x,y,r,b = d.bbox
                crop = read(im[y:b,x:r]) if isinstance(im,np.ndarray) else im.crop(d.bbox)
                if cnn:
                    import cv2
                    gray=cv2.resize(np.asarray(crop.convert("L")),tuple(size),interpolation=cv2.INTER_AREA)
                    inputs.append(gray.astype(np.float32)[None]/255)
                else:
                    inputs.append(np.asarray(crop.convert("L").resize(size)).ravel()/255)
            for (_,d),out in zip(tasks,self.corner_net.run(inputs)):
                x,y,r,b = d.bbox
                predicted = np.clip(out[0].reshape(4,2),0,1)
                if cnn:
                    from .geometry import order
                    try:
                        ordered=order(predicted)
                    except ValueError:
                        continue
                    if not np.allclose(ordered,predicted) or cv2.contourArea(ordered)<.15:
                        continue
                    d.contour_estimated=True
                d.corners = [(float(x+a*(r-x)),float(y+c*(b-y))) for a,c in predicted]
        if self.refine_corners:
            from .contours import estimate
            for frame,group in zip(frames,groups):
                for d in group:
                    if d.corners is None:
                        d.corners = estimate(frame,d.bbox)
                        d.contour_estimated = d.corners is not None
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

    def recognize_ua_word(self, cropped_plate: Source, *, digits: bool=False) -> PlateResult | None:
        """Read a Ukrainian single-line crop. Enable digits for mixed text. Requires OpenCV."""
        from .cyrillic import word_tiles
        self._check()
        start = perf_counter()
        im = read(cropped_plate)
        tiles = word_tiles(im)
        if not tiles:
            return None
        if digits:
            if self.mixed is None:
                self.mixed = Network(BUILTIN/"ua_mixed.json", *self._letter_args[1:])
            network = self.mixed
        else:
            if self.letters is None:
                self.letters = Network(*self._letter_args)
            network = self.letters
        alphabet = network.cfg["alphabet"]
        rows = [output[0] for output in network.run(tiles)]
        scores = [float(row.max()) for row in rows]
        confidence = sum(scores)/len(scores)
        if confidence < self.threshold or min(scores)<.5:
            return None
        text = "".join(alphabet[row.argmax()] for row in rows)
        alternatives = []
        if digits:
            lookalikes = str.maketrans("О0І1З3В8", "0О1І3З8В")
            for i in np.argsort(scores):
                row = rows[i]
                second = row.argsort()[-2]
                if row[second] >= .1:
                    alternatives.append(text[:i]+alphabet[second]+text[i+1:])
                similar = text[i].translate(lookalikes)
                if similar != text[i]:
                    alternatives.append(text[:i]+similar+text[i+1:])
            alternatives = list(dict.fromkeys(alternatives))
        return PlateResult(text,text,confidence,1.,confidence,None,None,"custom",
                           (0,0,*im.size),None,scores,alternatives,False,(perf_counter()-start)*1000,
                           crop=np.asarray(im)[:,:,::-1].copy() if self.return_crop else None)

    def recognize_batch(self, images: list[Source]) -> list[list[PlateResult]]:
        """Batch detections and all their crops."""
        self._check()
        start = perf_counter()
        frames = [read_bgr(im) if self.fast else read(im) for im in images]
        from .preprocessing import recover_frame
        weak: list | None = [] if self.weak_box_ocr is not None or self.transit is not None else None
        groups = self._detect(frames, weak=weak)
        results = self._predict(frames,groups,start)
        for i,frame in enumerate(frames):
            if results[i] or not self.recover:
                continue
            lifted = recover_frame(frame)
            if lifted is not frame:
                frame = lifted
                groups[i] = self._detect([frame])[0] or groups[i]
            if groups[i]:
                results[i] = self._predict([frame],[groups[i]],start,restore=True)[0]
            det = self.detector
            if results[i] or det.tile or self.multiscale or det.net.cfg["decoder"]=="region":
                continue
            extent = max(frame.shape[:2] if isinstance(frame,np.ndarray) else frame.size)
            if extent < 320:
                continue
            tiled = PlateDetector(det.net,det.threshold,det.iou,round(.6*extent))
            results[i] = self._predict([frame],self._detect([frame],tiled),start,restore=True)[0]
        if self.compact_retry:
            for frame, output in zip(frames, results, strict=True):
                self._retry_compact(frame, output, start)
        if self.field_net is not None:
            from .fields import recover_fields, recover_three_rows
            for frame, output in zip(frames, results, strict=True):
                # Per-frame cap on extra field-network views; None keeps retries unbounded.
                self._retry_left = self.retry_views
                try:
                    cached = recover_fields(self, frame, output, start)
                    if self.three_row_retry:
                        recover_three_rows(self, frame, output, start, cached)
                finally:
                    self._retry_left = None
        if weak:
            self._weak_boxes(frames, groups, weak, results, start)
        if self.closeup_ocr:
            self._closeup(frames, results, start)
        if self.fallback is not None:
            self._fallback_batch(images, results, start)
        return results

    def _weak_boxes(self, frames, groups, weak, results, start):
        """Keep a sub-threshold box only if OCR reads it with weak_box_ocr confidence.

        With a transit reader, weaker red boxes are tried as well.
        """
        from .detector import iou
        from .preprocessing import red_plate

        plain = self.weak_box_ocr is not None
        keep = max(self.weak_box_ocr or 0., self.threshold)

        def wanted(frame, d):
            return (plain and d.confidence >= WEAK_FLOOR
                    or self.transit is not None and red_plate(self.rectifier.crop(frame, d)))

        tasks = [[d for d in candidates
                  if wanted(frames[i], d) and all(iou(d.bbox, s.bbox) < .3 for s in [*groups[i], *results[i]])]
                 for i, candidates in enumerate(weak)]
        indices = [i for i, t in enumerate(tasks) if t]
        if not indices:
            return
        found = self._predict([frames[i] for i in indices], [tasks[i] for i in indices], start)
        for i, group in zip(indices, found, strict=True):
            results[i].extend(p for p in group if p.recognition_confidence >=
                              (max(RED_SURE, self.threshold) if p.plate_type == "transit" else keep))

    def _closeup(self, frames, results, start):
        """Read an empty, plate-shaped frame as one crop: the plate fills the photo."""
        for i, frame in enumerate(frames):
            if results[i]:
                continue
            h, w = frame.shape[:2] if isinstance(frame, np.ndarray) else frame.size[::-1]
            if not 2.5 <= w / max(1, h) <= 7:
                continue
            found = self._predict([frame], [[Detection((0, 0, w, h), 1.)]], start)[0]
            results[i] = [p for p in found if p.recognition_confidence >= max(.9, self.threshold)]

    def _fallback_batch(self, images, results, start):
        """Ask a caller-owned reader only for frames with missing or uncertain results."""
        from .detector import iou

        indices = [i for i, group in enumerate(results)
                   if not group or any(p.recognition_confidence < self.fallback_threshold for p in group)]
        if not indices:
            return
        alternatives = self.fallback.recognize_batch([images[i] for i in indices])
        for i, candidates in zip(indices, alternatives, strict=True):
            group = results[i]
            if not group:
                results[i] = candidates
            else:
                remaining = list(candidates)
                for j, old in enumerate(group):
                    if old.recognition_confidence >= self.fallback_threshold or not remaining:
                        continue
                    k = max(range(len(remaining)), key=lambda k: iou(old.bbox, remaining[k].bbox))
                    candidate = remaining[k]
                    if iou(old.bbox, candidate.bbox) >= .5 and candidate.recognition_confidence > old.recognition_confidence:
                        group[j] = remaining.pop(k)
            for p in results[i]:
                p.processing_ms = (perf_counter() - start) * 1000

    def _retry_compact(self, frame, output, start):
        """Retry weak compact detections at a second scale, preserving other cars."""
        from .detector import iou

        det = self.detector
        if det.tile or self.multiscale or det.net.cfg["decoder"] == "region":
            return
        extent = max(frame.shape[:2] if isinstance(frame, np.ndarray) else frame.size)
        if extent < 320:
            return

        def compact(p):
            x, y, r, b = p.bbox
            return .65 <= (r-x)/max(1, b-y) <= 2.3

        weak = [i for i,p in enumerate(output) if compact(p) and p.recognition_confidence < .99]
        if output and not weak:
            return
        retry = PlateDetector(det.net, min(.15, det.threshold), det.iou, round(.65*extent))
        boxes = [d for d in self._detect([frame], retry)[0] if compact(d)]
        if not boxes:
            return
        candidates = self._predict([frame], [boxes], start)[0]
        if not output:
            output.extend(p for p in candidates if p.recognition_confidence >= .9)
            return
        for p in sorted(candidates, key=lambda r: -r.recognition_confidence):
            if not weak:
                break
            i = max(weak, key=lambda j: iou(output[j].bbox, p.bbox))
            old = output[i]
            if iou(old.bbox, p.bbox) >= .5 and p.recognition_confidence > old.recognition_confidence:
                output[i] = p
                weak.remove(i)

    def _predict(self,frames,groups,start,restore=False):
        output: list[list[PlateResult]] = [[] for _ in frames]
        tasks = [(i,d) for i,group in enumerate(groups) for d in group]
        crops = [self.rectifier.crop(frames[i],d) for i,d in tasks]
        predictions = self.ocr.recognize_batch(crops) if crops else []
        candidates = [j for j,(_,d) in enumerate(tasks) if d.contour_estimated]
        if candidates:
            originals = [self.rectifier.crop(frames[tasks[j][0]],Detection(tasks[j][1].bbox,tasks[j][1].confidence))
                         for j in candidates]
            for j,original,other in zip(candidates,originals,self.ocr.recognize_batch(originals),strict=True):
                scores = predictions[j][1]
                if sum(other[1])/max(1,len(other[1])) > sum(scores)/max(1,len(scores)):
                    predictions[j] = other
                    crops[j] = original
        if self.recover and not restore and self.rectifier.padding == 0:
            # Retry marginal perspective crops before deciding the frame is complete.
            indices = [j for j, (_, d) in enumerate(tasks)
                       if d.corners is not None and
                       self.threshold <= sum(predictions[j][1])/max(1, len(predictions[j][1])) < .9]
            if indices:
                wider = PlateRectifier(.025)
                variants = [wider.crop(frames[tasks[j][0]], tasks[j][1]) for j in indices]
                for j, crop, other in zip(indices, variants, self.ocr.recognize_batch(variants), strict=True):
                    if other[0] and sum(other[1])/max(1, len(other[1])) >= .9:
                        predictions[j] = other
                        crops[j] = crop
        if self._margin_retry and crops:
            self._read_steep(crops, predictions)
        if self._margin_retry and self.rectifier.padding == 0:
            self._read_margins(frames, tasks, crops, predictions)
        if self._known_formats and crops:
            self._read_cut(frames, tasks, crops, predictions)
        square = self._read_square(crops, predictions) if self.square_net is not None and crops else set()
        red = self._read_red(crops, predictions, frames, tasks) if self.transit is not None and crops else set()
        if restore and crops:
            from .preprocessing import restore_crop
            variants, owners = [], []
            for j, (crop, (_, scores, _)) in enumerate(zip(crops,predictions)):
                if max(crop.size) > 512 or sum(scores)/max(1,len(scores)) >= self.threshold:
                    continue
                for sigma in (1.5,2.0):
                    variants.append(restore_crop(crop,sigma))
                    owners.append(j)
                if crop.height<=24:
                    i,d = tasks[j]
                    variants.append(PlateRectifier(.1).crop(frames[i],d))
                    owners.append(j)
            if variants:
                for j,other in zip(owners,self.ocr.recognize_batch(variants),strict=True):
                    scores = predictions[j][1]
                    if sum(other[1])/max(1,len(other[1])) > sum(scores)/max(1,len(scores)):
                        predictions[j] = other
        if self.ua_cyrillic and crops:
            from .cyrillic import read_suffixes
            read_suffixes(crops,predictions,self.letters)
        if self.ua_stacked and crops and self.ocr.net.cfg["decoder"] == "ua_cnn":
            from .stacked import recover_compact
            compact_net = self.compact_net or self.ocr.net
            recover_compact(crops, predictions, compact_net)
            # A poor corner estimate can shear narrow letters into the plate edge.
            retry_ids = [
                j for j, (_, det) in enumerate(tasks)
                if det.corners is not None
                and .65 <= (det.bbox[2]-det.bbox[0]) / max(1, det.bbox[3]-det.bbox[1]) <= 2.3
                and sum(predictions[j][1]) / max(1, len(predictions[j][1])) < .98
            ]
            if retry_ids:
                boxes = []
                for j in retry_ids:
                    i, det = tasks[j]
                    boxes.append(self.rectifier.crop(frames[i], Detection(det.bbox, det.confidence)))
                candidates = [predictions[j] for j in retry_ids]
                recover_compact(boxes, candidates, compact_net)
                for j, crop, candidate in zip(retry_ids, boxes, candidates, strict=True):
                    if candidate is not predictions[j]:
                        predictions[j], crops[j] = candidate, crop
        elif self.ua_stacked and crops:
            from .stacked import recover_rows
            recover_rows(frames,tasks,crops,predictions,self.rectifier,self.ocr)
        if self.retry:
            weak = [j for j, (_, scores, _) in enumerate(predictions)
                    if sum(scores)/max(1,len(scores)) < self.threshold]
            if weak:
                improved = self.ocr.recognize_batch([enhance(crops[j],.85,1.25,1.4) for j in weak])
                for j, other in zip(weak, improved, strict=True):
                    scores = predictions[j][1]
                    if sum(other[1])/max(1,len(other[1])) > sum(scores)/max(1,len(scores)):
                        predictions[j] = other
        for j,((i,d),crop,(raw,scores,alts)) in enumerate(zip(tasks,crops,predictions)):
            conf = sum(scores)/max(1,len(scores))
            if not raw or conf<self.threshold or (restore and conf<.9):
                continue
            if self._ocr_1995 and j not in square and _is_1995(raw) and conf < (
                    SQUARE_SURE_1995 if crop.width<=2.3*crop.height else SURE_1995):
                continue
            if self._margin_retry and j not in red and min(scores) < min(SURE_SYMBOL,self.threshold):
                continue
            if j in red:
                text,country,kind = raw,"UA","transit"
            else:
                text,country,kind = self.validator.validate(raw,scores,alts) if self.validator else (raw,None,None)
                if self._known_formats and self.validator and kind is None:
                    continue
            if (self.ocr.legacy is not None or j in square) and self.validator and self.validator.country in (None,"UA"):
                if _is_1995(raw):
                    kind="ua_1995_candidate"
                elif len(raw)==8 and raw[:2].isalpha() and raw[2:6].isdigit() and raw[6:].isalpha():
                    kind=kind or "ua_standard_candidate"
            output[i].append(PlateResult(text,raw,d.confidence*conf,d.confidence,conf,
                country,None,kind,d.bbox,d.corners,scores,alts,text!=raw,
                (perf_counter()-start)*1000,crop=np.asarray(crop)[:,:,::-1].copy() if self.return_crop else None))
        return output

    def _read_red(self, crops, predictions, frames=None, tasks=None):
        """Read white-on-red transit plates (12 AB 3456, T1 AB 2345) from inverted crops.

        A reading below 0.98 needs a second equal one from a wider crop or from corners found by color.
        An unsure reading leaves the ordinary one in place: red light can color a white plate.
        """
        from .preprocessing import flatten_plate, red_corners, red_plate

        def upright(crop):
            view = ImageOps.invert(crop.convert("RGB"))
            if 1.3*view.height < view.width <= 2.3*view.height:
                view = view.resize((3*view.height,view.height))  # seen from the side
            return view

        def score(p):
            return sum(p[1])/max(1,len(p[1]))

        # A loose check: dark and pale photos count, the reader itself rejects ordinary plates.
        indices = [j for j,crop in enumerate(crops) if red_plate(crop,.25,8,.08)]
        found = set()
        if not indices:
            return found
        reads = {j: [p] for j,p in zip(indices,self.transit.recognize_batch([upright(crops[j]) for j in indices]),
                                       strict=True)}
        views = []
        if frames is not None:
            for j in indices:
                if reads[j][0][0] and score(reads[j][0]) >= .98:
                    continue
                i,d = tasks[j]
                views.append((j,upright(PlateRectifier(.06).crop(frames[i],d))))
                corners = red_corners(frames[i],d.bbox)
                if corners is not None:
                    views.extend((j,ImageOps.invert(flatten_plate(frames[i],corners,m))) for m in (.02,.05))
        if views:
            for (j,_),p in zip(views,self.transit.recognize_batch([v for _,v in views]),strict=True):
                reads[j].append(p)
        for j,group in reads.items():
            first = group[0]
            if len(group) == 1:
                if first[0] and score(first) >= RED_SURE:
                    predictions[j] = first
                    found.add(j)
                continue
            texts = [p[0] for p in group if p[0]]
            if not texts:
                continue
            best = max((p for p in group if p[0]),key=lambda p: (texts.count(p[0]),score(p)))
            if texts.count(best[0]) >= 2 and score(best) >= .97:
                predictions[j] = best
                found.add(j)
        return found

    def _read_square(self, crops, predictions, keep=.95):
        """Read two-row 1995 plates where the ordinary one-row pass found nothing sure."""
        from .square import read_square

        indices = [j for j,crop in enumerate(crops)
                   if crop.width <= 2.3*crop.height and crop.width >= crop.height >= 10
                   and sum(predictions[j][1])/max(1,len(predictions[j][1])) < keep]
        found = set()
        for j,p in zip(indices,read_square(self.square_net,[crops[j] for j in indices]),strict=True):
            if p[0]:
                predictions[j] = p
                found.add(j)
        return found

    def _read_steep(self, crops, predictions, sure=.95):
        """Stretch and read plates seen at a steep angle, too narrow for the ordinary pass.

        Two-row plates have the same shape; on them this reading scored below 0.5.
        """
        steep = [j for j,crop in enumerate(crops)
                 if not predictions[j][0] and 1.3*crop.height < crop.width <= 2.3*crop.height]
        if not steep:
            return
        wide = [crops[j].resize((3*crops[j].height,crops[j].height)) for j in steep]
        for j,p in zip(steep,self.ocr.recognize_batch(wide),strict=True):
            if p[0] and sum(p[1])/max(1,len(p[1])) >= sure:
                predictions[j] = p

    def _read_margins(self, frames, tasks, crops, predictions, low=.7, high=.98, sure=.99):
        """Reread uncertain plates with margins: tight corners may cut the outer letters.

        A text replaces the first reading only if two of the three crops agree on it.
        """
        def score(p):
            return sum(p[1])/max(1,len(p[1]))

        weak = [j for j,(_,d) in enumerate(tasks)
                if d.corners is not None and predictions[j][0] and low <= score(predictions[j]) < high]
        if not weak:
            return
        views = [(PlateRectifier(pad).crop(frames[tasks[j][0]],tasks[j][1]),j) for pad in (.03,.06) for j in weak]
        reads = self.ocr.recognize_batch([crop for crop,_ in views])
        for j in weak:
            group = [(predictions[j],crops[j])] + [(p,crop) for p,(crop,k) in zip(reads,views,strict=True) if k==j]
            texts = [p[0] for p,_ in group]
            text = max(texts,key=texts.count)
            best,crop = max(((p,c) for p,c in group if p[0]==text),key=lambda g: score(g[0]))
            if texts.count(text) >= 2 and score(best) >= sure:
                predictions[j],crops[j] = best,crop

    def _read_cut(self, frames, tasks, crops, predictions):
        """Reread AB1234C with margins: a Ukrainian plate without its last letter looks Polish."""
        cut = [j for j,p in enumerate(predictions)
               if len(p[0])==7 and p[0][:2].isalpha() and p[0][2:6].isdigit() and p[0][6].isalpha()]
        views = [(PlateRectifier(self.rectifier.padding+pad).crop(frames[tasks[j][0]],tasks[j][1]),j)
                 for pad in (.06,.1) for j in cut]
        if not views:
            return
        for (crop,j),p in zip(views,self.ocr.recognize_batch([crop for crop,_ in views]),strict=True):
            if (len(p[0])==8 and p[0][:7]==predictions[j][0] and p[0][7].isalpha()
                    and sum(p[1])/8 >= self.threshold):
                predictions[j],crops[j] = p,crop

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

    def iter_video(self, source, fps: float | None=5., **options):
        """Iterate frames of a file or camera with tracked plates. See platefox.video.iter_video."""
        from .video import iter_video
        self._check()
        yield from iter_video(self,source,fps=fps,**options)

    def read_video(self, source, output: str | Path | None=None, **options):
        """List the plates of a video file with times, optionally writing a marked copy. See platefox.video.read_video."""
        from .video import read_video
        self._check()
        return read_video(self,source,output,**options)
