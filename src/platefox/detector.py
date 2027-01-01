import numpy as np

from .geometry import letterbox
from .preprocessing import bgr_tensor, plate_features, spans, wide_tensor
from .runtime import tensor
from .types import Detection


def iou(a,b):
    """Compute intersection over union of xyxy boxes."""
    x = max(0,min(a[2],b[2])-max(a[0],b[0]))
    y = max(0,min(a[3],b[3])-max(a[1],b[1]))
    area = sum((r-l)*(s-t) for l,t,r,s in (a,b))
    return x*y/max(1,area-x*y)


def nms(items, threshold):
    """Suppress overlapping lower-scoring regions."""
    kept = []
    for d in sorted(items,key=lambda d:-d.confidence):
        if all(iou(d.bbox,k.bbox)<=threshold for k in kept):
            kept.append(d)
    return kept


def proposals(im):
    """Find bright connected surfaces by union of adjacent scanline runs."""
    mask = np.asarray(im.convert("L")) > 164
    previous = []
    groups = []
    parent = []

    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in np.flatnonzero(mask.any(1)).tolist():
        current = []
        j = 0
        for x,r in spans(mask[y]):
            if r-x < 2:
                continue
            while j<len(previous) and previous[j][1]<=x:
                j += 1
            ids = []
            for k in range(j,len(previous)):
                left_edge,b,index = previous[k]
                if left_edge>=r:
                    break
                ids.append(root(index))
            if not ids:
                i = len(groups)
                if i >= 50000:
                    return
                groups.append([x,y,r,y+1])
                parent.append(i)
            else:
                i = ids[0]
                g = groups[i]
                g[0],g[2],g[3] = min(x,g[0]),max(r,g[2]),y+1
                for other in ids[1:]:
                    parent[other] = i
                    a,t,b,_ = groups[other]
                    g[0],g[1],g[2] = min(g[0],a),min(g[1],t),max(g[2],b)
            current.append((x,r,i))
        previous = current if y+1<len(mask) and mask[y+1].any() else []
    for i,(x,y,r,b) in enumerate(groups):
        if parent[i]==i and b-y>=12 and 1.25 <= (r-x)/(b-y) <= 6.5:
            # A dark blue registration band may adjoin the white surface.
            left = max(0,x-round((r-x)*.12))
            if x>left:
                band = np.asarray(im.crop((left,y,x,b)),dtype=np.int16)
                blue = ((band[:,:,2]-band[:,:,0])>65).mean(0)>.55
                runs = spans(blue)
                if runs and runs[-1][1]>=x-left-1 and runs[-1][0]>0:
                    x = left+runs[-1][0]
            yield (x,y,r,b)


def rows(outputs):
    """Support split NMS outputs and packed xyxy rows."""
    if len(outputs)==4:
        count,boxes,scores,_ = outputs
        for box,score in zip(boxes[:int(np.ravel(count)[0])],scores.ravel()):
            yield box,score,None
    else:
        for row in np.atleast_2d(outputs[0]):
            if len(row)==7:
                yield row[1:5],row[6],None
            else:
                yield row[:4],row[4],row[5:].reshape(4,2) if len(row)==13 else None


def tile_starts(length: int, size: int | None, stride: float=.75) -> list[int]:
    """Cover an axis with overlapping full tiles, aligning the last to the edge.

    ``stride`` is the largest step between tiles as a part of ``size``.
    """
    if not size or length <= size:
        return [0]
    last = length - size
    step = int(size*stride)
    count = (last + step - 1) // step
    return [round(i * last / count) for i in range(count+1)]


def low_light(im, limit=100.):
    """Return a locally equalized copy of a dim frame, or None for brighter frames.

    Mean luminance below ``limit`` (0-255) triggers CLAHE (clip 3, 8x8 grid) on
    luminance only. Geometry is unchanged, so boxes stay in the original frame.
    """
    import cv2
    array = isinstance(im, np.ndarray)
    data = im if array else np.asarray(im.convert("RGB"))
    step = max(1, max(data.shape[:2]) // 256)
    sample = np.ascontiguousarray(data[::step, ::step])
    gray = sample if sample.ndim == 2 else cv2.cvtColor(
        sample, cv2.COLOR_BGR2GRAY if array else cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) >= limit:
        return None
    clahe = cv2.createCLAHE(3., (8, 8))
    if data.ndim == 2:
        out = clahe.apply(data)
    else:
        code, back = ((cv2.COLOR_BGR2LAB, cv2.COLOR_LAB2BGR) if array
                      else (cv2.COLOR_RGB2LAB, cv2.COLOR_LAB2RGB))
        lab = cv2.cvtColor(data, code)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, back)
    if array:
        return out
    from PIL import Image
    return Image.fromarray(out)


class PlateDetector:
    """Run the connected-component classifier or an end-to-end detector."""
    def __init__(self, network, threshold=.4, iou_threshold=.45, tile_size=None, zoom_threshold=.1,
                 tile_roi=None, tile_stride=.75):
        self.net, self.threshold, self.iou, self.tile = network, threshold, iou_threshold, tile_size
        if not 0 < zoom_threshold <= 1:
            raise ValueError("zoom_threshold must be in (0, 1]")
        self.zoom_threshold = zoom_threshold
        if tile_size is not None and tile_size<32:
            raise ValueError("Tile size too small")
        if tile_roi is not None:
            if tile_size is None:
                raise ValueError("tile_roi requires tile_size")
            if len(tile_roi) != 4 or not (0 <= tile_roi[0] < tile_roi[2] <= 1 and 0 <= tile_roi[1] < tile_roi[3] <= 1):
                raise ValueError("tile_roi must be (left, top, right, bottom) fractions in [0, 1]")
        self.roi = tile_roi
        self.stride = tile_stride

    def _windows(self, width, height):
        """Crops to search: the frame, its tiles, or the frame plus tiles inside ``tile_roi``."""
        if not self.tile:
            return [(0, 0, width, height)]
        l, t, r, b = self.roi or (0, 0, 1, 1)
        l, t, r, b = round(l*width), round(t*height), round(r*width), round(b*height)
        tiles = [(l+x, t+y, min(l+x+self.tile, r), min(t+y+self.tile, b))
                 for y in tile_starts(b-t, self.tile, self.stride)
                 for x in tile_starts(r-l, self.tile, self.stride)]
        tiles = [w for w in tiles if w[0] < w[2] and w[1] < w[3]]
        whole = (0, 0, width, height)
        return [whole] + [w for w in tiles if w != whole] if self.roi else tiles

    def detect_zoom(self, images, weak=None):
        """Recheck at most one weak narrow proposal per frame at double scale.

        ``weak``, if a list, receives per frame the coarse proposals below the threshold.
        """
        if self.tile or self.net.cfg["decoder"] == "region" or self.threshold <= self.zoom_threshold:
            return self.detect_batch(images)
        groups, candidates = self._zoom_candidates(images, coarse_out=weak)
        return self._merge_zoom(groups, candidates, .70, self.threshold)

    def detect_low_light(self, images, limit=100., floor=.05):
        """Single original pass at ``floor`` reused for both output and retry support."""
        if self.net.cfg["decoder"] == "region" or self.threshold <= floor:
            return self.detect_batch(images)
        weak = PlateDetector(self.net, floor, self.iou, self.tile, tile_roi=self.roi,
                             tile_stride=self.stride).detect_batch(images)
        groups = [[d for d in g if d.confidence >= self.threshold] for g in weak]
        return self.retry_low_light(images, groups, limit, floor, weak)

    def retry_low_light(self, images, groups, limit=100., floor=.05, weak=None):
        """Add detections from an equalized copy of dim frames.

        A box from the equalized frame is kept only if the original frame has a
        proposal (score >= floor) with IoU >= 0.5; its score is the mean of both
        and must reach the detection threshold. Results are merged by NMS.
        ``weak`` may hold precomputed original detections at ``floor``.
        """
        if self.net.cfg["decoder"] == "region" or self.threshold <= floor:
            return groups
        indices, enhanced = [], []
        for i, im in enumerate(images):
            lifted = low_light(im, limit)
            if lifted is not None:
                indices.append(i)
                enhanced.append(lifted)
        if not indices:
            return groups
        low = PlateDetector(self.net, floor, self.iou, self.tile, tile_roi=self.roi, tile_stride=self.stride)
        if weak is None:
            found = low.detect_batch([images[i] for i in indices] + enhanced)
            originals, lifted = found[:len(indices)], found[len(indices):]
        else:
            originals, lifted = [weak[i] for i in indices], low.detect_batch(enhanced)
        out = list(groups)
        for k, i in enumerate(indices):
            extra = []
            for d in lifted[k]:
                support = [w.confidence for w in originals[k] if iou(d.bbox, w.bbox) >= .5]
                score = (d.confidence + max(support)) / 2 if support else 0.
                if score >= self.threshold:
                    extra.append(Detection(d.bbox, score, d.corners))
            if extra:
                out[i] = nms(list(groups[i]) + extra, self.iou)
        return out

    def _merge_zoom(self, groups, candidates, overlap, confidence):
        return [
            nms(group + [d for score, d in extra if score >= overlap
                         and d.confidence >= confidence], self.iou)
            for group, extra in zip(groups, candidates, strict=True)
        ]

    def _zoom_candidates(self, images, proposal_scores=None, coarse_out=None):
        coarse = PlateDetector(self.net, self.zoom_threshold, self.iou).detect_batch(images)
        if coarse_out is not None:
            coarse_out[:] = [[d for d in group if d.confidence < self.threshold] for group in coarse]
        candidates = [[] for _ in images]
        groups = [[d for d in group if d.confidence >= self.threshold] for group in coarse]
        crops, offsets = [], []
        for i, (im, group) in enumerate(zip(images, coarse)):
            array = isinstance(im, np.ndarray)
            w, h = im.shape[1::-1] if array else im.size
            side = max(w, h) // 2
            if side < 64:
                continue
            for d in group:
                l, t, r, b = d.bbox
                if d.confidence >= self.threshold or r - l > max(w, h) / 8:
                    continue
                x = max(0, min(w - side, (l + r - side) // 2))
                y = max(0, min(h - side, (t + b - side) // 2))
                crop = im[y:y+side, x:x+side] if array else im.crop((x, y, x+side, y+side))
                crops.append(crop)
                if proposal_scores is not None:
                    proposal_scores[i] = d.confidence
                offsets.append((i, x, y, d.bbox))
                break
        if not crops:
            return groups, candidates
        for (i, x, y, target), group in zip(offsets, self.detect_batch(crops), strict=True):
            for d in group:
                l, t, r, b = d.bbox
                box = (l+x, t+y, r+x, b+y)
                corners = [(a+x, c+y) for a, c in d.corners] if d.corners else None
                candidates[i].append((iou(box, target), Detection(box, d.confidence, corners)))
        return groups, candidates

    def detect_batch(self, images):
        """Batch across frames or overlapping tiles and merge by frame."""
        results = [[] for _ in images]
        cfg = self.net.cfg
        side = getattr(self.net, "wide", None)
        if side:
            self.net.load()  # drops the option if the model does not allow it
            side = self.net.wide
        tasks, inputs = [], []
        sizes = []
        for i,im in enumerate(images):
            bgr = isinstance(im, np.ndarray)
            width, height = im.shape[1::-1] if bgr else im.size
            sizes.append((width, height))
            if cfg["decoder"]=="region":
                for box in proposals(im):
                    tasks.append((i,box))
                    inputs.append(plate_features(im.crop(box)))
                continue
            for x,y,r,b in self._windows(width,height):
                whole = (x,y,r,b) == (0,0,width,height)
                if bgr:
                    tile = im if whole else im[y:b, x:r]
                    data, transform = wide_tensor(tile, cfg, side) if side else bgr_tensor(tile, cfg)
                else:
                    tile = im if whole else im.crop((x,y,r,b))
                    padded, transform = letterbox(tile,cfg["size"])
                    data = tensor(padded,cfg)
                tasks.append((i,(x,y,*transform)))
                inputs.append(data)
        for (i,params),out in zip(tasks,self.net.run(inputs) if inputs else []):
            if cfg["decoder"]=="region":
                score = float(out[0][1])
                if score>=self.threshold:
                    results[i].append(Detection(params,score))
                continue
            def inverse(a,b,transform=params,extent=sizes[i]):
                x,y,px,py,sx,sy = transform
                w,h = extent
                return (float(np.clip(x+(a-px)/sx,0,w)),float(np.clip(y+(b-py)/sy,0,h)))

            for box,score,points in rows(out):
                if score<self.threshold:
                    continue
                rect = tuple(map(round, (*inverse(*box[:2]),*inverse(*box[2:]))))
                if rect[0]<rect[2] and rect[1]<rect[3]:
                    corners = None if points is None else [inverse(*p) for p in points]
                    results[i].append(Detection(rect,float(score),corners))
        return [nms(group,self.iou) for group in results]
