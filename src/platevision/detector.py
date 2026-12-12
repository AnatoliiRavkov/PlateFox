import numpy as np

from .geometry import letterbox
from .preprocessing import spans, plate_features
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


class PlateDetector:
    """Run the connected-component classifier or an end-to-end detector."""
    def __init__(self, network, threshold=.4, iou_threshold=.45, tile_size=None):
        self.net, self.threshold, self.iou, self.tile = network, threshold, iou_threshold, tile_size
        if tile_size is not None and tile_size<32:
            raise ValueError("Tile size too small")

    def detect_batch(self, images):
        """Batch across frames or overlapping tiles and merge by frame."""
        results = [[] for _ in images]
        cfg = self.net.cfg
        tasks, inputs = [], []
        for i,im in enumerate(images):
            if cfg["decoder"]=="region":
                for box in proposals(im):
                    tasks.append((i,box))
                    inputs.append(plate_features(im.crop(box)))
                continue
            step = int(self.tile*.75) if self.tile else max(im.size)
            for y in range(0,im.height,step):
                for x in range(0,im.width,step):
                    tile = im if not self.tile else im.crop((x,y,min(x+self.tile,im.width),min(y+self.tile,im.height)))
                    padded, transform = letterbox(tile,cfg["size"])
                    tasks.append((i,(x,y,*transform)))
                    inputs.append(tensor(padded,cfg))
        for (i,params),out in zip(tasks,self.net.run(inputs) if inputs else []):
            if cfg["decoder"]=="region":
                score = float(out[0][1])
                if score>=self.threshold:
                    results[i].append(Detection(params,score))
                continue
            x,y,px,py,sx,sy = params
            w,h = images[i].size

            def inverse(a,b):
                return (float(np.clip(x+(a-px)/sx,0,w)),float(np.clip(y+(b-py)/sy,0,h)))

            for box,score,points in rows(out):
                if score<self.threshold:
                    continue
                rect = tuple(map(round, (*inverse(*box[:2]),*inverse(*box[2:]))))
                if rect[0]<rect[2] and rect[1]<rect[3]:
                    corners = None if points is None else [inverse(*p) for p in points]
                    results[i].append(Detection(rect,float(score),corners))
        return [nms(group,self.iou) for group in results]
