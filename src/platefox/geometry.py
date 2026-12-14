import numpy as np
from PIL import Image

from .types import Detection


def letterbox(im, size):
    """Return padded image and exact inverse mapping parameters."""
    w,h = size
    ratio = min(w/im.width,h/im.height)
    a,b = max(1,round(im.width*ratio)),max(1,round(im.height*ratio))
    x,y = (w-a)//2,(h-b)//2
    out = Image.new("RGB", (w,h), (114,)*3)
    out.paste(im.resize((a,b),Image.Resampling.BILINEAR), (x,y))
    return out, (x,y,a/im.width,b/im.height)


def order(points):
    """Return TL TR BR BL for a convex plate, assuming upright text."""
    pts = np.asarray(points, np.float32).reshape(4,2)
    delta = pts-pts.mean(0)
    pts = pts[np.argsort(np.arctan2(delta[:,1],delta[:,0]))]
    pts = np.roll(pts,-np.argmin(pts.sum(1)),axis=0)
    edges = np.roll(pts,-1,axis=0)-pts
    following = np.roll(edges,-1,axis=0)
    if not np.all(edges[:,0]*following[:,1]-edges[:,1]*following[:,0]>0):
        raise ValueError("Invalid corners")
    return pts


class PlateRectifier:
    """Warp supplied corners or use a bounded crop."""
    def __init__(self, padding=.0):
        if padding < 0:
            raise ValueError("Negative padding")
        self.padding = padding

    def crop(self, im: Image.Image | np.ndarray, d: Detection) -> Image.Image:
        """Rectify a single detection."""
        x,y,r,b = d.bbox
        dx,dy = round((r-x)*self.padding),round((b-y)*self.padding)
        if isinstance(im, np.ndarray):
            from .preprocessing import read
            if d.corners is None:
                return read(im[max(0,y-dy):b+dy, max(0,x-dx):r+dx])
            # Convert only the region required by the warp, not the full video frame.
            points = np.asarray(d.corners,dtype=np.float32)
            if points.shape!=(4,2) or not np.isfinite(points).all():
                return self.crop(im,Detection(d.bbox,d.confidence))
            expanded=points+(points-points.mean(0))*2*self.padding
            lo=np.maximum(0,np.floor(expanded.min(0))-2).astype(int)
            hi=np.minimum(im.shape[1::-1],np.ceil(expanded.max(0))+3).astype(int)
            if np.any(hi<=lo):
                return self.crop(im,Detection(d.bbox,d.confidence))
            try:
                order(points)
            except ValueError:
                return self.crop(im,Detection(d.bbox,d.confidence))
            region=read(im[lo[1]:hi[1],lo[0]:hi[0]])
            shifted=Detection((0,0,*region.size),d.confidence,(points-lo).tolist())
            return self.crop(region,shifted)
        if d.corners is not None:
            try:
                pts = order(d.corners)
            except ValueError:
                return self.crop(im,Detection(d.bbox,d.confidence))
            pts += (pts-pts.mean(0))*2*self.padding
            a,c,e,f = np.linalg.norm(pts-np.roll(pts,1,axis=0),axis=1)
            w,h = round(max(c,f)),round(max(a,e))
            if 1 < min(w,h) and max(w,h) <= 3*max(im.size):
                dst = np.asarray([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32)
                try:
                    import cv2
                except ImportError:
                    rows: list[list[float]] = []
                    for x0,y0 in dst:
                        u,v = pts[len(rows)//2]
                        rows.extend([[x0,y0,1,0,0,0,-u*x0,-u*y0],
                                     [0,0,0,x0,y0,1,-v*x0,-v*y0]])
                    coeff = np.linalg.solve(rows,pts.ravel())
                    return im.transform((w,h),Image.Transform.PERSPECTIVE,coeff.tolist(),Image.Resampling.BILINEAR)
                mat = cv2.getPerspectiveTransform(pts,dst)
                return Image.fromarray(cv2.warpPerspective(np.asarray(im),mat,(w,h)))
        return im.crop((max(0,x-dx),max(0,y-dy),min(im.width,r+dx),min(im.height,b+dy)))
