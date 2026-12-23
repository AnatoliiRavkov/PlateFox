from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

Source = str | Path | bytes | np.ndarray | Image.Image


def recover_frame(frame):
    """Lift very dark exposures without modifying the original frame."""
    import cv2
    arr = np.asarray(frame)
    sample = arr[::max(1,arr.shape[0]//100),::max(1,arr.shape[1]//100)]
    high = float(np.percentile(sample,99))
    if 0 < high < 95:
        arr = cv2.convertScaleAbs(arr,alpha=min(5.,215/high))
    else:
        return frame
    return arr if isinstance(frame,np.ndarray) else Image.fromarray(arr)


def restore_crop(crop: Image.Image, sigma: float) -> Image.Image:
    """Approximate inverse Gaussian blur with bounded residual iterations."""
    import cv2
    source = np.asarray(crop,dtype=np.float32)
    estimate = source.copy()
    for _ in range(12):
        estimate += source - cv2.GaussianBlur(estimate,(0,0),sigma)
        np.clip(estimate,0,255,out=estimate)
    return Image.fromarray(estimate.astype(np.uint8))


def read_bgr(source: Source) -> np.ndarray:
    """Decode with OpenCV, keeping native BGR video frames without copying."""
    import cv2
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or not source.size:
            raise ValueError("Expected nonempty uint8 image")
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        if source.ndim != 3 or source.shape[2] not in (3, 4):
            raise ValueError("Expected BGR or BGRA")
        return source if source.shape[2] == 3 else cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
    if isinstance(source, Image.Image):
        return cv2.cvtColor(np.asarray(read(source)), cv2.COLOR_RGB2BGR)
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if not data:
        raise ValueError("Empty image")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    return frame


def bgr_tensor(frame: np.ndarray, cfg: dict):
    """Resize BGR first, then pack directly into a contiguous CHW tensor."""
    import cv2
    h, w = frame.shape[:2]
    tw, th = cfg["size"]
    ratio = min(tw / w, th / h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (tw - rw) // 2, (th - rh) // 2
    resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    if cfg["color"]=="GRAY":
        blob=np.full((1,th,tw),114*cfg["scale"],dtype=np.float32)
        gray=cv2.cvtColor(resized,cv2.COLOR_BGR2GRAY)
        np.multiply(gray,np.float32(cfg["scale"]),out=blob[0,y:y+rh,x:x+rw])
        return blob,(x,y,rw/w,rh/h)
    blob = np.full((3, th, tw), 114 * cfg["scale"], dtype=np.float32)
    pixels = resized[:, :, ::-1] if cfg["color"] == "RGB" else resized
    np.multiply(pixels.transpose(2, 0, 1), np.float32(cfg["scale"]),
                out=blob[:, y:y + rh, x:x + rw])
    return blob, (x, y, rw / w, rh / h)


def read(source: Source) -> Image.Image:
    """Decode an encoded image or uint8 OpenCV BGR array to RGB."""
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or not source.size:
            raise ValueError("Expected nonempty uint8 image")
        if source.ndim == 2:
            return Image.fromarray(source).convert("RGB")
        if source.ndim != 3 or source.shape[2] not in (3, 4):
            raise ValueError("Expected BGR or BGRA")
        # Avoid Pillow's slow per-pixel packing of negative-stride channel views.
        try:
            import cv2
        except ImportError:
            return Image.fromarray(source[:, :, 2::-1])
        return Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
    if isinstance(source, Image.Image):
        if min(source.size) == 0:
            raise ValueError("Empty image")
        return ImageOps.exif_transpose(source).convert("RGB")
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def enhance(im, gamma=1., contrast=1., sharpness=1., clahe=False):
    """Return enhanced copy. Gamma below one brightens shadows."""
    gray = im.convert("L")
    if clahe:
        import cv2
        gray = Image.fromarray(cv2.createCLAHE(2., (4, 4)).apply(np.asarray(gray)))
    if gamma != 1:
        gray = gray.point([round(255*(x/255)**gamma) for x in range(256)])
    gray = ImageEnhance.Contrast(gray).enhance(contrast)
    return ImageEnhance.Sharpness(gray).enhance(sharpness).convert("RGB")


def spans(mask):
    """Find half-open true runs."""
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return edges.reshape(-1, 2).tolist()


def glyphs(im):
    """Segment dark characters in one or two rows using ink projections."""
    rgb = np.asarray(im)
    gray = np.asarray(im.convert("L"))
    h, w = gray.shape
    if h < 8 or w < 15:
        return []
    ink = gray < (float(np.percentile(gray, 90)) * .65)
    if rgb.ndim==3:
        strip = rgb[:,:max(1,w//9),:].astype(np.int16)
        bands = spans(((strip[:,:,2]-strip[:,:,0])>65).mean(0)>.5)
        if bands and bands[0][0]<w*.025:
            ink[:,:bands[0][1]+1] = False
    ink[:, ink.mean(axis=0) > .92] = False
    ink[ink.mean(axis=1) > .75] = False
    result = []
    for y, end in spans(ink.sum(axis=1) > w*.035):
        if end-y < h*.22:
            continue
        row = ink[y:end]
        for left, right in spans(row.any(axis=0)):
            part = row[:, left:right]
            ys = np.flatnonzero(part.any(axis=1))
            if len(ys) < (end-y)*.52 or right-left > (end-y)*1.4:
                continue
            if left < .09*w and right <= .115*w and part.mean() > .76:
                continue
            tile = Image.fromarray(part[ys[0]:ys[-1]+1].astype("uint8")*255)
            result.append(np.asarray(tile.resize((14, 20)), np.float32).ravel()/255)
    return result


def plate_features(im):
    """Return spatial ink density and vertical edge features."""
    x = np.asarray(im.convert("L").resize((64, 12)), np.float32)/255
    return np.r_[x.mean(0), x.mean(1), np.abs(np.diff(x, axis=1)).mean(1)]


def red_plate(crop, share=.4):
    """True if most of the crop is saturated red, not yellow or orange: a transit plate background."""
    a = np.asarray(crop if crop.mode == "RGB" else crop.convert("RGB")).astype(np.int16)
    red, other = a[:, :, 0], np.maximum(a[:, :, 1], a[:, :, 2])
    green, blue = a[:, :, 1], a[:, :, 2]
    return bool(((red - other > 30) & (red - other > .25 * red) & (green - blue < .35 * (red - blue))).mean() >= share)
