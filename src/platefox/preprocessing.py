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


def wide_size(w: int, h: int, side: int, limit: int) -> tuple[int, int, int, int] | None:
    """Input width and height and the frame offset, or None unless it saves a fifth of a square input.

    The short side gets 16 pixels of margin and is a multiple of 32, as the detector needs.
    """
    short = -(-(max(1, round(min(w, h) * side / max(w, h))) + 16) // 32) * 32
    if side * short > .8 * limit:
        return None
    return (side, short, 0, 16) if w >= h else (short, side, 16, 0)


def wide_tensor(frame: np.ndarray, cfg: dict, side: int):
    """Like bgr_tensor, but a wide frame gets a larger picture instead of empty bars."""
    h, w = frame.shape[:2]
    size = wide_size(w, h, side, cfg["size"][0] * cfg["size"][1])
    return bgr_tensor(frame, cfg) if size is None else bgr_tensor(frame, {**cfg, "size": size[:2]}, size[2:])


def bgr_tensor(frame: np.ndarray, cfg: dict, offset: tuple[int, int] | None=None):
    """Resize BGR first, then pack directly into a contiguous CHW tensor."""
    import cv2
    h, w = frame.shape[:2]
    tw, th = cfg["size"]
    ratio = min(tw / w, th / h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = offset or ((tw - rw) // 2, (th - rh) // 2)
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


def red_plate(crop, share=.4, gap=30, part=.25):
    """True if enough of the crop is red, not yellow or orange: a transit plate background.

    The defaults want saturated red. Lower gap and part also accept dark and pale photos.
    """
    a = np.asarray(crop if crop.mode == "RGB" else crop.convert("RGB")).astype(np.int16)
    red, other = a[:, :, 0], np.maximum(a[:, :, 1], a[:, :, 2])
    green, blue = a[:, :, 1], a[:, :, 2]
    return bool(((red - other > gap) & (red - other > part * red) & (green - blue < .35 * (red - blue))).mean() >= share)


def red_corners(frame, box):
    """Corners (TL TR BR BL) of the red plate area around a detector box, or None. Needs OpenCV."""
    import cv2

    left, top, right, bottom = box
    w, h = right - left, bottom - top
    height, width = frame.shape[:2] if isinstance(frame, np.ndarray) else frame.size[::-1]
    x0, y0 = max(0, int(left - .25 * w)), max(0, int(top - .4 * h))
    x1, y1 = min(width, int(right + .25 * w)), min(height, int(bottom + .4 * h))
    if min(x1 - x0, y1 - y0) < 8:
        return None
    part = read(frame[y0:y1, x0:x1]) if isinstance(frame, np.ndarray) else frame.crop((x0, y0, x1, y1))
    scale = 400 / (x1 - x0)
    small = cv2.resize(np.asarray(part.convert("RGB")), None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR).astype(np.int16)
    red, green, blue = small[..., 0], small[..., 1], small[..., 2]
    gap = red - np.maximum(green, blue)
    mask = ((gap > 25) & (gap > .2 * red) & (green - blue < .35 * (red - blue))).astype(np.uint8)
    size = max(3, round(h * scale * .06)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, 4]))
    outlines = cv2.findContours((labels == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    hull = cv2.convexHull(max(outlines, key=cv2.contourArea))
    area = cv2.contourArea(hull)
    if area < .2 * w * h * scale ** 2:
        return None
    quad = None
    for step in np.linspace(.01, .12, 23):
        shape = cv2.approxPolyDP(hull, step * cv2.arcLength(hull, True), True)
        if len(shape) <= 4:
            quad = shape[:, 0].astype(np.float32) if len(shape) == 4 else None
            break
    if quad is None or cv2.contourArea(quad) < .85 * area:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    if stats[best, 4] < .55 * cv2.contourArea(quad):
        return None
    by_x = quad[np.argsort(quad[:, 0])]
    a, d = by_x[:2][np.argsort(by_x[:2, 1])]
    b, c = by_x[2:][np.argsort(by_x[2:, 1])]
    wide = np.linalg.norm(b - a) + np.linalg.norm(c - d)
    tall = np.linalg.norm(d - a) + np.linalg.norm(c - b)
    if not .8 < wide / max(1, tall) < 7:
        return None
    return np.array([a, b, c, d], np.float32) / scale + np.array([x0, y0], np.float32)


def flatten_plate(frame, corners, margin):
    """Warp plate corners to an upright 4.6:1 view with a margin on every side. Needs OpenCV."""
    import cv2

    a, b, c, d = corners
    h = int(np.clip(round((np.linalg.norm(d - a) + np.linalg.norm(c - b)) / 2), 24, 96))
    w = round(4.6 * h)
    inner = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32) * (1 - 2 * margin) + (margin * w, margin * h)
    matrix = cv2.getPerspectiveTransform(corners, inner.astype(np.float32))
    image = frame if isinstance(frame, np.ndarray) else np.asarray(frame.convert("RGB"))
    view = cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return read(view) if isinstance(frame, np.ndarray) else Image.fromarray(view)


BYTES = np.arange(256, dtype=np.float32)


def byte_levels(gray, low, high):
    """np.percentile(gray, [low, high]) of an 8-bit image from its histogram: the same numbers, faster."""
    import cv2

    cdf = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().cumsum(dtype=np.float64)
    out = []
    for q in (low, high):
        rank = (gray.size - 1) * (q / 100)
        k = int(rank)
        a, b = np.searchsorted(cdf, (k, k + 1), side="right")
        b, t = min(b, 255), rank - k
        # Both forms as in NumPy, so that rounding is equal as well.
        out.append(np.float64(a + (b - a) * t if t < .5 else b - (b - a) * (1 - t)))
    return out


def ink_map(gray, high, span):
    """clip((high - gray) / span, 0, 1) of an 8-bit image by a table of its 256 possible values."""
    import cv2

    return cv2.LUT(gray, np.clip((high - BYTES) / span, 0, 1))
