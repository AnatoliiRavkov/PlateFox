from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

Source = str | Path | bytes | np.ndarray


def read(source: Source) -> Image.Image:
    """Decode an encoded image or uint8 OpenCV BGR array to RGB."""
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or not source.size:
            raise ValueError("Expected nonempty uint8 image")
        if source.ndim == 2:
            return Image.fromarray(source).convert("RGB")
        if source.ndim != 3 or source.shape[2] not in (3, 4):
            raise ValueError("Expected BGR or BGRA")
        return Image.fromarray(source[:, :, 2::-1])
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
