"""Optional contour-based corner estimation on detector regions."""

import numpy as np
from PIL import Image

from .geometry import order
from .types import Box


def estimate(
    frame: Image.Image | np.ndarray, box: Box
) -> list[tuple[float, float]] | None:
    """Return an observed elongated quadrilateral or decline ambiguous regions."""
    import cv2

    x, y, r, b = box
    w, h = r - x, b - y
    if min(w, h) < 16:
        return None
    pad = round(max(w, h) * 0.12)
    left, top = max(0, x - pad), max(0, y - pad)
    if isinstance(frame, np.ndarray):
        rgb = frame[top : b + pad, left : r + pad]
    else:
        rgb = np.asarray(
            frame.crop(
                (left, top, min(frame.width, r + pad), min(frame.height, b + pad))
            )
        )
    height, width = rgb.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Value channel preserves colored strips regardless of RGB/BGR order.
    gray = cv2.GaussianBlur(rgb.max(2), (3, 3), 0)
    if int(gray.max()) - int(gray.min()) < 45:
        return None
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = None
    quality = 0.0
    for mask in [binary, cv2.Canny(gray, 45, 140)]:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 0.12 * w * h * scale**2:
                continue
            hull = cv2.convexHull(c)
            perimeter = cv2.arcLength(hull, True)
            for eps in (0.012, 0.023, 0.035):
                poly = cv2.approxPolyDP(hull, eps * perimeter, True)
                if len(poly) != 4:
                    continue
                try:
                    pts = order(poly)
                except ValueError:
                    continue
                sizes = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
                a, d, e, f = sizes
                if (
                    min(sizes) < 7
                    or not 1.8 < (a + e) / (d + f) < 7
                    or max(d, f) > 2 * min(d, f)
                ):
                    continue
                if cv2.contourArea(pts) < 0.86 * cv2.contourArea(hull):
                    continue
                pts = pts / scale + [left, top]
                err = np.abs(np.r_[pts.min(0), pts.max(0)] - box) / [w, h, w, h]
                if err.max() > 0.19:
                    continue
                score = 1 - float(err.mean())
                if score > quality:
                    quality = score
                    best = [(float(px), float(py)) for px, py in pts]
                break
    return best
