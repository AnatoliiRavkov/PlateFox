"""Single labeled example and separate artificial multi-scale detection stress."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from benchmarks.road_cpu import REV
from platevision import PlateRecognizer
from platevision.detector import iou
from platevision.geometry import order
from platevision.model_manager import ModelManager, digest


def fixture(download):
    """Retrieve only two public test assets with pinned hashes."""
    folder = Path("local")
    manager = ModelManager(folder / "geometry", auto_download=download)
    base = f"https://raw.githubusercontent.com/ria-com/nomeroff-net/{REV}/data/dataset/Detector/autoria_numberplate_dataset_example/test/"

    def get(name, sha):
        path = folder / name
        if path.is_file() and digest(path) == sha:
            return path
        return manager.fetch(base + name, name, sha)

    ann = get(
        "via_region_data.json",
        "cd7f944dac7711d0bb0eff0328c8163c615d386664b04b35d675d2eb442492df",
    )
    img = get(
        "250031471orig.jpeg",
        "5ffe14749d034f7e5f5630a4c6f590fa14a5143b4ace0a4ba4047aeadb6465bf",
    )
    data = json.loads(ann.read_bytes())["_via_img_metadata"]
    pts = next(iter(data.values()))["regions"][0]["shape_attributes"]
    return cv2.imdecode(np.frombuffer(img.read_bytes(), np.uint8), 1), order(
        np.column_stack([pts["all_points_x"], pts["all_points_y"]])
    )


def main():
    """Match each box at most once using IoU at least 0.5."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    image, points = fixture(parser.parse_args().download)
    truth = np.r_[points.min(0), points.max(0)]
    with PlateRecognizer(
        model="balanced",
        model_dir="local/road",
        offline=True,
        device="cpu",
        preprocessing="opencv",
        intra_op_num_threads=2,
        refine_corners=True,
    ) as reader:
        (det,) = reader.detect(image)
        print(
            "real bbox IoU",
            iou(det.bbox, truth),
            "mean corner error px",
            np.linalg.norm(points - det.corners, axis=1).mean(),
        )
        reader.refine_corners = False
        for w in [240, 360, 480, 600]:
            canvas = np.full((1080, 1920, 3), 90, np.uint8)
            h = w * 3 // 4
            boxes = []
            for x, y in [(0, 0), (1920 - w, 0), (0, 1080 - h), (1920 - w, 1080 - h)]:
                canvas[y : y + h, x : x + w] = cv2.resize(
                    image, (w, h), interpolation=cv2.INTER_AREA
                )
                boxes.append(truth * w / 1440 + [x, y, x, y])
            for enabled in [False, True]:
                reader.multiscale = enabled
                available = list(boxes)
                preds = reader.detect(canvas)
                for detection in preds:
                    overlaps = [iou(detection.bbox, b) for b in available]
                    if overlaps and max(overlaps) >= 0.5:
                        available.pop(int(np.argmax(overlaps)))
                print(
                    "composite",
                    w,
                    enabled,
                    "matches",
                    4 - len(available),
                    "predictions",
                    len(preds),
                )


if __name__ == "__main__":
    main()
