"""Run in isolated third-party environments. Models are installed separately."""
import argparse
import json
from pathlib import Path
from time import perf_counter


def adapter(engine):
    """Translate upstream detections to the evaluator schema."""
    if engine=="nomeroff":
        from nomeroff_net import pipeline
        from nomeroff_net.tools import unzip
        model = pipeline("number_plate_detection_and_reading",image_loader="opencv")

        def predict(path):
            result = unzip(model([str(path)]))
            boxes,texts = result[1][0],result[-1][0]
            return [dict(bbox=list(map(float,box[:4])),text=str(text),
                         detection_confidence=float(box[4]) if len(box)>4 else 1.)
                    for box,text in zip(boxes,texts,strict=True)]
    else:
        from fast_alpr import ALPR
        model = ALPR()

        def predict(path):
            output = []
            for item in model.predict(str(path)):
                box = item.detection.bounding_box
                output.append(dict(bbox=list(map(int,[box.x1,box.y1,box.x2,box.y2])),
                                   text=item.ocr.text if item.ocr else "",
                                   detection_confidence=float(item.detection.confidence)))
            return output
    return predict


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine",choices=["nomeroff","fast-alpr","fast-plate-ocr"])
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    labels = [json.loads(line) for line in args.manifest.read_text(encoding="utf8").splitlines()]
    if args.engine=="fast-plate-ocr":
        import numpy as np
        from PIL import Image
        from fast_plate_ocr import LicensePlateRecognizer
        ocr = LicensePlateRecognizer("cct-xs-v1-global-model")
        count = correct = 0
        for item in labels:
            with Image.open(args.manifest.parent/item["image"]) as im:
                for plate in item["plates"]:
                    gray = np.asarray(im.crop(plate["bbox"]).convert("L"))
                    text = ocr.run_one(gray).text
                    count += 1
                    correct += text==plate["text"]
        results = dict(ground_truth_crops=count,exact=correct)
    else:
        predict = adapter(args.engine)
        results = {}
        times = []
        for item in labels:
            start = perf_counter()
            results[item["image"]] = predict(args.manifest.parent/item["image"])
            times.append(1000*(perf_counter()-start))
        print("Milliseconds",times)
    args.output.write_text(json.dumps(results),encoding="utf8")
