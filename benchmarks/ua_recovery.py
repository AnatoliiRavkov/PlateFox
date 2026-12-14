"""Development-only paired comparison. Never print plate strings."""
from pathlib import Path

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer


def main():
    rows = [(label, data) for _, group, label, data in dataset(Path("local/ua"), False)
            if group == "one_line"]
    if not rows:
        raise ValueError("No UA one_line development photos")
    with PlateRecognizer(detector_manifest="local/detection-v2/full/detector.json",
                         ocr_manifest="local/cnn-v4/ocr-perspective.json",
                         adaptive_zoom=True, offline=True, preprocessing="opencv",
                         intra_op_num_threads=2) as reader:
        for recover in (False, True):
            reader.recover = recover
            exact = present = outputs = 0
            for label, data in rows:
                texts = [p.text for p in reader.recognize(data)]
                exact += texts == [label]
                present += label in texts
                outputs += len(texts)
            print(dict(recover=recover, photos=len(rows), exact=exact,
                       present=present, outputs=outputs))


if __name__ == "__main__":
    main()
