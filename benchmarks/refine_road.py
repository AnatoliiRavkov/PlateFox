"""Compare original and contour-assisted OCR with identical detector boxes."""

from pathlib import Path

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.preprocessing import read_bgr


def main():
    """Report strict exact matches on single-row road development examples."""
    common = {
        "model": "balanced",
        "offline": True,
        "model_dir": "local/road",
        "device": "cpu",
        "preprocessing": "opencv",
        "intra_op_num_threads": 2,
    }
    rows = [
        (text, data)
        for _, group, text, data in dataset(Path("local/ua"), False)
        if group == "one_line"
    ]
    for model in (None, "local/cnn-v4/ocr-perspective.json"):
        with PlateRecognizer(**common, ocr_manifest=model) as reader:
            for refine in [False, True]:
                reader.refine_corners = refine
                exact = seen = 0
                for text, data in rows:
                    results = reader.recognize(read_bgr(data))
                    exact += [r.text for r in results] == [text]
                    seen += sum(r.corners is not None for r in results)
                print(model, refine, exact, len(rows), "with corners", seen, flush=True)


if __name__ == "__main__":
    main()
