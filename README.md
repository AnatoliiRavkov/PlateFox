# PlateVision 0.1.0a1

[English](README.md) · [Русский](README_RU.md) · [Українська](README_UK.md)

Experimental offline ANPR. The default synthetic profile is trained on rendered plates with a simple background. Road images and special plate classes are unverified. Do not use for unattended decisions.

## Installation

Use a fresh 64-bit Python environment, preferably 3.12. Install from the repository root. The second command adds video and OpenCV for USB cameras, CLAHE and perspective correction.

~~~text
python -m pip install .
python -m pip install ".[video,opencv]"
platevision doctor
platevision models verify
~~~

Required packages are NumPy, Pillow and ONNX Runtime. No GPU or training framework needed. Check binary availability and minimum OS versions in [docs/platforms.md](docs/platforms.md).

## Try it on generated inputs

~~~text
python -m training.generate local/demo --count 4 --plates 2
platevision recognize local/demo/20000.jpg --country UA --output local/results.json --annotate local/marked.jpg --crops local/crops
platevision recognize local/demo --output local/results.csv
platevision recognize local/demo --output local/results.jsonl
platevision benchmark --image local/demo/20000.jpg --device cpu
~~~

~~~python
from platevision import PlateRecognizer

with PlateRecognizer(device="cpu", country="auto", offline=True,
                     detection_threshold=0.4, recognition_threshold=0.7,
                     return_crop=True) as r:
    path = "local/demo/20000.jpg"
    results = r.recognize(path)
    boxes = r.detect(path)
    batch = r.recognize_batch([path, "local/demo/20001.jpg"])
    marked_bgr = r.annotate(path, results)
    for p in results:
        print(p.to_json())
        crop_result = r.recognize_plate(p.crop)
~~~

Accepts paths, encoded bytes and uint8 BGR arrays. Boxes are half-open xyxy. Confidence is the product of the region score and mean character score, uncalibrated. raw_text preserves OCR output. Unknown fields are None. JSON excludes pixels. The only shipped syntax rules are partial UA templates. Disable with validate=False. Add a country by copying the UA JSON into a custom countries_dir and editing regions and formats.

## Video and live cameras

~~~text
platevision video input.mp4 --output result.mp4
platevision stream 0 --fps 5
~~~

~~~python
import os
from platevision import PlateRecognizer

with PlateRecognizer(intra_op_num_threads=1) as r:
    for event in r.stream(os.environ["CAMERA_URL"], fps=5, timeout=5,
                          deduplicate=True, reconnect=True, min_confirmations=2,
                          max_track_age=10, voting_window=7):
        print(event.track_id, event.confidence)
~~~

Set CAMERA_URL to a private RTSP or HTTP address. Live input keeps only the newest frame. File output omits sound. USB drivers can block. Use one tracker per camera as in [examples/multi_camera.py](examples/multi_camera.py).

## Models and troubleshooting

Bundled models need no network. The optional nano, balanced and accurate profiles are untested external weights. Review licenses before downloading. Use the trust flag only after independently reviewing the detector source. For custom models pass model=(detector_json, ocr_json).

~~~text
python -m pip install ".[hub]"
platevision models download balanced --trust-first-download
platevision models verify balanced
platevision doctor --model balanced
~~~

For missing files verify the cache and repeat the authorized download. For empty results inspect detect first. Test crops separately and check blur, skew and lighting. device accepts auto, cpu, cuda, directml, coreml and openvino. Unavailable providers warn and fall back to CPU. Install only one ORT distribution. [GPU / JSON](docs/models.md) · [Licenses](MODEL_SOURCES.md)

## Development, training and export

Run in a working copy. Training replaces packaged ONNX and JSON files. Use an independent test split. Quantization needs the training extra and a new hash.

~~~text
python -m pip install -e ".[dev]"
python -m pytest
python -m training.train
python -m training.train_corners
python -m training.quantize src/platevision/models/glyph.onnx local/optimized.onnx
python -m benchmarks.evaluate local/demo/labels.jsonl
python -m build
~~~

[Measurements](BENCHMARK.md) · [Limitations and plans](ROADMAP.md)
