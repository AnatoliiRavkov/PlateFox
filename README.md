# PlateFox 0.5.10

PlateVision is now PlateFox. Install it from PyPI in a fresh environment. The old Python imports and CLI still work. Avoid installing both distributions in one environment.

[English](README.md) · [Русский](README_RU.md) · [Українська](README_UK.md)

Experimental offline ANPR. The default synthetic profile is trained on rendered plates with a simple background. Road images and special plate classes are unverified. Do not use for unattended decisions.

## Local research weights
Local AUTO.RIA checkpoints, including the UA-1995 pilot and full models, are not distributed. Examples with local paths require separately trained weights. Reported results for those models do not describe the default bundled reader.

## Installation

Use a fresh 64-bit Python environment, preferably 3.12. To install from source, run `python -m pip install .` in the repository root. The second command adds video and OpenCV for USB cameras, CLAHE and perspective correction.

~~~text
python -m pip install platefox
python -m pip install "platefox[video,opencv]"
platefox doctor
platefox models verify
~~~

Required packages are NumPy, Pillow and ONNX Runtime. No GPU or training framework needed. Check binary availability and minimum OS versions in [docs/platforms.md](docs/platforms.md).

## Try it on generated inputs

~~~text
python -m training.generate local/demo --count 4 --plates 2
platefox recognize local/demo/20000.jpg --country UA --output local/results.json --annotate local/marked.jpg --crops local/crops
platefox recognize local/demo --output local/results.csv
platefox recognize local/demo --output local/results.jsonl
platefox benchmark --image local/demo/20000.jpg --device cpu
~~~

~~~python
from platefox import PlateRecognizer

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
platefox video trip.mp4 --model ua-balanced
platefox video trip.mp4 --model ua-balanced --output marked.mp4 --report plates.csv --crops crops
platefox video trip.mp4 --model ua-balanced --start 60 --end 120 --roi 0 0.3 1 1
~~~

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(model="ua-balanced", device="cpu", intra_op_num_threads=2) as r:
    for plate in r.read_video("trip.mp4", output="marked.mp4"):
        print(plate.text, plate.start, plate.end)

    for frame in r.iter_video("trip.mp4", fps=5):
        for plate in frame.plates:
            print(frame.time, plate.track_id, plate.text, plate.bbox)
~~~

read_video returns one result per passing plate, iter_video gives every frame for your own logic; both are experimental. A plate needs two equal readings to be listed (min_readings). Short clips with fast cars may need a higher fps. Install `platefox[video,opencv]` and run `platefox models download ua-balanced` first. Ready scripts for folders of videos, search, snapshots, hiding plates, a gate, SQLite, webhooks and a local HTTP service: [examples](examples/README.md).

Live camera:

~~~text
platefox stream 0 --fps 5
~~~

~~~python
import os
from platefox import PlateRecognizer

with PlateRecognizer(intra_op_num_threads=1) as r:
    for event in r.stream(os.environ["CAMERA_URL"], fps=5, timeout=5,
                          deduplicate=True, reconnect=True, min_confirmations=2,
                          max_track_age=10, voting_window=7):
        print(event.track_id, event.confidence)
~~~

Set CAMERA_URL to a private RTSP or HTTP address. Live input keeps only the newest frame. File output omits sound. USB drivers can block. Use one tracker per camera as in [examples/multi_camera.py](examples/multi_camera.py).

## Models and troubleshooting

The optional nano, balanced and accurate profiles check pinned SHA256 hashes. All three read three plates in two public photos on Windows. This small integration test cannot establish road accuracy. Check the weight licenses before use. For CPU video try preprocessing="opencv" and intra_op_num_threads=2. Pillow remains the default.

~~~text
python -m pip install "platefox[opencv]"
platefox models download balanced
platefox models verify balanced
platefox doctor --model balanced
platefox recognize car.jpg --model balanced --preprocessing opencv --threads 2
~~~

For missing files verify the cache and repeat the authorized download. For empty results inspect detect first. Test crops separately and check blur, skew and lighting. device accepts auto, cpu, cuda, directml, coreml and openvino. Unavailable providers warn and fall back to CPU. Install only one ORT distribution. [GPU / JSON](docs/models.md) · [Licenses](MODEL_SOURCES.md)

## Development, training and export

Run in a working copy. Training replaces packaged ONNX and JSON files. Use an independent test split. Quantization needs the training extra and a new hash.

~~~text
python -m pip install -e ".[dev]"
python -m pytest
python -m training.train
python -m training.train_corners
python -m training.quantize src/platefox/models/glyph.onnx local/optimized.onnx
python -m benchmarks.evaluate local/demo/labels.jsonl
python -m build
~~~

[Measurements](BENCHMARK.md) · [Limitations and plans](ROADMAP.md)


### Experimental compact two-row plates

With cached road models, use
`platefox recognize car.jpg --model balanced --model-dir local/road --ua-stacked`
or `PlateRecognizer(model="balanced", model_dir="local/road", offline=True, ua_stacked=True)`.
This opt-in retry targets four or five digits above a centered letter pair.
It tests an expanded crop where possible and joins row halves horizontally.
A candidate must retain the digit prefix and score at least 0.8 on average.
Conflicting readings remain alternatives. The returned box can extend downward
with the selected crop. Extra context can include unrelated text.
The global OCR cannot emit all Cyrillic letters. See BENCHMARK.md for limitations.


### Ukrainian Cyrillic experiment

Install the OpenCV extra and use cached road models.

~~~python
from platefox import PlateRecognizer
with PlateRecognizer(model="balanced", model_dir="local/road", offline=True,
                     preprocessing="opencv", ua_stacked=True, ua_cyrillic=True) as reader:
    plates = reader.recognize("car.jpg")
~~~

CLI flags are --ua-stacked --ua-cyrillic. Both are off by default.
The optional third network reads two dark connected glyphs below four or
five digits when the original OCR has at least two suffix characters.
It runs before row joining. Complete Latin pairs take precedence and
uncertain readings go to alternatives. Disconnected accents, touching
letters and missing digits can prevent recovery. This does not provide
general Cyrillic OCR. The bundled weights add 643,476 bytes.


### Single-line Ukrainian words

For a cropped, upright plate known to contain only Ukrainian uppercase letters,
install the OpenCV extra and run `platefox recognize crop.png --ua-word`.

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(offline=True) as reader:
    result = reader.recognize_ua_word("crop.png")
    if result:
        print(result.text)
~~~

This bypasses detection and uses the bundled 33-letter model. It expects
2?8 separate dark glyphs on a light background. A rejected crop returns None.
Digits and mixed scripts can be misread as letters. Country remains unknown.
Use recognize() for full vehicle photos.


### Mixed Ukrainian text and digits (experimental)

For a cropped single row with 2?8 separated dark glyphs on a light plate,
run `platefox recognize crop.png --ua-mixed` with the OpenCV extra.

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(offline=True) as reader:
    result = reader.recognize_ua_word("crop.png", digits=True)
    if result:
        print(result.text, result.alternatives)
~~~

This selects a separate bundled 43-class network. Alternatives include
single substitutions for visual lookalikes and second choices with
score at least 0.1. These are suggestions, not validated corrections.
Use the letters-only default when digits are excluded. No mixed road
photo accuracy has been established.


### Optional recovery after an empty frame

Use `PlateRecognizer(model="balanced", model_dir="local/road", offline=True, preprocessing="opencv", recover=True)`
or `platefox recognize car.jpg --model balanced --model-dir local/road --recover`.
Requires OpenCV. Applies to full-frame recognition, including batches and streams.
If any read passed on a frame, keep the frame results unchanged. Otherwise try
exposure lift for dark images, bounded inverse blur on crops up to 512 px
and an overlapping tile pass for large frames without explicit tiling.
Retries require at least 0.90 mean OCR confidence. Confidence is uncalibrated.
Expect extra CPU work on empty scenes and possible extra errors. Leave off
for latency-sensitive streams. This mode does not recover missing vehicles
in partially recognized scenes.

For network inputs, PyAV frames are now converted to BGR only after
queue selection and live FPS limiting. Decoding still occurs for skipped
frames. File and USB camera input behavior is unchanged.


### Experimental single-line standard UA OCR

For a known light plate crop with two letters, four digits and two letters,
install the OpenCV extra and run
`platefox recognize crop.png --cropped --ua-standard`.

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(ua_standard=True, offline=True) as reader:
    plate = reader.recognize_plate("crop.png")
    if plate:
        print(plate.text, plate.char_confidences)
~~~

No external model download is needed for this crop example. For full photos
use model="balanced" with a cached detector and model_dir="local/road".
The switch replaces the profile OCR. Leave it off for general road use.
The experimental decoder estimates the bright plate outline, looks for
eight dark connected components and batches their glyphs. It may abstain
or misread touching, clipped and slanted characters. Its format constraint
is explicit and applies even with validation disabled. Scores are conditional
on the allowed letters or digits and are not calibrated probabilities.
It is unsuitable for personalized or multiline plates.


### Experimental whole-row Ukrainian reader

For known standard Ukrainian single-line crops, install the OpenCV extra and run
`platefox recognize plate.png --cropped --ua-sequence`. No external download
is required for that command.

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(ua_sequence=True, offline=True) as reader:
    plate = reader.recognize_plate("plate.png")
    if plate:
        print(plate.text, plate.char_confidences)
~~~

The network accepts a whole normalized row, without connected component
segmentation. It predicts eight fixed positions for two letters, four digits
and two letters. The reader pools 28 whole-row alignments per crop. Slot
constraints remain active even with validation disabled. Do not combine
with ua_standard. Avoid other layouts, blank scenes and personalized plates.
The model can return a plausible but wrong number. The global Balanced OCR
remains more accurate on the road examples. See BENCHMARK.md for results.

## Local AUTO.RIA CNN training

On Windows with the existing .venv training environment and the completed
train_ua.cmd cache, run train_cnn.cmd. The script uses local/cnn-deps for
training-only PyTorch. No new dataset download. Run train_cnn.cmd --pilot
for a separate small smoke test. The full run starts from scratch with
20 epochs, two CPU threads and a checkpoint after each epoch. Relaunch
to resume. Selection uses exact validation matches. Test scores in
local/cnn/result.json use the exported model with one normalized alignment
and no confidence rejection. Only use checkpoints you generated yourself.

Use the full-run candidate locally with the cached Balanced detector.

~~~python
from platefox import PlateRecognizer
with PlateRecognizer(model=("local/road/balanced/detector.json", "local/cnn/ocr.json"),
                     model_dir="local/road", offline=True, preprocessing="opencv") as reader:
    results = reader.recognize("car.jpg")
~~~

The model is constrained to standard UA LLDDDDLL. User-facing recognition
can reject low-confidence predictions. No bundled weights are replaced.


Run improve_cnn.cmd after train_cnn.cmd to fine-tune the original best checkpoint for ten epochs. Outputs go to local/cnn-v2. If no validation gain, epoch 0 wins. Run python -m benchmarks.cnn_views --folder local/cnn-v2 to produce ocr-five.json. Select a local manifest via ocr_manifest or --ocr-manifest. Example for the first CNN: platefox recognize crop.png --cropped --ocr-manifest local/cnn/ocr-five.json.


Run train_cnn_v3.cmd after improve_cnn.cmd. It initializes a horizontal residual branch at zero on the best v2 weights. Ten epochs use the same cached crops. Resume with the same command. Model selection uses five-view validation exact matches, retaining epoch zero on ties. See local/cnn-v3/result.json and compare test_five against v2. The test set has been used before. For a smoke run use --pilot.


Run train_cnn_v4.cmd after v3 to fine-tune for ten epochs using random projective transforms and downsampling. Selection compares five-view validation accuracy against the starting v3 weights. See local/cnn-v4/views.json for all modes. For a completed model, python -m benchmarks.cnn_views --folder local/cnn-v3 creates the optional manifest used by platefox recognize crop.png --cropped --ocr-manifest local/cnn-v3/ocr-perspective.json. Uncertain rows get six additional warp candidates. This can increase latency and confidence on incorrect predictions.


Optional whole-row voting for local CNNs: platefox recognize crop.png --cropped --ocr-manifest local/cnn-v4/ocr.json --secondary-ocr local/cnn-v3/ocr.json. Python equivalents are ocr_manifest and secondary_ocr. Both use perspective retry. When any primary character scores below 0.70, select the complete read with higher mean confidence, keeping the primary on ties. A different competing string remains in alternatives.


Optional OpenCV corner estimation and multiscale detection

Use PlateRecognizer(model="balanced", model_dir="local/road", offline=True, preprocessing="opencv", refine_corners=True, multiscale=True) or CLI flags --refine-corners --multiscale. For large frames, multiscale merges full-frame and overlapping tile detections by NMS and can substantially increase CPU time. Contours estimate missing corners for elongated light plates. Existing keypoints are preserved. With contour estimates OCR compares warped and original crops and keeps the higher mean confidence. Returned corners describe the detected outline even when the original crop wins. Both modes are off by default.


## Learned corners

On Windows with the existing training environment and local/cnn-deps, train_corners.cmd --pilot samples 16 ZIP ranges. train_corners.cmd selects the complete splits, transferring about 10.6 GB before cache reuse. It retains only crop blocks and metadata and resumes at block and epoch boundaries. Full and pilot outputs are separate. Example using local models

~~~sh
platefox recognize car.jpg --model balanced --model-dir local/road --preprocessing opencv --corner-model local/corners/pilot/corners.json --ocr-manifest local/cnn-v4/ocr-perspective.json
~~~

Use corner_model in Python. A valid predicted quadrilateral competes with the original box using OCR confidence. Bad predictions can still harm reading. The optional model is not distributed.


## Experimental joint detector

Run train_detector.cmd --pilot for a smoke run or train_detector.cmd for 30 epochs with local training dependencies. The full run streams roughly 10.6 GB from the pinned detector archive and retains about 1.9 GB of grayscale frames. Existing corner-only crops cannot reconstruct scenes. Restart to resume at completed blocks and epochs. Outputs under local/detection/full include detector.json, detector.onnx, result.json. Use detector_manifest and ocr_manifest in Python or --detector-manifest and --ocr-manifest in the CLI. The 320-square joint network returns boxes, scores and corners. Use the Balanced detector for normal applications until quality is established.


Detector v2: run train_detector_v2.cmd after training v1. It reads local/detection/full/state.pt, downloads source ranges again for a separate 512-square cache and fine-tunes for 12 epochs. Budget approximately 10.6 GB of traffic and 5 GB of storage, plus free space for normal system operation. Restart to resume. The --pilot option is separate. Full output is local/detection-v2/full/detector.json for --detector-manifest. Use with --ocr-manifest local/cnn-v4/ocr-perspective.json.
PlateRecognizer(adaptive_zoom=True) retries one weak narrow detection per frame at double scale. Requires a detector exposing low scores. Skipped with explicit tiles, region decoder or detection_threshold <= 0.1. Disabled by default due to extra latency and false positives. See BENCHMARK.md.
PlateRecognizer(low_light_retry=True) requires OpenCV. Frames with mean luminance below 100 are re-detected on a CLAHE copy; a new box is kept only when the original frame already had a weak proposal at the same place. Works with Hub profiles. Disabled by default: on the previously used WOG night frames recall rose from 101 to 108 of 157 (ua-balanced with its earlier, smaller detector) and 106 to 113 (ua-accurate), but dim frames take about twice as long and the night false-positive rate is unmeasured. See BENCHMARK.md.
With ua-auto or ua_1995_manifest, PlateRecognizer(ua_format_route=(-3, 2)) picks the plate generation from one cheap view per OCR and runs both readers only for unclear crops (5.7% of the test crops). On 4144 reused AUTO.RIA crops mean OCR time fell from 24.0 to 13.1 ms with one fewer exact reading (3966 vs 3967). Disabled by default.
See [Model Hub](docs/model-hub.md) for Ukrainian profile installation, verification and usage. The ua-* weights are CC BY 4.0 (code stays MIT), trained on the AUTO.RIA Numberplate datasets of ARS Online OU (CC BY 4.0); keep NOTICE.txt from the ua-models-v1 release when you redistribute them.

API stability and 1.0 limitations: [docs/api-stability.md](docs/api-stability.md).
ua-accurate now caps extra compact-plate retries at 600 network views per frame (retry_views='auto'). On reused development frames this cut P95 latency from 724 to 387 ms and cost 3 of 214 exact compact readings; pass retry_views=None for the previous unbounded behaviour.
ua-auto chooses between modern and UA-1995 readings with a small bundled selector that also weighs how common each region code is (ua_format_prior=True). On reused AUTO.RIA test crops full-text accuracy rose from 95.73% to 96.40%; pass ua_format_prior=False for the previous rule.
Close-up photos where the plate fills the whole image are now read: if nothing is detected and the image has plate proportions (width 2.5 to 7 times height), it is read as one plate crop and accepted at recognition confidence 0.9 or higher (closeup_ocr=True; pass False to disable).

Experimental, off by default: weak_box_ocr=0.95 also keeps a box the detector scored just below its threshold (0.3 to 0.4) when OCR reads it with at least that confidence and it does not overlap another box. It finds slightly more plates, but on a small set of road frames most of the added texts were wrong.

Small plates in wide frames (dashcams, road cameras): tile_size=720 with tile_roi=(0, 0.28, 1, 0.94) searches the whole frame once and adds overlapping tiles only inside that area, given as left, top, right, bottom fractions of the frame. Set the area for your own camera. It is slower than a single pass and finds more plates, but small plates are also misread more often.

Profiles ua-balanced and ua-auto use a larger plate detector (ua-models-v6, CC BY 4.0). In ua-balanced it raised boxes found on previously used night frames from 101 to 124 of 157, and exact readings on two dashcam sets from 50 to 56 of 132 (wrong ones from 6 to 8). One frame takes about twice as long; ua-nano keeps the small, fast detector. After upgrading run `platefox models download` for your profile again (about 4.5 MB more).

Profile ua-dashcam bundles this for dashcams: a larger OCR (ua-models-v2, CC BY 4.0), tile_size=720, tile_roi=(0, 0.28, 1, 0.94) and recognition_threshold=0.98; explicit arguments override the presets. On 69 plates from later trips of the camera it was tuned on: 48 exact, 3 wrong, about 61 ms per 1080p frame on two CPU threads. One camera only. `platefox models download ua-dashcam`, then `PlateRecognizer(model="ua-dashcam")`.

Red Ukrainian transit plates (experimental): `platefox models download ua-transit`, then `PlateRecognizer(model="ua-auto", transit_plates=True)`. Trained on real and synthetic plates. On 2074 real crops not used for training it read 1956 exactly with 13 wrong.

Faster networks for ua-balanced, ua-auto, ua-dashcam and ua-nano on a CPU (experimental): `platefox models download ua-int8`, then `PlateRecognizer(model="ua-auto", int8=True)` or `--int8`. On a laptop with AVX2 dashcam photos took about 22% less time with ua-balanced and ua-auto, 12-13% less with ua-dashcam and ua-nano. With ua-balanced and ua-auto, of 132 plates from one camera 67 were read exactly before and after, with 2 more wrong answers.

Polish plates, one row (experimental): `PlateRecognizer(model="pl")`. On 102 test crops 90 correct, 2 wrong, 10 without an answer. Similar plates of other countries can be called Polish. See docs/model-hub.md.
