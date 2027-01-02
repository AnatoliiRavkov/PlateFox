# Windows CPU measurements

## 0.1.0a2 external models on real photos

Windows 10 x64, i3-8145U, Python 3.12.10, ORT CPU 1.32.0, Pillow 13.0.0,
NumPy 2.5.5, OpenCV headless 5.1.0.95. Two [public Nomeroff Net examples](https://github.com/ria-com/nomeroff-net/tree/0a9626d60d1c8c284a004d81a94a1855266e1f01/data/examples/oneline_images)
(example1.jpeg, example2.jpeg), 1227×920 and 1340×530. All three profiles
returned the three manually checked strings with default thresholds, individually
and in batches. Only one plate is Ukrainian. Training overlap is unknown.
Repeated frames measure latency only. These results cannot estimate general accuracy.

Median total latency in milliseconds, 20 alternating JPEG inputs per row and backend,
one inference thread. [Full measurements](benchmarks/road_jpeg.jsonl).

|Profile|Pillow|OpenCV|
|---|---:|---:|
|Nano|70.52|58.66|
|Balanced|98.21|89.48|
|Accurate|258.16|221.94|

Balanced on predecoded BGR arrays centered at original size on a 1920×1080 gray
canvas. This isolates frame processing, excluding camera, codec, tracking and drawing.
50 alternating inputs per configuration. [Full measurements](benchmarks/road_bgr.jsonl).

|Backend|ORT threads|Median ms|P95 ms|Mean outside ORT ms|
|---|---:|---:|---:|---:|
|Pillow|1|105.57|113.86|31.72|
|OpenCV|1|76.83|80.56|2.48|
|Pillow|2|101.97|198.18|45.50|
|OpenCV|2|65.71|70.27|3.07|

Warm after session initialization and one batch. Wall time outside ORT includes
all work except InferenceSession.run calls. The two-thread Pillow run had a long
tail. Rerun on target hardware before selecting a thread count. The OpenCV option
uses bilinear resize without Pillow's shrinking filter and can change predictions.
It keeps native BGR arrays until the detector needs resized RGB. Only selected
crops convert to PIL. Custom corner networks and the synthetic profile use Pillow.

After reviewing MODEL_SOURCES.md, run from an editable checkout with OpenCV
installed. Only the first command requires network access.

~~~text
python -m benchmarks.road_cpu --download --threads 1 --runs 10
python -m benchmarks.road_cpu --bgr1080 --models balanced --runs 25
~~~

Set PLATEVISION_ROAD_CACHE to local/road when running pytest to include offline
integration tests.

## 0.1.0a1 synthetic measurements

Intel Core i3-8145U @ 2.10 GHz, Windows 10 build 19044 x64, Python 3.12.10, ORT CPU 1.32.0, NumPy 2.5.5, Pillow 13.0.0, one intra/inter-op thread. Synthetic profile only, 684,838 bytes active weights. Frame-by-frame JPEG decode, proposals, both classifiers and validation. No annotation or optional corners. First call includes session creation but excludes imports, constructor and manifest verification. RSS is process memory at the end, not peak.

|Set|Cold ms|Mean ms|Median|P95|P99|FPS|RSS MB|
|---|---:|---:|---:|---:|---:|---:|---:|
|[100 frames, 2 plates each](benchmarks/synthetic.json)|81.21|34.07|33.23|43.41|45.68|29.35|67.49|
|[170 stress frames](benchmarks/stress.json)|34.78|27.12|26.93|32.19|35.31|36.87|66.74|

Both use 1920×1080 uniform backgrounds and the training renderer. Independent seeds, same script and font. A separate development series (41000–41099) exposed a mismatch around the blue band. Both variants were then included in training. Final series use fresh seeds.

|Metric|Basic|Stress|
|---|---:|---:|
|Exact end-to-end|200/200|97/170|
|Precision / recall at 0.50 IoU|1 / 1|1 / 0.788|
|Exact among matched|1|0.724|
|Character error rate / 1−CER|0 / 1|0.106 / 0.894|
|AP50 / mean AP50–95|1 / 0.993|0.782 / 0.688|

One class, greedy score matching, 101 recall points, computed on **returned results** including confidence filtering. No negative frames or foreign countries. FPR and multicountry accuracy cannot be inferred. Stress includes 10 samples per condition. Exact counts for night, tilt, shadows, glare, dust and occlusion were each zero. Motion blur, snow and reduced resolution each scored 9/10. Scores do not estimate real road accuracy. Detailed counts in JSON.

## Reproduction from repository after editable install with dev dependencies

Clean Windows wheel environment, sum of installed distribution file sizes after smoke tests (including generated caches where recorded). PlateVision 965,353 bytes, required dependencies about 129.4 MB combined (NumPy, Pillow, ORT, packaging, flatbuffers and protobuf), optional PyAV 71.5 MB. Figures exclude pip.

Weight-only INT8 export via python -m training.train --int8-dir local/int8 yielded 173,807 bytes total. Pass model=("local/int8/region.json","local/int8/glyph.json") to PlateRecognizer. ORT executed both graphs. Counting expected strings present anywhere in each image gave 200/200 basic and 96/170 stress. This check omits IoU matching. DequantizeLinear restores floating weights for Gemm, so no INT8 compute speedup is claimed.

~~~text
python -m training.generate local/final --count 100 --seed 60000 --plates 2
python -m benchmarks.evaluate local/final/labels.jsonl
python -m training.generate local/adverse --count 170 --seed 90000 --stress
python -m benchmarks.evaluate local/adverse/labels.jsonl
~~~

## Linux comparison protocol (unexecuted)

Use separate environments for each upstream engine per its own installation guide. Record exact commits, pip freeze, providers, model hashes and CPU settings. Use identical manifest and images, one engine at a time. Run from project root with the corresponding environment's Python.

~~~text
python benchmarks/compare.py nomeroff local/final/labels.jsonl local/nomeroff.json
python benchmarks/compare.py fast-alpr local/final/labels.jsonl local/fast.json
python benchmarks/compare.py fast-plate-ocr local/final/labels.jsonl local/ocr.json
~~~

Back in PlateVision environment run python -m benchmarks.evaluate local/final/labels.jsonl --predictions local/fast.json and similarly for Nomeroff. Verify the upstream bbox convention and score field before computing AP. Constant fallback scores cannot rank detections. The OCR-only adapter reports exact counts on reference crops, a separate task. Adapters require verification against installed upstream versions. No comparison was run. Before road evaluation split by vehicle, camera and sequence. Pass --train train.jsonl to check overlap for available identifiers, hashes and seeds. Missing identifiers cannot rule out leakage.


## UA road photos, FP32 versus static Conv quantization

Windows 10, Core i3-8145U, Python 3.12, ORT CPU 1.32, two intra-op threads,
OpenCV 5.1 preprocessing. Two warm passes over 29 mixed-size JPEGs in memory,
including decode. Times in milliseconds. Accuracy counted once per photo.

|Profile|Detector|Mean|Median|P95|Detector ORT mean|Single /24|Double /5|
|---|---|---:|---:|---:|---:|---:|---:|
|Nano|FP32|73.8|56.8|138.2|30.0|23|0|
|Nano|INT8|85.9|69.1|153.2|41.7|23|0|
|Balanced|FP32|115.4|107.1|174.6|65.5|22|2|
|Balanced|INT8|135.5|110.6|258.5|82.5|22|2|
|Accurate|FP32|189.2|174.8|265.1|87.9|22|2|
|Accurate|INT8|239.1|215.7|331.5|130.8|22|0|

Exactly one output must match the provided string. Additional plates count
as misses even when the reference is present (Accurate on 2.jpeg).
There are no box metrics here. The 24 single-line photos cover 20 labels.
FP32 single-line accuracy averaged equally across labels was 95%, 92.5%
and 90% respectively. Five double-line examples are too few to generalize.
One reference (29.jpeg) needs Cyrillic letters outside the OCR vocabulary.
No fixed 1080p claim or comparison with another library follows from this run.

Conv QDQ reduced detector size from 7.77-7.84 MB to 2.70-2.76 MB.
OCR stayed unchanged. Keep FP32 for this CPU. Raw timings and hashes
are in [ua_road.jsonl](benchmarks/ua_road.jsonl).

Run from the checkout with PlateVision installed after reviewing model and data terms.

~~~sh
python -m pip install onnx==1.23.2
python -m benchmarks.road_cpu --download --runs 1 --threads 1
python -m training.quantize_detector --models nano balanced accurate
python -m benchmarks.ua_road --download --runs 2
~~~

For FP32 only, skip ONNX installation and conversion, then append
`--precisions fp32` to the last command. Omit --download for cached data.


## Experimental stacked retry (development data)

Same FP32 protocol as above. The five double-line images informed the design,
so these are regression measurements only. No independent generalization claim.

|Profile|Single /24|Double before /5|Double after /5|Mean ms with retry|
|---|---:|---:|---:|---:|
|Nano|23|0|2|77.0|
|Balanced|22|2|4|113.5|
|Accurate|22|2|2|210.8|

Run `python -m benchmarks.ua_road --ua-stacked --precisions fp32 --runs 2`.
See benchmarks/ua_stacked.jsonl. Timing differences between runs include CPU
variability. Set PLATEVISION_UA_DATA=local/ua and PLATEVISION_ROAD_CACHE=local/road
for the offline integration test.


## Cyrillic isolated glyphs, synthetic only

IBM Plex Sans, unseen font, seed 909. The exported ONNX classifier got
1,246 of 1,320 isolated glyphs correct (94.4%). Same renderer family as
training. This excludes segmentation and is not a plate accuracy estimate.

## Cyrillic and stacked retry, road development set only

Run `python -m benchmarks.ua_road --ua-stacked --ua-cyrillic --precisions fp32 --runs 1`.
See benchmarks/ua_cyrillic.jsonl. Nano, Balanced and Accurate respectively
matched 23, 22 and 22 of 24 single-line frames, and 3, 5 and 3 of 5 double-line
frames. Only 29.jpeg required distinct Cyrillic characters. The geometry
and retry logic were developed with these photos. Independent field accuracy
remains unknown. No timing comparison from this single pass.


## Additional motorcycle photos

Run `python -m benchmarks.ua_extra --download` with local/road populated.
Two new full-frame motorcycle photos with filename references, FP32 CPU,
OpenCV and both stacked options enabled. Strict matches were Nano 1/2,
Balanced 2/2 and Accurate 2/2. Upstream training overlap is unknown.
Do not pool with the five development frames.

## Word reader experiments (no road photos)

The separate custom plate illustration was read as ?????. On 12 words
rendered in two IBM Plex Sans weights, 15/24 exact before serif normalization,
22/24 after with two abstentions. These are development results. The font
was excluded from weight fitting but informed preprocessing.
Reproduce with `python -m benchmarks.ua_words` using the font in MODEL_SOURCES.md.


## Mixed Ukrainian glyphs and digits (synthetic only)

With the extra fonts in MODEL_SOURCES.md run
`python -m benchmarks.ua_words --mixed` and repeat with `--font ptsans`.
On IBM Plex Sans, 17/24 exact, 2 abstentions, 3 additional references
among alternatives. Before adding Noto Sans to training, 14/24 exact.
The final exported model reached 1561/1720 isolated glyphs on IBM Plex Sans.
The separate PT Sans regular check reached 8/12 exact and one additional
reference among alternatives. Same strings and renderer, different font.
No road claims. Letters-only regression stayed at 22/24.

Road regression with the separate existing Balanced FP32 pipeline remained
22/24 single-line, 5/5 stacked and 2/2 additional motorcycle photos.


## Artificial degradation on 24 single-line source frames

Use `python -m benchmarks.degraded` and repeat with `--recover`.
Balanced FP32, OpenCV, two CPU inference threads. Each cell gives exact
matches / empty frames / other mismatches. Other mismatches include wrong
strings or extra outputs. This is a development test, not night footage.

|Transform|Standard|Recovery|
|---|---:|---:|
|960 px long side|23 / 0 / 1|23 / 0 / 1|
|Gamma 1.7, peak 52|22 / 0 / 2|22 / 0 / 2|
|Gaussian blur sigma 2|11 / 12 / 1|14 / 7 / 3|
|360 px on 960 canvas|9 / 8 / 7|9 / 8 / 7|
|960 px on 1920 canvas|20 / 1 / 3|20 / 1 / 3|

No observed benefit on dark or small examples. Blur recovery trades fewer
abstentions for more incorrect outputs. No negative-scene false positive
rate was measured.

## Video conversion microbenchmark

Run `python -m benchmarks.video_decode path/to/clip.mp4` with PyAV.
Local five-frame 640x360 MPEG-4 test file, 10 opens per sample, six
alternating runs, one in five frames retained, decoded pixel sum checked.
Median time for 50 decoded frames was 48.68 ms converting all frames
and 37.95 ms converting selected frames only. Includes file opens and
checksum. Excludes network, tracking and inference. This simulates the live
sampling change and does not estimate camera FPS.


## Single-line Ukrainian standard OCR experiment

Run `python -m benchmarks.standard` with local/ua, local/road and the pinned
PT Sans file. Balanced CPU detection once per source, one box per photo,
identical RGB crops for both readers, threshold 0.7. Strict whole strings.
Rejected reads count as misses. This tests OCR on detector crops, not AP.
The road examples informed geometry changes and are development data.

|Road crops|Global exact|Standard exact|Standard abstentions|
|---|---:|---:|---:|
|24 original|22|12|10|
|Same 24 at half width and height|20|6|16|

Keep the global reader for road images. Component extraction is a major
limitation. Position masks also make confidence scores incomparable.

### Generated data only

|Clean generated crops|Global exact|Standard exact|
|---|---:|---:|
|PT Sans development|70/100|100/100|
|Pillow default alternate font|81/100|100/100|

Distinct labels across sets, generated with common upright layout.
PT Sans errors informed the alternate digit 3 augmentation. The second
font tests the same renderer. Neither is representative of field performance.
Isolated IBM Plex Sans glyphs without slot masking scored 1033/1056.
The glyph result cannot be interpreted as plate accuracy.


## Whole-row sequence OCR

Run `python -m benchmarks.standard` using the same cached fixtures as above.
The script rejects overlap between the generated training strings and
road references, and excludes training strings from generated tests.
Threshold 0.7, same Balanced boxes for all readers. Single-line road
development data informed alignment. All counts below are exact strings.

|Road inputs|Global|Segmented UA|Whole-row UA|
|---|---:|---:|---:|
|Original crops|22/24|12/24|11/24|
|Half-size copies|20/24|6/24|3/24|

Whole-row OCR abstained on 8 original crops and 7 reduced crops.
Median of five warm batch times divided by 24, CPU with two ORT threads,
including OCR preprocessing but excluding detection and file I/O, was
2.966 ms global, 2.470 ms segmented and 3.342 ms whole-row per crop.
The latter includes 28 normalized views. These are throughput measurements.

### Separate synthetic sequence tests

|Generated inputs|Global|Segmented UA|Whole-row UA|
|---|---:|---:|---:|
|PT Sans|70/100|100/100|99/100|
|Pillow default|81/100|100/100|81/100|

These clean layouts are development tests, including the PT Sans digit
shapes that guided augmentation. No claim of field accuracy or superiority.


AUTO.RIA pilot only. 46 accepted from first 512 train records. Best single-alignment validation exact 5/96, same as initial model after three epochs. No test split accessed in pilot. Not comparable to pooled CLI scores.


AUTO.RIA full fine tuning, 39,994 unique retained train crops. Validation exact 264 to 818 of 1,914. Test exact 304 to 862 of 2,056. Replayed exported ONNX CPU on normalized test arrays, 13,038 of 16,448 slots correct. Single alignment without rejection. Camera overlap unknown. Separate development check with normal pooled OCR at 0.7 on Balanced boxes excluded 3 of 24 road frames by training text. Global 19/21 vs candidate 13/21 with 5 abstentions. This check is not an independent test.
CNN pilot only. One epoch on 384 retained training crops, 0/96 exact test. Pipeline smoke test only. Full run pending.
Full CNN trained on 39994 retained AUTO.RIA rows. Epoch 17 achieved 1765/1914 validation. CPU ONNX replay on test arrays gave 1851/2056 exact and 16010/16448 characters, versus previous fine-tune 862/2056 exact. At mean score threshold 0.7, 2053 accepted, same 1851 correct. Separate development comparison using shared Balanced boxes excluding training labels gave global 19/21 and CNN 16/21 (two abstentions).


First CNN five-view geometric probability pooling on retained AUTO.RIA arrays. Same model and CPU, normalized inputs. Validation exact 1765 to 1796 of 1914, test 1851 to 1876 of 2056. Single run on test including pooling 0.092 to 0.583 ms per crop excluding detection and normalization. No confidence filter. Five views chosen after validation experiments. Not a fresh external test.
CNN v2 trained on 71305 crops. Validation exact 1787 single and 1801 five-view of 1914. Retained AUTO.RIA test (2056 normalized crops without threshold): v1 single 1851, v2 single 1875, v1 pooled 1876, v2 pooled 1905. V2 pooled correct characters 16154/16448. Reused test set, not an external road evaluation.


V2 five-view validation errors by number of wrong characters (1 to 7): 65, 22, 12, 5, 5, 3, 1. The untrained v3 residual preserved 1801/1914 on validation. Pilot epoch tied 90/96 with starting weights. No full v3 training result yet.
Full v3, 71305 training rows. Validation 1822/1914 single and 1840/1914 pooled. Retained AUTO.RIA test 1923/2056 single, 1953/2056 pooled, 16225/16448 pooled correct characters. Same reused normalized arrays without threshold. Improvement of 48 exact reads over v2 in each mode. No new independent road test.


V3 adaptive perspective retry, CPU, unthresholded preprocessed AUTO.RIA rows. Test exact 1977/2056 versus five-view 1953/2056. One timed pass 0.583 vs 0.468 ms per crop excluding detection and normalization. Validation exact 1853 vs 1840 of 1914. Separate artificial validation transforms (python -m benchmarks.cnn_stress): blur 1766 vs 1761, perspective 1793 vs 1015, half-scale 1805 vs 1797. The transform and validation set informed development. Reused test data, no external generalization claim.
V4 epoch 10 on 71305 crops. Reused AUTO.RIA test exact 1940 single, 1966 five views, 1978 adaptive of 2056. Adaptive character matches 16287/16448. Adaptive validation 1852/1914 vs v3 1853. Artificial validation blur 1825, perspective 1823, half-size 1830 of 1914 with adaptive inference. Half-size five-view scored 1834.


python -m benchmarks.cnn_vote compares v4 with selective v3 voting on the same normalized AUTO.RIA crops without confidence rejection. Validation 1852 to 1855 of 1914, 50 retries. Test 1978 to 1980 of 2056, 55 retries, 3 fixes and 1 regression. Correct slots dropped from 16287 to 16276 of 16448. One CPU pass 0.548 to 0.674 ms per crop, excluding preprocessing and detection. Validation used for rule selection. Test set reused.


python -m benchmarks.refine_road on 24 single-line road development images. Balanced OCR exact 22 before and after contour retry, local CNN v4 perspective 20 to 21. No training-overlap exclusion for this diagnostic. python -m benchmarks.geometry_eval --download on one labeled VIA image measured Balanced bbox IoU 0.865 and mean contour corner error 10.95 px. Separate artificial composites on 1920x1080 gray canvases contained four copies of this photo at each width 240, 360, 480, 600. At IoU >= 0.5 full frame yielded 0/4 at every width, multiscale 0, 0, 4, 4 respectively with no extra detections. Repeated content cannot establish road recall.


## Learned corner pilot

283 training, 55 validation, 93 WOG low-light crops. Best epoch 40 of 48. Mean Euclidean corner error in unit crop coordinates on ground-truth bounding boxes, compared with using rectangle corners. Validation 0.1407 to 0.0428, WOG 0.1976 to 0.0765. WOG was also inspected in a shorter pilot. Separate 24-frame development run with Balanced detector and OpenCV preprocessing. V4 perspective exact 20 without vs 23 with CNN corner retry. Global OCR 22 in both cases. No general accuracy claim.
Full corner evaluation on common retained splits. Mean normalized error pilot vs full on 1503 validation crops 0.05405 vs 0.01945, on 157 WOG crops 0.07546 vs 0.02499. WOG rectangle baseline 0.19441. Balanced on 24 single-line development frames with full corners gave global 22 exact and v4 perspective 23, unchanged from pilot.


Joint pilot trained on 96 frames with 32 validation and 32 WOG frames. Confidence 0.4, NMS IoU 0.45 and one-to-one matching at IoU 0.5. Validation 1 match from 3 predictions for 34 labels. WOG 0 predictions for 33 labels. No pilot deployment recommended.
Full joint detector, 15944 training frames. Replayed exported ONNX with pilot thresholds. Validation 1229 matches /1387 predictions /1457 labels. WOG 78/79/157. On 24 development photos with v4 perspective OCR, Balanced detector 20 exact versus joint 15. No independent vehicle split verified.


Detector v2 pilot, two fine-tuning epochs on 96 frames with validation F1 selection. python -m benchmarks.detector_v2 --pilot on shared 512 cached frames using v1 full and v2 pilot (v1 resized to 320). Val 32 frames, 35 labels: 19/21 vs 28/35 matched/predicted. Among 10 boxes under 48 px wide, 2 vs 7 matches. WOG 32 frames with 33 labels: 14/14 vs 18/23 matched/predicted. Warm CPU sequential detector calls about 4.7 vs 10.5 ms. Small reused subsets, no full-run claims.

### Full Detector v2
15944 training frames, initialized from v1. Same protocol as pilot on full shared 512 caches, separate CPU timings (2 threads). Matches/predictions, small hits, mean detector ms, v1 then v2.
- Val (2162 frames, 1501 labels, 552 small) 1221/1358, 351, 4.68 vs 1290/1447, 436, 12.54.
- WOG (156 frames, 157 labels, 13 small) 73/75, 2, 4.68 vs 101/101, 4, 11.38. Resampling differs from native v1 above. No separate night labels evaluated.
- UA road development one_line with identical v4 perspective OCR, OpenCV preprocessing, exact single result on 15/24 v1, 20/24 v2 and 20/24 Balanced. No vehicle independence established.
Detector v2 threshold sweep (python -m benchmarks.detector_threshold). Validation F1 over 0.05 to 0.90 step 0.01, greedy score-ordered matching. Best 0.39 gave 1304/1474 matches/predictions (87.66%) vs 1290/1447 (87.52%) at 0.40. WOG replay at 0.39 gave 102/104 (F1 78.16%, 4/13 small) vs 101/101 (78.29%, 4/13 small).
python -m benchmarks.detector_v2 --adaptive-zoom (full v2, CPU 2 threads, cached 512 frames). Val 1309/1489 matches/predictions, small 450/552, mean 20.54 ms. WOG 106/106, small 6/13, mean 14.92 ms. Compared to separate runs above. Detection only.
tune_zoom.cmd compares 24 zoom settings using cached v2 frames, selecting by validation F1. Raising proposal-to-zoom IoU from 0.25 to 0.70 at confidence 0.40 changed validation hits 1309 to 1307, false positives 180 to 167, small hits 450 to 449, F1 87.56% to 87.87%. WOG unchanged at 106 hits, zero false positives, six small hits. Reused development splits.
python -m benchmarks.tune_ocr_filter compares 78 OCR and combined confidence cutoff pairs (v2 zoom, v4 perspective, cached grayscale 512). Best validation box F1 among filtered outputs 67.19% at default 0.70 OCR, no combined floor. Matched/false boxes before and after OCR were 1307/167 to 773/27 on validation and 106/0 to 34/0 on WOG. No transcription metric on these caches. Separate original UA road one_line development batch of 24 with zoom gave 20 exact single results and 23 outputs total both with and without retry.
python -m benchmarks.ua_recovery uses local v2 + perspective v4, adaptive zoom, 24 original UA one_line development photos. Exact single outputs 20 without recovery, 22 with previous recovery, 23 with expanded crop retry. Expected text present on 24 with updated recovery, 25 total outputs. Extra box unverified. Padding selected after inspecting errors on these same photos, not independent accuracy.

### Original-resolution AUTO.RIA UA validation
Run python -m benchmarks.ua_originals with local training caches, UA fixtures and models. Downloads missing original val frames from autoriaNumberplateDataset-2026-01-13 via pinned archive index and CRC. Select unique 8-character eu-ua-2004/2015 labels, normalize visually equivalent Cyrillic glyphs, exclude known detector train image hashes, annotated train texts, local OCR train texts and UA development photos/texts. 214 targets, 210 with bbox aspect <= 2.3. Match requires IoU >= 0.5 and exact text, extra predictions not penalized. Not an independent test. Detector validation reused, incomplete train annotations, unknown upstream model overlap and no camera split.
- V2 zoom detector alone matched 202. V4 perspective OCR retained one spatial match and zero exact with or without recovery.
- V2 zoom with Balanced OCR retained 202 and read 182 exactly (85.05%) without recovery.
- Balanced retained 210 (211 with recovery), 198 exact both ways (92.52%). Prefer Balanced on compact plates. Do not extrapolate to general UA traffic.
python -m benchmarks.ua_compact on the same 214 AUTO.RIA targets, V2 zoom + V4 perspective with ua_stacked=True, recover off. 162 spatially matched outputs, 128 exact (59.81%) vs zero exact without row assembly. Even indices used for layout experiments 62/107, odd 66/107. Visual inspection and prior benchmarks used this dataset, so neither is independent. Extra predictions not penalized. Balanced remains better on this set.
Updated ua_compact with individual connected components on grayscale and illumination-normalized fields. Same v2 zoom + v4, 184 matched outputs and 153/214 exact (71.50%), up from 128. Even 77/107, odd 76/107. Reused validation data, not a blind test. Extra detections not penalized.
Narrow glyph padding and conditional axis-aligned retry (ua_compact, same validation sample). Even 82/107, odd 80/107. Total 188 spatial matches, 162/214 exact (75.70%). Paired comparison to 153/214 with shared detections found 152 unchanged correct, 10 fixed, 1 regression and 51 still incorrect. This metric ignores extra boxes.
Original bbox aspect gate for compact retry. Same 214 validation targets, v2 zoom and v4 stacked. python -m benchmarks.ua_compact gave 189 matches and 163 exact (83 even, 80 odd). With --recover, 192 matches and 166 exact (86 even, 80 odd). Recovery was already available. Extra outputs not penalized.

### Compact CNN experiment
train_compact.cmd requires the local v4 checkpoint, training dependencies, cached annotations and split hashes. Three CPU epochs with frozen BN statistics and seed 83 on 2818 reconstructed views from 680 real AUTO.RIA train frames (2026-01-13 archive). Teacher filter requires at least four correct positions. Excluded known val/test_wog plate strings and frame hashes. No verified vehicle split. Exported ONNX 669669 bytes, local use only pending license review.
Shared detection benchmark without recovery on 214 reused validation targets gave 163 v4 vs 168 fine-tuned (7 fixes, 2 regressions). Both scored 20/24 on original one-line development frames. Separate single-line AUTO.RIA OCR test crops with perspective inference gave 1978/2056 v4 vs 1952/2056 candidate. Keep v4 primary.
python -m benchmarks.ua_compact --recover --compact-ocr local/compact/experiment/ocr.json yielded 172/214 exact (86+86), 187 spatial matches vs 166 exact and 192 matches with v4 alone. Extra detections not penalized. These are development results.
python -m benchmarks.compare_v5 paired replay, v4 + Compact experiment vs v5 + Compact v3. Same detector v2, CPU, adaptive zoom and recovery. One-line photos 23/24 both. AUTO.RIA compact targets 172 vs 170 of 214 (3 fixed, 5 lost). Keeping v4 primary, Compact v2 got 171 and v3 got 170. Reused validation data, no independent night test. Clean OCR test crops 1978 vs 1970 of 2056 (3 fixed, 11 lost). Separate artificial validation distortions on 1914 crops gave 1825 vs 1831 Gaussian blur and 1830 vs 1837 half resolution. No default changes.
CTC pilot. AUTO.RIA OCR UA 2025-01-10, v4 transfer, 3072 training crops, 3 epochs, shortened labels by edge masking. Greedy val 1727/1914, five-view val 1768. python -m benchmarks.ctc_eval on reused test crops gave 1851/2056 five-view (1787 single), v4 perspective 1978. Adjacent repeats 972/1089 vs 1053. UA development one-line with v2 zoom and recovery 19/24 vs 23. Variable-length road accuracy untested.
Full CTC user run, 12 epochs on 39994 AUTO.RIA OCR UA train crops. Best greedy validation 1824/1914. python -m benchmarks.ctc_eval --full on reused test crops, CTC five views 1942/2056 vs v4 perspective 1978/2056 (6 fixes, 42 losses). Adjacent repeats 1034/1089 vs 1053. UA development one-line v2 zoom 19/24 without recovery, 20/24 with recovery. No independent variable-length evaluation.
python -m benchmarks.ctc_decode selects from 14 configurations on AUTO.RIA validation. Perspective retry and blank weight 0.25 gave 1845/1914 vs 1835. Frozen choice on reused OCR test gave 1961/2056 vs 1942 (23 fixes, 4 losses), length errors 10 to 4. One-line development photos with v2 zoom went from 19 to 21 exact without recovery and 20 to 23 with recovery. No independent variable-length evidence.
python -m benchmarks.refine_rows, original cached AUTO.RIA OCR tensors, warm CPU 2 threads, one run including output stacking, no image decoding. v4 perspective vs optional refined profile. Validation 1852 vs 1859/1914. Reused test 1978 vs 1982/2056, 8 fixes and 4 regressions. Mean batch time per crop 0.605 vs 0.985 ms. UA development one-line v2 zoom unchanged at 20/24 and 23/24 with recovery.
python -m benchmarks.adaptive_rows compares v4 refined and adaptive. Threshold 0.99 selected by unchanged validation transcripts (1623/1914 early exits). Identical test transcripts, 1982/2056 exact. Warm CPU two threads, median of three batch runs per cached OCR tensor 0.969 vs 0.628 ms. Single calls on 2056 tensors mean/median/P95 ms 1.170/0.711/5.981 vs 0.794/0.182/6.026. Excludes detection and image preparation. Both 23/24 on one-line development photos with v2 zoom and recovery. Confidence scores can differ.
python -m benchmarks.zoom_budget on v2 FP32. Raising optional zoom_threshold 0.10 to 0.25 reduced retries 1529 to 349 on 2162 validation frames. Direct rerun 1307/1501 matches, 449/552 small unchanged, 163 false positives vs 167. WOG 106/157 with zero false positives both. Reused data. python -m benchmarks.frame_stages --zoom-threshold 0.25 vs 0.1 on i3-8145U 2 ORT threads, predecoded 24 one-line photos repeated three times, v4 adaptive without recovery. Mean detect + OCR 29.12 to 20.53 ms, P95 48.95 to 37.23 ms, 20/24 exact both. Separate INT8 experiment calibrated on 64 train frames, 198550 bytes, mean 31.89 ms vs FP32 25.03 ms at 0.1 in initial run.
python -m benchmarks.crop_timing, 24 UA one_line development frames, 27 detected crops from FP32 v2 zoom threshold 0.25. After one warmup per crop, 10 repeats. Before/after mean rectifier 0.997/0.734 ms and sequence preparation 1.337/1.154 ms. Combined 2.334 to 1.888 ms per crop. Same SHA256 of concatenated crop and OCR tensor bytes. Single local before/after runs, excludes neural inference. Post-change frame_stages --zoom-threshold .25 still 20/24 without recovery.
Controlled duplicate-frame workload only. Temporary lossless FFV1 clip, 8 resized UA road stills at 960x540 repeated 3 times each, 24 fps. Warm V2 zoom .25 with v4 adaptive, CPU 2 threads, decode + inference + tracking, deduplication off. Baseline 37.75/37.96 ms per frame vs reuse_identical 26.50/26.36. Same 21 emitted text/box/track tuples. Not representative of moving traffic.
python -m benchmarks.compact_retry paired comparison and python -m benchmarks.ua_compact --compact-retry --recover --compact-ocr local/compact/experiment/ocr.json. v2 zoom, v4 perspective and Compact v1. AUTO.RIA reused original validation photos. Even (tuning) 86 to 87/107, odd 86 to 90/107. Five fixed, zero exact losses. Output count 190 to 193, unmatched to annotated target unchanged. Not an independent false positive study. Additional tiled inference increases latency.

### Optional fallback on compact UA validation frames

Run python -m benchmarks.compact_fallback with the pre-existing local manifests and AUTO.RIA cache, or append --ocr-only for the lighter option. CPU, two ORT threads, OpenCV, v2 zoom + Compact v1, v4 perspective, compact retry and recovery. When no plates were returned or OCR confidence was below 0.95, the backup processed that frame. For a weak existing result replacement requires IoU >= 0.5 and higher OCR confidence. These confidence values are not calibrated across models.

| Backup | Calls | Exact even/odd | Total exact | Outputs | Matched boxes |
|---|---:|---:|---:|---:|---:|
| None | 0 | 87/90 | 177/214 | 193 | 190 |
| v2 detector + external cct_xs_v1_global | 38 | 98/98 | 196/214 | 212 | 209 |
| Balanced YOLOv9-t 512 + cct_xs_v1_global | 38 | 99/102 | 201/214 | 214 | 211 |

Same reused AUTO.RIA validation targets, 210 compact by aspect ratio. Several thresholds explored on these same images. Both halves are development results. Exact requires IoU >= 0.5 and canonical text, extra detections do not reduce this metric. No claim of independent accuracy, speed, or superiority over Nomeroff. External manifests mark licenses unverified. No model redistribution.

### Whole-field compact OCR, local models only

Run python -m benchmarks.ua_compact --compact-retry --recover --compact-ocr local/compact/experiment/ocr.json --field-ocr local/compact/fields/ocr.json from the prepared workspace. CPU, two ORT threads, OpenCV, v2 zoom, v4 perspective, Compact v1, local field reader. No external backup. Total 2636150 bytes. Two runs gave 193/214 exact with target IoU >= 0.5 and canonical text (96/107 even, 97/107 odd) vs prior 177/214. 204 targets had matching boxes. 208 outputs, 189/214 exact with no additional output. Other boxes may be unlabeled vehicles. Second run per-image wall times including decode and first model loads, mean 329.87 ms, median 107.44 ms, P95 1162.67 ms. Same reused tuning photos, no independent accuracy claim.

train_fields.cmd uses v4 transfer with 681 annotations on 680 AUTO.RIA 2026-01-13 training frames, excluding known validation and WOG strings and frame hashes. Seed 83, 10 epochs. Each crop has original and three seeded geometric variants. Minimum cross entropy across two fixed row layouts, no glyph segmentation required for field branch. Inference combines these with the existing compact reader. Multiple retry and pooling variants explored using failures in this evaluation set. Model manifest under local/compact/fields. No rights to redistribute weights assumed.

### Bounded compact retries

Run python -m benchmarks.ua_compact --compact-ocr local/compact/experiment/ocr.json --field-ocr local/compact/fields/ocr.json --field-candidates 6 --zoom-threshold .25. Same CPU, models and reused AUTO.RIA subset as above. No legacy recovery or compact tiling. Disable intra-op spinning for the four field-profile sessions. Use six detector transforms, top six proposals and stop checking overlapping hypotheses after confidence 0.97. Histogram percentiles replace pixel sorting. These settings were explored on the same data, including failures.

- 193/214 target exact (96+97), 190 single exact, 206 outputs. Mean/median/P95 84.77/46.55/232.88 ms. Second run through examples.compact_local.local_reader(True), identical counts and 83.63/45.41/230.34 ms. 143/214 below 100 ms in the second run. Includes byte decoding and first inference. No guarantee for other camera distributions. A global candidate limit can suppress lower-confidence cars.
- Additional experiment train_fields.cmd --robust, 12 epochs on the same 681 training labels with three additional synthetic rotation/shear/blur variants. Local fields-v2 got 192/214, 189 single, 85.76 ms mean. Not adopted. No independent evidence for 95%.

### Color cast and compact layout corrections
Use the bounded compact command above or examples/compact_local.py with --fast. Same four locally trained ONNX files, no external fallback. Restrict the blue-band mask to the left 36 of 240 columns in both compact readers. This recovered 10 additional target reads on the reused AUTO.RIA development set (203/214). For near-square boxes the whole-field reader can now win a close disagreement within 0.02 if its confidence is at least 0.95 and the prior confidence is below 0.995. This raised target reads to 205/214 (95.79%, 102 even, 103 odd). There were 215 outputs, 211 targets matched by position and 202/214 (94.39%) exact with only one output. Extra predictions are not penalized in the 205 metric.

Two CPU runs from encoded originals, mean/median/P95 milliseconds 81.93/45.72/207.05 and 79.89/45.10/206.41. In the latter, 140/214 frames finished under 100 ms. Same 205 target and 202 single matches. Original failure inspection and tuning used these photos, including both halves. Not a blind accuracy estimate or directly comparable with another library. Previously trained weights predate the mask fix. Re-training with the corrected preprocessing may yield different results.

### Local compact UA, optional three-row retry
AUTO.RIA validation photos reused for development, no independent accuracy estimate. Same local weights, CPU, two intra-op threads. Exact canonical text with IoU >= 0.5 rose from 205/214 to 208/214 (97.20%). Matched 212, returned 215 predictions. Requiring exactly one correct output gave 205/214 vs 202/214 before. Mean/median/P95 123.53/60.22/352.96 ms, including some concurrent test activity. Baseline mean about 80 ms.
```
python -m benchmarks.ua_compact --compact-ocr local/compact/experiment/ocr.json --field-ocr local/compact/fields/ocr.json --field-candidates 6 --zoom-threshold .25 --three-row-retry
```

### Wide compact retry
Same AUTO.RIA development set and command as above. Low-confidence wide crops now require two agreeing proposals for three-row recovery. Exact 209/214 (97.66%), single exact 206/214, matched 212, outputs 215. Mean/median/P95 132.44/65.96/397.09 ms with concurrent test activity. No retraining. 90 passed, 12 skipped. Two missing outputs still lack reliable OCR consensus.

### Missing narrow plates
Same AUTO.RIA development photos and command. With --three-row-retry, empty results can be recovered by agreement on a complete sequence across at least three overlapping proposals. Exact 210/214 (98.13%), matched 213, single exact 207, outputs 216. Mean/median/P95 127.55/60.08/372.59 ms with concurrent tests. 91 passed, 12 skipped. No retraining. Next validate on independent negatives and unseen vehicles.

### Two-row recovery under oblique views
Same AUTO.RIA development photos and command. Empty-result retry now checks up to three spatial groups, requiring matching full text from two rectifications for the two-row fallback. Matched 214/214, exact 211/214 (98.60%), single exact 208/214 (97.20%), 217 predictions. Mean/median/P95 145.4/66.81/476.54 ms with concurrent tests. 93 passed, 12 skipped. No retraining. Parameters explored on this set, so independent evaluation including negative images is needed.

### Horizontal zoom and two-row consensus
Same AUTO.RIA development set and --three-row-retry command. For uncertain crops, vote by row at several widths and require full-text support from two crops. Matched 214/214, exact 212/214 (99.07%), single exact 209/214 (97.66%), 217 predictions. Mean/median/P95 127.53/56.22/411.06 ms with concurrent tests. 94 passed, 12 skipped. No retraining. Zoom parameters selected after examining errors on these photos. This does not establish 99% on new vehicles. Next evaluate on independent data and audit extra detections.

### UA-1995 separate OCR baseline
Run python -m benchmarks.ua1995 and repeat with --ctc from the project with existing local models, training metadata and detector annotation caches. AUTO.RIA 2023-02-06 UA-1995 test split, 3579 crops, first occurrence per canonical plate in ZIP order, 2088 unique labels after filtering against local OCR training hashes/texts and available detector train/val texts. Camera and vehicle independence unknown. All labels have five digits and two letters. Frozen v4 fixed eight-slot OCR returned 2044 answers, 0 exact. Local ctc-full returned 2024, 22 exact (1.05% of 2088). No detection or training. Separate from modern compact development scores. Next train a seven-slot OCR on train only, tune on val, exclude test identities. Tests 94 passed, 12 skipped.

### UA-1995 pilot
Transferred local v4 features and head with no horizontal head padding and DDDDDLL mask. AUTO.RIA UA-1995 (2023-02-06), ARS Online OU, CC BY 4.0. Used every sixth train block, 6248 normalized crops (4403 identities). Excluded archive test labels and file hashes from val/train and val labels and hashes from train. Vehicle/camera overlap beyond these checks unknown. Best validation epoch 4 of 5, 892/978. Export recovered from best.pt after fixing missing archive PIN import. ONNX 669581 bytes. Frozen OCR test via python -m benchmarks.ua1995 --manifest local/ua1995/pilot/ocr.json returned 2042 of 2088, exact 1863/2088 (89.22%), wrong 179, abstentions 46. Compare v4 0 and CTC 22 exact on same crops. No full-frame detection evaluated. 95 passed, 12 skipped. Next compare full training on validation.

### UA-1995 full training, 2026-12-14
Same AUTO.RIA UA-1995 split and exclusions as pilot. 34372 training crops, 9491 unique labels. Best epoch 8/10 (915/978 validation). Repeated python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr.json matched training log. Exact 1933/2088 (92.58%), 137 wrong and 18 abstentions, 70 more correct than pilot. OCR crops only. Verified SHA256 and ONNX batch inference for both profiles. 96 passed, 12 skipped. Next examine validation errors before further tuning.

### UA-1995 refined OCR
Validation via python -m benchmarks.ua1995_views (978 normalized crops). Exact counts 915 baseline, 920 five views, 928 perspective, 930 adaptive refinement, 958 adaptive plus original crop retry. Selected the last profile on validation. Same frozen weights. Run python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr-refined.json. Same previously evaluated AUTO.RIA test crops, 2026/2088 exact (97.03%), 59 incorrect, 3 abstentions. Additional passes on uncertain inputs, latency not benchmarked. No full-frame evaluation. 97 tests passed, 12 skipped.

### UA-1995 vertical margin retry
Optional trim_vertical with retry_original, same full weights. Validation 963/978 vs 958. Tested via python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr-trimmed.json on the same AUTO.RIA test crops. 2030/2088 exact (97.22%), 55 wrong, 3 abstentions, +4 exact vs refined. No fresh test set or latency measurement. 98 tests passed, 12 skipped. Next evaluate remaining single-character errors on validation.

### UA-1995 glyph voting
Opt-in glyph_vote with trim_vertical and retry_original. Validation 969/978 (99.08%), selected on this split. Repeated AUTO.RIA crop test via python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr-vote.json returned 2085, exact 2036/2088 (97.51%), 49 incorrect and 3 abstentions. Six extra exact reads vs trimmed. Same weights, up to twelve additional views on uncertain crops, latency unmeasured. 99 tests passed, 12 skipped.

### UA-1995 repeated view reuse
Reuse predictions by crop index and pixel rectangle in blocks of 32, discarding each block after voting. Validation retry_original stage only, CPU 2 intra-op threads, 978 crops, same precomputed adaptive outputs, two runs each in ABBA order. Input tensors passed to ONNX 7843 to 5841. Times 1.179/1.192 s before and 0.920/0.886 s after. Maximum absolute probability difference 0. These timings exclude initial OCR and decoding. Full crop test repeated with ocr-vote.json, 2036/2088 exact, 2085 returned. Pilot ensemble did not show a consistent validation advantage. 100 tests passed, 12 skipped. Local changes only.

### Automatic Ukrainian format selection
Run python -m benchmarks.ua_formats with local research weights. AUTO.RIA original single-line test crops. Modern 2025 archive filtered by cached test hashes, 2056 tested, 2051 returned, 1994 correct formats, 1938 exact (94.26%). UA-1995 same 2088 as above, 2082 returned, 2077 correct formats, 2029 exact (97.17%). Total 4071/4144 correct formats and 3967/4144 exact. Rejects counted as misses. Separate from compact frames. Tested both whole-row confidence and prefix margin on these sets, so further evaluation needs new data. Both OCRs run, latency unmeasured. Legacy alone got seven more exact than auto on the old set. 102 tests passed, 12 skipped. Local version only.

## PlateFox local Model Hub smoke test
First ten samples from each cited iterator. Modern test crops via benchmarks.ua_formats.modern yielded 8/10 ua-nano, 9/10 ua-balanced and 9/10 ua-auto. UA-1995 validation crops via benchmarks.ua1995_views.validation yielded 10/10 for ua-auto and ua-1995. First ten development photos via benchmarks.ua_originals.samples yielded 10/10 for ua-accurate, requiring exact canonical text and IoU >= 0.5. Small functional checks only. No combined accuracy estimate.

## 0.2.0rc1 release checks (Windows 10 x64, CPython 3.12.10, ORT 1.32 CPU)

Synthetic MP4 stability test via python -m benchmarks.video_soak --cycles 50 --frames 100. One warmup cycle then 5000 frames in 50.54 seconds, repeated 640x360 synthetic scene, default bundled profile, OCR reuse disabled, 2 intra-op threads. RSS sampled after each file, 99,815,424 bytes initially and 99,971,072 at finish and sampled maximum. Process threads 27 to 28. Short sample only. No claim of continuous 24-hour operation.

RTSP failure handling via python -m benchmarks.rtsp_stall with a loopback TCP server that accepts connections but never replies. Timeout parameter 0.5 s. Failure returned in 0.765 s without reconnect. With reconnect a second connection was observed and the test stopped after 1.110 s. This covers handshake stalls only.

Separate real low-light AUTO.RIA test_wog detector evaluation using benchmarks.detector_v2.measure on cached 512 frames, 2 threads. 156 frames, 157 labeled plates. ua-balanced matched 101/157 (64.33%) with 101 predictions. ua-accurate matched 106/157 (67.52%) with 106 predictions. On 13 boxes under 48 pixels wide the results were 4 and 6 matches respectively. IoU threshold 0.5. These frames have been evaluated previously. No OCR ground truth. No comparison against fresh camera data.

### Low-light detection retry (opt-in, 2026-12-14)
python -m benchmarks.night_detect, CPU, 2 intra-op threads, OpenCV, cached 512 grayscale frames from local/detection-v2, Hub profiles from local/hub-installed. Rule selected on validation only (benchmarks.night_cache + benchmarks.night_eval, grid over CLAHE/gamma/stretch, brightness gate, support and acceptance scores) and then frozen; WOG replayed once. Rule: frames with mean luminance < 100 get a CLAHE copy (clip 3, 8x8, luminance only); an equalized box is accepted only if the original frame has a proposal at score >= 0.05 with IoU >= 0.5, score = mean of both >= detection threshold, merged by NMS in original coordinates.
Validation misses before the change: 211 for ua-balanced, 183 in day frames, 116 narrower than 48 px, 118 with best raw score 0.25-0.40, 56 with no proposal at all. Validation has only 256 dim frames (mean < 100), 6 below 60. Lighting is not the main cause of validation misses.
|Profile|Split|Off hits/labels, preds|On hits/labels, preds|Neg. frames with FP off/on|
|-|-|-|-|-|
|ua-balanced|val day (1906 fr.)|1146/1329, 1285|unchanged (gate not triggered)|88/657 both|
|ua-balanced|val dim (256 fr.)|144/172, 162|148/172, 169|9/91 vs 10/91|
|ua-balanced|WOG (156 fr.)|101/157, 101|108/157, 108 (small 4 to 5/13)|no negatives|
|ua-accurate|val day|1161/1329, 1305|unchanged|90/657 both|
|ua-accurate|val dim|146/172, 165|149/172, 170|9/91 vs 10/91|
|ua-accurate|WOG|106/157, 106|113/157, 113 (small 6 to 7/13)|no negatives|
WOG recall 64.33% to 68.79% (balanced) and 67.52% to 71.97% (accurate), precision stays 100% on WOG but val-dim precision falls 88.89% to 87.57% (balanced) and 88.48% to 87.65% (accurate). Latency on WOG, same process, 3 interleaved repeats: balanced median/P95 13.7/19.1 to 29.5/49.6 ms, accurate 15.6/31.5 to 41.0/70.1 ms (one or two extra detector passes on dim frames). Day frames add the brightness check and low-threshold postprocessing, about +1 to +3 ms median in single runs. RSS rose about 8 to 17 MB within the benchmark process; absolute RSS (~1.8 GB) is dominated by the cached frames held in memory, so no absolute footprint claim. Kept off by default: validation gain is small (3 to 4 plates with 1 extra FP frame) and WOG has been seen before. No night negative frames and no fresh night camera data are available, so night false-positive rate is unmeasured. Results in local/night-detect.jsonl.

### Cheaper UA format routing (opt-in, 2026-12-14)
python -m benchmarks.ua_routing cache local/ua-routing.pkl, then eval and verify " -3,2". Same crops as benchmarks.ua_formats: 2056 modern AUTO.RIA test crops and 2088 UA-1995 test crops, CPU 2 threads. The cache replays the current auto path exactly (format 4071, exact 3967). Routing rule: one plain view per network, prefix margin > 2 reads only the modern OCR, < -3 only UA-1995, otherwise the current five-view comparison plus both readers. Thresholds selected on even-indexed crops; odd-indexed crops (2072) gave current 1977 exact, 89 wrong, 6 missed vs routed 1976, 90, 6. Unclear crops sent to the full path: 236/4141 (5.7%).
End-to-end recognize_plate on all 4144 crops: current format 4071, exact 3967, returned 4133 (11 rejects) vs routed format 4070, exact 3966, returned 4133. Wrong format choice 73 vs 74 (1.76% vs 1.79%). Latency mean/median/P95 23.98/18.91/58.85 ms vs 13.14/8.49/39.63 ms. Per stage means from the cache: crop tensor 2.95, single views 0.58, five-view margins 1.79, modern read 1.56, UA-1995 refined read 9.98 ms. Both sets were already used for earlier tuning; no fresh labels. Default unchanged; PlateRecognizer(ua_format_route=(-3, 2)) enables it.

### Live soak harness
benchmarks.live_soak and live_soak.cmd: bounded run (max 48 h) on PLATEFOX_SOAK_SOURCE or a looped --file, JSON line every --sample seconds with RSS, threads, handles, processed frames, plate count and reconnects. No URL or plate text logged. Self-test only: 122 s on a looped synthetic 640x360 MP4, ua-balanced, fps 5, 9116 frames, RSS 106.0 MB at 10 s and 105.4 MB at end, threads 20 to 16 and handles 312 to 306 after the stop. No real camera run yet.

### Per-frame CPU profile (INT8/native decision), 2026-12-14
python -m benchmarks.profile_frames: 29 AUTO.RIA development frames from local/ua (24 one-line, 5 two-line), decoded once, warm, CPU, 2 intra-op threads, cProfile on. ua-balanced median/P95 15.1/23.1 ms; ONNX Runtime run is 61% of self time, cv2.resize 6%. ua-accurate median/P95 25.7/767.4 ms; 8 of 29 frames took 276-855 ms (both layouts). There ONNX Runtime is only 19% of self time; the rest is Python/OpenCV in the compact and field retries (resize 10%, warpAffine 10%, fields._layouts 9%). Conclusion: INT8 could only help ua-balanced, and the earlier local INT8 detector was slower on this CPU; the ua-accurate tail needs fewer or bounded retry views (or native code for fields/stacked), not quantization. Profiler overhead inflates absolute times; shares are indicative. Same reused development frames.
### ua-accurate retry budget, 2026-12-14
New retry_views caps extra field-network views per frame (recover_fields 34 per pose, three-row 45/135 per crop, zoom rows 144 per crop, two-row vote 45 per crop); a step that would overflow is skipped before its views are built. Deterministic, unlike a time limit. ua-accurate default "auto" = 600, chosen on even ua_compact frames (largest cut with at most one lost exact read); retry_views=None restores unbounded retries. Other profiles and explicit manifests stay unbounded.
python -m benchmarks.ua_compact --compact-ocr local/compact/experiment/ocr.json --field-ocr local/compact/fields/ocr.json --field-candidates 6 --zoom-threshold .25 --three-row-retry [--retry-views N], 214 reused AUTO.RIA compact targets, exact even/odd, single exact, mean/median/P95 ms:
|views|exact|single|ms|
|-|-|-|-|
|unbounded|106/106 (212)|209|114.8/50.9/332.9|
|900|105/105 (210)|207|108.4/49.2/327.9|
|750|105/104 (209)|206|109.8/50.7/315.7|
|600|105/104 (209)|206|110.0/51.8/313.8|
|400|104/104 (208)|205|108.1/50.7/320.9|
|250|102/103 (205)|202|96.1/50.2/264.4|
29 local/ua development frames, profile ua-accurate, any exact 21/29 for every budget; median/P95/max ms unbounded 23.8/724.3/789, default 600 23.2/386.5/411, 400 25.3/309.2/311. The slow frames there are mostly formats outside the 22-character alphabet (older two-line, Cyrillic) where retries add time and sometimes a false reading. Trade-off: 3 fewer exact compact reads (212 to 209, 1.4 pp) for roughly half the worst-case latency. Both sets were used during development.
### UA format selector with region-code priors, 2026-12-14
benchmarks.ua_format_prior fits a 5-feature logistic selector (ensemble prefix margin, mean log-score difference, train frequency of the modern region prefix and of the UA-1995 region suffix, rejection difference) on validation caches only: benchmarks.ua_routing cache-val, 1914 modern AUTO.RIA val crops and 978 UA-1995 val crops. Region-code counts come from train labels (39994 modern, 52599 UA-1995). Held-out val halves: exact 1394 to 1405 and 1398 to 1407 of 1446, wrong 51 to 38 and 44 to 35. Weights then applied once, unchanged, to the reused test crops.
End-to-end python -m benchmarks.ua_routing verify -3,2 (real PlateOCR path, 4144 test crops, CPU 2 threads):
|path|format|exact|modern exact|legacy exact|wrong|median/P95 ms|
|-|-|-|-|-|-|-|
|previous rule|4071|3967 (95.73%)|1938/2056|2029/2088|166|18.91/58.85|
|prior selector (default)|4098 (98.89%)|3995 (96.40%)|1975/2056|2020/2088|130|20.03/56.50|
|prior + ua_format_route (-3, 2)|4093|3987|1966|2021|-|8.75/41.03|
Modern crops no longer lose letter prefixes that look like digits (HO, II, CH read as 00, 17, 81); UA-1995 loses 9 exact. Rejections rise by 8. Applies only to profiles with both readers (ua-auto); ua_format_prior=False restores the previous rule. Test crops were reused for earlier development, so this is not an independent estimate.
Detection side checked on val only: accepting sub-threshold boxes (0.15-0.4) when OCR confidence >= 0.95 would add 14 of 211 missed val plates for 1 false box; 100 of 148 weak true boxes are unreadable. Not implemented.
### Hard-example fine-tune of one-line OCR (v6 candidate), 2026-12-14
train_cnn_v6.cmd (training/train_cnn_hard.py): v4 best weights, 6 epochs, lr 6e-5 cosine, per-epoch resampling with weight 5 on misread train crops and 3 on the top 10% loss, v4 augmentation. Train misreads 1686 to 1446, but validation five-view exact 1847 to 1848/1914 (best epoch 4; epochs 1-3 below start). Reused test five-view 1966 to 1969/2056. Difference is within noise; v4 kept, v6 stays local and unused. Remaining train errors look like hard or noisy crops that do not transfer; further OCR gains likely need new data rather than reweighting.

### Validation error review and thin-bar bridging, 2026-12-14
All 67 modern val five-view errors of v4 inspected visually. Few look like label errors (about 3). Roughly 12 are unreadable (motion blur, heavy perspective), about 6 lost the first or last glyphs because rectify() took only the larger half of a light field split by a thin dark vertical bar (frame joint, bolt), and the rest are readable crops misread by the model (often C/H/A at the left edge next to the UA strip, I/T, digits 1/7, 6/8). A horizontal morphological close that keeps a wider quadrilateral recovered those truncated crops (AT8618HB, AP6687IX, AH0413KE, BE0775CK) but changed only 16 modern and 1 UA-1995 val crops: val exact 1851 to 1854 modern, 960 to 959 UA-1995; reused test 1975 to 1975 modern, 2020 to 2018 UA-1995, latency unchanged. Not adopted, code reverted.

### Wikimedia Commons labels, 2026-12-14
Owner labeled 40 of 49 freely licensed Commons files (benchmarks.commons_ua, labels.json local). The set is unsuitable for road evaluation: most files are plate specimens or renderings where the plate fills the whole image (235x50 and 669x144 PNG, diplomatic/transit/sample formats), only about 3 are vehicle scenes. Full-frame detection therefore found 1/35 (ua-auto, ua-balanced, ua-accurate). OCR on the labeled box, ua-auto, 22 labels in modern or UA-1995 format: 17 exact; misses include two labels with Z (not a UA plate letter), one two-row plate and one small scene plate. No night frames, 5 negatives. Not an independent road test.

### Close-up photos (plate fills the frame), 2026-12-14
Owner noted that close-up plate photos were not recognized. The detector expects a plate inside a scene; on AUTO.RIA val OCR crops (500: 300 modern, 200 UA-1995, used for selection) full-frame recognize() returned nothing (0/500). Padding the frame onto a gray canvas and re-detecting reached at best 376/500 and added outputs on 15 of 748 val frames without plates, so it was rejected. Reading an empty frame with plate proportions (width/height 2.5-7) as one crop, accepted at recognition confidence >= 0.9: 484/500 exact, 16 wrong. Same fallback on 4488 plate-shaped strips cut from val frames without plates: 1 false reading. Now default (closeup_ocr=True); only empty plate-shaped frames are affected, so scene frames and the detection, compact and OCR benchmarks are unchanged.
Commons labels (40 files, mostly specimens, owner-labeled), full-frame recognize(): detected 1 to 26/35, exact 0 to 17 (ua-auto, ua-balanced, ua-accurate alike); false boxes unchanged (1, 1, 5).
### Weak detector boxes accepted on confident OCR, 2026-12-15
benchmarks.weak_boxes: detection-v2 frames (512 px gray, IoU >= 0.5 to labeled boxes, one-to-one), real recognize(), CPU 2 threads. Detector proposals with score 0.3-0.4 that do not overlap a strong box or result (IoU < 0.3) are read by OCR and kept at recognition confidence >= 0.95. Floor 0.3: every readable weak val box scored >= 0.3 (cache sweep, floors 0.15-0.3 identical). ua-balanced takes proposals from its single detector pass at 0.3 (strong set unchanged by NMS); ua-accurate reuses the adaptive-zoom coarse pass (0.25). Threshold chosen on val earlier; even/odd val halves both gain.
|profile|split|hits off|hits on|false off/on|false on frames without plates off/on|median/P95 ms off|on|
|-|-|-|-|-|-|-|-|
|ua-balanced|val (2162 frames, 1501 plates, 748 negatives)|766|780|26/27|22/23|15.6/25.7|14.8/20.6|
|ua-accurate|val|1018|1027|50/51|41/42|260-311/456-611|278-376/598-867|
|ua-balanced|test_wog (156 frames, 157 plates, once)|32|33|0/0|-|15.5/26.3|17.9/31.2|
|ua-accurate|test_wog (once)|34|35|0/0|-|167.4/370.1|162.3/357.4|
Here a hit needs a returned plate (detection + accepted OCR), so counts are below the detection-only figures. ua-accurate latency on these frames varied by up to 20% between identical runs; the added OCR costs roughly 5-20% there and is within noise for ua-balanced. Hits here count boxes, not text. On 120 hand-labeled road frames (63 readable plates) weak_box_ocr=0.95 added 1 correct and 3 wrong texts, so it is off by default. val was used for selection and WOG was used earlier; neither is an independent estimate. No night text labels.

## ua-dashcam profile and ua-models-v2 OCR, 2026-12-22
Owner's dashcam (one camera, 1080p), owner-labeled frames, IoU >= 0.3, CPU 2 threads. Profile ua-dashcam: ua-models-v1 detector, ua-models-v2 OCR (training/train_cnn_big.py, about 73M multiply-adds, 128x24 input), tile_size=720, tile_roi=(0, .28, 1, .94), recognition_threshold=0.98. Tiles, area and threshold were chosen on 63 readable plates of the tuning trips: 44 exact, 6 wrong there.
Fresh trips, labeled after the choice and scored once (120 frames, 69 readable plates, 30 at night, no frame or plate text shared with the tuning trips):

| Configuration | Plate box found | Exact | Night exact (of 30) | Wrong | ms median / P95 |
|-|-|-|-|-|-|
| ua-dashcam | 63 | 48 | 20 | 3 | 61 / 106 |
| previous OCR (not released), same tiles, 0.93 | 63 | 39 | 16 | 12 | 58 / 103 |
| ua-balanced | 31 | 18 | 4 | 11 | 14 / 33 |
| ua-accurate | 35 | 21 | 6 | 12 | 146 / 274 |

Reused AUTO.RIA single-line test crops, ua-models-v2 OCR: 2025/2056 modern plates with the old letters, 385/397 with D F G L Y Z. Limits: one camera; half of the frames were picked where a detector suspected a plate; labels were not double-checked; the fresh set is now used. Scripts: benchmarks/dashcam_score.py (data stays local).

### Weak boxes in ua-dashcam, 2026-12-22
The profile now presets weak_box_ocr=0.98: detector boxes scored 0.3-0.4 are kept only when OCR reads them at 0.98 or higher. Exact / wrong through the profile: tuning trips 44 / 6 to 45 / 6 of 63, later trips 48 / 3 to 49 / 3 of 69; answers on unreadable plates 3 to 5 and 2 to 2. A small gain on sets that were already used, not an independent result. No consistent gain from 512 px tiles, a CLAHE pass, padded or corner-free crops, or voting over crops.

## ua-models-v2 OCR in the general profiles, plates seen from the side, 2026-12-22
ua-balanced, ua-accurate and ua-auto now use the ua-models-v2 OCR; ua-nano keeps the small one. Two fixes for angled plates: a crop is read when it is wider than 2.3 heights (was 3, foreshortened plates were dropped without a reading), and with the v2 OCR an uncertain reading (0.7-0.98) is repeated with 3% and 6% margins and replaced only if two of three crops agree and one is sure (0.99).
Dashcam sets that were already used, exact / wrong before and after: ua-balanced 13 / 13 to 23 / 4 of 63 and 18 / 11 to 27 / 2 of 69; ua-accurate 21 / 12 to 31 / 2 of 69; ua-dashcam 45 / 6 to 46 / 6 and 49 / 3 to 50 / 4. Reused AUTO.RIA data: compact plates in ua-accurate 209 / 214 (unchanged), ua-auto modern crops 1975 to 2026 of 2056, UA-1995 crops 2020 to 2034 of 2088.
Cost: OCR of one plate takes a median 6.9 ms instead of 2.2 ms (200 crops, 2 threads, idle PC, remeasured 2026-12-23). On 60 dashcam frames ua-balanced takes a median 11.7 ms instead of 11.9 per frame, P95 28.9 instead of 17.5; ua-dashcam 68.7 before and after, P95 124.3 instead of 94.5. The download grows by 4.1 MB. ua-accurate on the tuning trips before the change: 16 / 13 of 63.

### Plates at a steep angle, 2026-12-23
In profiles with the ua-models-v2 OCR, a crop 1.3-2.3 times wider than high that got no text is stretched to 3:1 and read again; the text is kept at 0.95 or higher. One owner photo of this kind is now read (score 1.0), so recall on steep plates is not measured. Risk check on reused data: on 156 such boxes of two-row plates the best stretched score was 0.46. On 21 such dashcam boxes one correct and one text absent from the labels passed 0.95; through ua-dashcam the tuning trips stay at 46 / 6 of 63. Compact plates in ua-accurate stay at 209 / 214; ua-auto gives 18 wrong texts on those 214 two-row frames with and without this step.

### Red transit plates (transit_plates), 2026-12-23
Synthetic validation plates 1444 / 1500, degraded copies 1292 / 1500. One real red photo is read correctly by ua-balanced, ua-accurate, ua-auto and ua-dashcam, but the symbol positions used for training came from this photo, so it is not an independent test. Accuracy on real plates is unknown. With the option on, 240 labeled dashcam frames gave no transit answers and unchanged results.

### Real red plates, first letter T, 2026-12-23 (ua-models-v4)
training/find_red_plates.py streamed the AUTO.RIA Numberplate Dataset 2026-01-13 (CC BY 4.0, ARS Online OU; 18107 train and val photos): 719 labeled boxes with a red, orange or yellow background, 286 readable one-row red transit crops of 141 different plates, 22 unreadable, 2 three-row, 409 others (ads, yellow or painted-over plates). Texts were labeled by eye by the assistant, starting from model output, not checked by the owner. 108 of the 141 plates start with T (T5 AB 1234), which the ua-models-v3 weights cannot output.
Crops from the labeled corners, exact / wrong / no answer of 286: ua-models-v3 49 / 200 / 37; ua-models-v4 (T allowed in the first position, synthetic plates only, best epoch 3 of 3) 254 / 4 / 28. No answers on the other 409.
Whole photos through ua-balanced with ua-models-v4: 200 exact, 12 wrong, 74 without a transit answer or text (18 of them had no box even at score 0.2). No false transit answers elsewhere on these photos.
The archive's plates were not used to train the transit OCR, but two code fixes (yellow is not red, side views are stretched) came from looking at these photos, and the detector was trained on this archive, so whole-photo figures are optimistic. On 240 dashcam frames nothing changed (50 / 4 and 46 / 6).

## Tracker association on dashcam clips, 2026-12-23
python -m benchmarks.dashcam_tracker. 120 development clips of about 2 s, 63 readable plates labeled on the middle frame, cached v7-road readings with OCR >= 0.93, voting_window 7. Development data, no independent check. Old: box overlap only. New: overlap, then equal text, then a near box with similar text.

| fps | min_confirmations | Association | Exact | Wrong | Labeled plates read in the clip | Tracks | Tracks repeating a text | Events |
|-|-|-|-|-|-|-|-|-|
| 15 | 1 | old | 40 | 4 | 48 | 129 | 20 | 175 |
| 15 | 1 | new | 40 | 4 | 48 | 94 | 0 | 141 |
| 5 | 1 | old | 40 | 4 | 49 | 133 | 32 | 151 |
| 5 | 1 | new | 40 | 4 | 49 | 89 | 0 | 109 |
| 5 | 2 | old | 37 | 4 | 42 | 133 | 32 | 51 |
| 5 | 2 | new | 40 | 4 | 46 | 89 | 0 | 61 |

Exact and wrong count the track covering the labeled box. One clip mixes two very different texts in a track with both versions. The repeat count is zero by design, because equal text continues a live track. Association does not reduce wrong texts. Tracker.update on synthetic moving plates, old / new median ms per frame: 0.20 / 0.17 with 2 plates, 0.83 / 0.49 with 5, 6.3 / 2.5 with 15 (fewer broken tracks to compare).

## Unanswered red plates, 2026-12-23
Of 74 red plates without an answer on whole photos (ua-balanced, ua-models-v4), 18 had no detector box; most of the others were readable, but the predicted corners cut the plate or took in too much around it.

Now a transit reading below 0.98 is repeated on a crop with a 6% margin and on two views warped from corners found by the red area. A text is accepted only if two of the four readings agree and the best is at least 0.97. Same weights. Plates were split in two by a hash of the text: the rule was chosen on half A and checked once on half B.

| Whole photos, ua-balanced | Before: exact / wrong / none | After |
|-|-|-|
| half A (160 photos, tuning) | 119 / 5 / 36 | 136 / 1 / 23 |
| half B (126 photos, held out from this choice) | 81 / 7 / 38 | 87 / 3 / 36 |
| all 286 | 200 / 12 / 74 | 223 / 4 / 59 |

No transit answers on the 433 other boxes or elsewhere on these photos, before and after. On 360 dashcam frames all texts are identical and there are no transit answers. Time per photo, 2 threads, two processes in parallel: median 135 and 120 ms (noise), P95 323 and 452 ms. Labels were made by eye by the assistant. Half B is not a new dataset: earlier code fixes used photos from both halves, and the detector was trained on this archive.

## ua-models-v4 on the AUTO.RIA transit test split, 2026-12-24
autoriaNumberplateOcrUa-transit-2024-04-04.zip (CC BY 4.0, Copyright 2024 ARS Online OU), test split: 2074 real one-row crops, 2030 texts, labels by RIA. New to the project: the reader was trained on composed plates only. Exact / wrong: any confidence 1877 (90.5%) / 196; >= 0.95 1815 (87.5%) / 50; >= 0.98 1710 (82.4%) / 13. The red background check rejects 359 of 2074 (dark, pale or blue-tinted photos), so check plus >= 0.95 gives 1538 (74.2%) / 40. Crops only, no detection. From now on this split is for final checks only: tune on val.

## Transit reader trained on real plates, 2026-12-24 (published as ua-models-v5)
local/transit-v5: fine-tuned from local/transit-v2 on 25092 real plates of the RIA UA-transit train split plus composed ones, epoch 7 of 8 chosen on real val. Texts found in val, test or our labeled photos were removed (928 plates). The red background check is now loose for detected plates (share 0.25, gap 8, part 0.08), strict as before for weak boxes. It was chosen on val and 36098 ordinary RIA training crops: about 98.7% of red and 2.2% of ordinary plates pass.

RIA transit test split, 2074 crops, one run after all choices, exact / wrong at confidence >= 0.95:

| Reader | no color check | strict check | loose check |
|-|-|-|-|
| ua-models-v4 | 1815 / 50 | 1538 / 40 (as in 0.3.0) | 1778 / 49 |
| ua-models-v5 | 1999 / 13 | 1672 / 10 | 1956 / 13 (94.3%) |

Val, 2066 crops, >= 0.95, no color check: v4 1779 / 60, v5 1986 / 17. Ordinary plates answered at >= 0.95: 0 of 984 reddish and 0 of 600 random other ones, both readers.
Whole photos (286 red plates, seen in earlier work, not independent): v4 with corner retries 223 / 4 / 59 exact / wrong / none; v5 strict 251 / 2 / 33; v5 loose 254 / 2 / 30. Nine transit answers differ from or lack a label; viewed by eye, all are on red plates: 2 wrong ones already counted, 7 unlabeled or marked unreadable, text not verified. 360 dashcam frames: no transit answers, texts equal with both checks. Time per photo, two processes: median 145 and 135 ms, P95 499 and 443 ms (noise).

## Detector fine-tuned on the 2026-06-04 archive, 2026-12-25 (local, rejected)
Same 154k-parameter network. "Last" is epoch 16, "mean" is the average of parent and last weights. PyTorch, IoU 0.5, labels found.
Thresholds are set per model so that every column has the same number of extra boxes. Threshold and model comparison used these same splits, so they are not an independent test.

| Split | Extra boxes | Current | Last | Mean |
|---|---:|---:|---:|---:|
| old val, 1501 labels | 78 | 1166 | 1004 | 1095 |
| old val | 157 | 1291 | 1196 | 1275 |
| old val | 314 | 1370 | 1348 | 1371 |
| new val, 491 labels | 27 | 234 | 198 | 203 |
| new val | 54 | 289 | 289 | 297 |
| new val | 108 | 315 | 330 | 330 |

At the working threshold 0.4 on old val: 1290 found / 157 extra (current), 1337 / 296 (last), 1333 / 219 (mean). Best F1: 0.8766, 0.8580, 0.8732.

## Larger detector (size m, 1127k parameters), 2026-12-25 (local, not published)
Trained by the owner with train_detector_large.cmd on the CC BY 4.0 archive only; epoch 26 of 26 was best, so longer training might still help a little. Labels found at equal extra boxes, current to new: val 1291 to 1327 of 1501 (157 extra; val chose the epoch), frames of the 2026-06-04 archive 289 to 321 of 491 (54 extra; not used for training or selection). Mean corner error on 412 val plates found by both: 0.066 to 0.056.

Inside the library, only the detector swapped, old to new. All sets except the 2026-06-04 frames were used before, so they are not independent; red-plate photos also belong to the detector training archive. Exact / wrong texts:

| Set | ua-balanced | ua-dashcam | ua-accurate |
|---|---|---|---|
| dashcam tuning trips, 63 readable | 23 / 4 to 26 / 5 | 46 / 6 to 47 / 5 | 26 / 4 to 27 / 5 |
| dashcam later trips, 69 readable | 27 / 2 to 30 / 3 | 50 / 4 to 50 / 3 | 31 / 2 to 31 / 4, unmatched 0 to 5 |
| one-line photos, 29 (exact only) | 22 to 23 | - | 23 to 24 |
| compact plates, 214 (exact only) | - | - | 209 to 203 |
| red plates, 286, transit on | 254 / 2 to 263 / 3 | - | - |
| WOG, boxes found of 157 / all boxes | 101 / 101 to 124 / 125 | - | 106 / 106 to 130 / 132 |

The compact losses are mostly one wrong character with corners moved by a few pixels; that OCR chain was tuned with the old detector on this very set. ua-dashcam gains nothing and gets about twice as slow. Proposal: new detector for ua-balanced and ua-auto only. ua-auto on UA-1995 whole photos is not measured yet.
Speed of ua-balanced on 50 dashcam frames, 3 passes, interleaved, 2 threads, other programs loading the CPU (78%): full reading median / P95 23.5 / 104.6 to 51.5 / 122.7 ms, detection 20.2 / 43.6 to 45.8 / 88.3 ms. Model file 0.6 to 4.5 MB.

ua-auto, same swap: dashcam tuning trips 23 / 4 to 26 / 6, later trips 27 / 4 to 30 / 5, one-line photos 22 to 23 of 29. Its 10 UA-1995 validation photos show almost square two-row plates, which the reader does not support: nothing is returned with either detector (9 of 10 boxes found by both). python -m benchmarks.detector_swap repeats these tables (red plates and the 2026-06-04 frames were measured with local scripts). Published as ua-models-v6; ua-balanced and ua-auto switched.

### Two-row UA-1995 plates, 2026-12-26

New reader for five digits above two letters. Both rows are laid out as one row for the UA-1995 network, once for car plates (flag at the lower left) and once for tractor and trailer plates (cut corners, centered letters), nine shifted views each. No answer if a symbol is below 0.7, fewer than 3/4 of the views agree, or the two layouts give different texts. Limits chosen on validation crops.

Data: AUTO.RIA Numberplate Options Dataset 2024-05-11, CC BY 4.0. Training: 654 car crops (495 texts) and 471 tractor crops, plus one-row UA-1995 crops; validation plates of other types as examples without an answer. Texts of val, test and of the photos below marked as unseen are not trained on. The archive files tractor plates under class su.

python -m benchmarks.square1995 local/square1995-v3/square1995.json

| Set | Exact | Wrong | No answer | Total |
|---|---:|---:|---:|---:|
| car plates, test crops | 95 | 1 | 19 | 115 |
| tractor plates, test crops | 48 | 1 | 10 | 59 |
| other two-row plates, test crops, answers given | - | 1 | 1015 | 1016 |
| unseen plates cut from photos by the library | 38 | 1 | 15 | 54 |

Whole photos, python -m benchmarks.square1995 --frames PROFILE, exact / wrong without and with the reader:

| Set | ua-auto | ua-1995 |
|---|---|---|
| unseen two-row 1995 plates, 57 | 0 / 0 to 37 / 1 | 0 / 0 to 34 / 1 |
| dashcam, 132 readable | 55 / 10 to 55 / 10 | - |
| one-line photos, 29 | 23 / 0 to 24 / 0 | - |
| modern compact plates, 214 | 0 / 22 to 0 / 22 | - |

Limits: the test crops were looked at for three weight versions during development, and the tractor layout was found on the same photos, so these are not fully independent figures. The photos come from the same site as the training data. Plates with a T before the letters are not supported. Speed was measured only with several programs running, so no figure is given; the reader runs only on nearly square crops. The 22 wrong answers of ua-auto on modern compact plates are older than this change; ua-accurate is the profile for them.

### Weak one-row UA-1995 texts, 2026-12-27

All 22 wrong ua-auto answers on modern compact plates came from the one-row UA-1995 reader on crops with width at most 2.3 heights, confidence 0.70 to 0.80. Texts of this reader now need 0.95 on such crops (the limit already used for plates seen at a steep angle) and 0.9 on wide ones. Two-row 1995 readings have their own checks. Other readers keep the ordinary threshold.

| Set, ua-auto, exact / wrong | Before | After |
|---|---:|---:|
| photos, modern compact, 214 | 0 / 22 | 0 / 0 |
| photos, two-row 1995, 57 | 37 / 1 | 37 / 1 |
| photos, one-line, 29 | 24 / 1 | 24 / 1 |
| dashcam, 132 | 55 / 10 | 55 / 9 |
| Options Dataset, two-row plates of other types, val crops, 1058 | 32 / 147 | 32 / 2 |
| the same, test crops, 1069 | 25 / 125 | 25 / 2 |

Answers on dashcam boxes without a label fell from 5 to 2. The archive stretches part of its two-row crops to 4.6:1; that is where the 0.9 limit matters, so the gain on real photos is mostly from the 0.95 one.

Cost on one-row UA-1995 test crops: of 1150 correct texts none scored below 0.9; 12 of 12 naturally square crops are still read; squeezed to 1.5 to 2.2 heights 1 of 856 correct answers is lost. Shrunk to 100, 70 and 50 pixels with blur and noise: 6 of 984 correct and 87 of 224 wrong answers are below 0.9. Squeezed and shrunk crops are artificial.

Limits: the 0.9 limit was set after looking at the scores of these crops, and the photo sets were used before, so this is not an independent test.

### Dashcam errors by type and the weakest symbol, 2026-12-27

The 132 labeled readable dashcam plates (used many times before). ua-dashcam: 95 plates read correctly, 10 wrong, 21 found but without an answer, 6 not found. ua-auto: 55, 9, 2 and 66; it does not search the road part of the frame in tiles, so ua-dashcam is the profile for such video.

Of the 10 wrong ua-dashcam answers 4 look like typing errors in the labels: the plate is clear on the enlarged frame and matches the answer. A fifth label is doubtful, H or M. The labels are not changed until the owner confirms, and all figures here use the old ones. The other 5: a foreign plate with a letter D, and four small or pale plates (58 to 64 pixels wide, one 48) with one wrong symbol.

A text whose weakest symbol is below 0.5 is now not returned by the profiles with the road reader:

| Answers on boxes with a label, exact / wrong | Before | After |
|---|---:|---:|
| ua-auto, dashcam | 55 / 9 | 55 / 7 |
| ua-balanced, dashcam | 55 / 8 | 55 / 5 |
| ua-dashcam, dashcam | 96 / 10 | 96 / 10 |
| ua-auto, one-line photos | 24 / 1 | 24 / 1 |
| ua-balanced, one-line photos | 23 / 1 | 23 / 1 |

Modern validation crops, share with a weakest symbol below 0.5: clean crops 0 of 943 correct and 4 of 14 wrong; shrunk to 100 pixels 2 of 940 and 4 of 13; to 60 pixels 10 of 848 and 22 of 73. The shrunk crops are artificial. The limit 0.5 was not tuned.

### Dashcam labels corrected, 2026-12-27

The owner checked the five doubtful labels: in four the label was a typing error and the answer was right; they are corrected. The fifth (H or M) is hard to tell even by eye, its label stays and counts as an error. Same 132 plates, same code and weights; only the labels changed, so this is not an accuracy gain. Only labels that disagreed with ua-dashcam were rechecked, which favors PlateFox; typing errors that match no answer may remain. Older sections keep the figures with the old labels.

| Profile, 132 readable plates | Correct | Wrong | Found, no answer | Not found |
|---|---:|---:|---:|---:|
| ua-dashcam | 99 | 6 | 21 | 6 |
| ua-auto | 57 | 5 | 4 | 66 |
| ua-balanced | 57 | 3 | 6 | 66 |

### Plates found by ua-dashcam but left without an answer, 2026-12-29

132 readable plates, corrected labels, development data used many times. 27 get no counted answer: 21 found, 6 not found. One of the 6 is in fact read correctly, but its label box is shifted (IoU just under 0.5), so it is not counted; the figures above keep it as lost. Of the 21, 11 have a text below the 0.98 limit (2 right, 9 wrong) and 10 have a weak box without a usable text, so lowering the limit would add more errors than plates. By eye the 10 are small or blurred plates, glare or shadow over the letters, a plate cut by the frame edge, a two-row plate, a private inscription and a foreign or other format. One is large and clear to the eye, with lamps shining above it; contrast stretching reads it.

Rereading these boxes from 13 crops (corners with 0 to 10% margins, plain boxes, wider boxes, contrast stretching), about 100 combinations of crops, votes and limits, right / wrong / on unreadable or unlabeled plates over both trip sets: at 0.99 no voting rule gave more than 1 / 0 / 2; contrast stretching at 0.99 gave 2 / 0 / 2. Two plates of 132, picked among many rules, are within chance. Nothing adopted, the code is unchanged. Single frames are close to their limit with these weights; the next steps are several frames of one drive or new training data.

### Polish profile pl, 2026-12-29

Reader trained by training/train_pl.py for 14 epochs on 2220 Polish crops and 63453 crops of other countries; epoch 13 chosen on Polish validation plates. Crops of the AUTO.RIA OCR EU dataset, one row, rectified by the dataset authors, so this is reading only, without plate search. Profile rule: mean confidence 0.9 and a known Polish or Ukrainian format.

| Set | Plates | Reader alone, exact | Profile correct | Wrong | No answer |
|---|---:|---:|---:|---:|---:|
| Official validation | 76 | 74 | 72 | 0 | 4 |
| Official test, not used for choices | 102 | 95 | 90 | 2 | 10 |

The test set is small: 90 of 102 is 88%, 95% interval about 80 to 93%. The first test run, with training code, gave 94; the library also corrects perspective, which gives 95. The format rule rejects old and unusual plates: 1489 of 1531 Polish training texts fit it.

Country is guessed from the format only. On validation crops of other countries the profile called 65 of 75 Danish, 62 of 64 Norwegian and 42 of 80 Slovenian plates Polish. Use it where Polish and Ukrainian plates are expected.

Ukrainian control, 240 dashcam frames used before: 47 answers, all marked UA, 39 equal to the label; the other 8 are wrong or on unlabeled plates. For Ukrainian plates use a ua- profile. Before the last fix one answer was a Ukrainian plate whose last letter was cut by the box, so it looked Polish. Such texts are now read again with margins; the fix was made on this set.

Krakow video, three fragments of 15 to 20 s at 5 frames per second, checked by eye: 3 Polish and 2 Ukrainian plates read, plus one text from a single frame too blurred to check. Signs and plates cut by the frame edge gave no answer. No recall is claimed: the video has no labels.

### Joining frames of one drive with ua-dashcam, 2026-12-29

Cached OCR readings of 120 clips of about 2 s, development trips, 63 readable plates on the labeled frames, tracks of platefox.tracker. Readings predate the weak box and margin steps, so only the differences matter. Baseline: two equal readings of at least 0.98 in a track, as read_video does.

| Rule | Correct / wrong / on unreadable, 5 fps | Same, 15 fps |
|---|---:|---:|
| Baseline | 46 / 2 / 0 | 49 / 2 / 0 |
| Best rules that also accept repeated readings below 0.98 (216 tried) | 48 / 3 / 2 | 50 / 2 / 2 |
| Best rules that join symbols over frames (16 tried) | 46 / 2 / 0 | 49 / 2 / 0 |

Nothing adopted: weaker readings add as many false answers as plates. Reading more frames per second gave 3 more plates at about three times the work, within chance on 63 plates. Of the 17 plates lost at 5 fps, 5 have no reading on the labeled frame, 10 are unsure and 2 wrong; in most unsure and wrong tracks the right text appears in at most two frames.

### Faster video files, 2026-12-29
i3-8145U (2 cores), Windows, 2 intra-op threads, other programs running, so times vary by 10 to 20 percent. Runs of the variants were interleaved.
Profile, 40 dashcam photos 1080p: the detector takes 66% of ua-dashcam time (5 inputs per frame), 79% of ua-balanced, 54% of ua-auto. In iter_video of a 1440p60 VP9 file about a third of the time was decoding, one after the other with recognition.
Krakow video, profile pl, 272 to 280 s, 40 frames, 35 readings, two runs each:
|version|time, s|CPU time, s|
|-|-|-|
|0.5.2|13.7, 14.5|25.6, 25.5|
|decoding ahead in a thread|10.4, 12.6|22.5, 23.5|
|the same, network threads do not spin|9.0, 9.7|17.5, 17.0|

Texts, boxes and confidences are equal in all runs. H.264 1080p30 with ua-dashcam, only decoding ahead: 12.8, 11.1 to 11.1, 9.5 s (no plates in that clip, so it says nothing about answers).
Photos without spinning, 24 dashcam frames, 3 rounds: equal answers, CPU time per frame 252 to 148 ms (ua-dashcam), 98 to 58 (ua-balanced), 205 to 95 (ua-auto); the best time per frame is unchanged. With one thread, the default, there are no idle workers, so only decoding ahead helps.
Tried and not adopted: FFmpeg automatic threads (no clear gain here), feeding dashcam tiles one by one (within noise), skipping UA-1995 rereads where the modern text wins against any 1995 text (equal answers on 120 frames and 895 crops, but ua-auto P95 only 436 to 431 ms).

### Faster ua-auto on hard frames, 2026-12-29
On the slowest 15% of 120 dashcam photos the two OCR networks took about half of the time, split about evenly: repeated views of the UA-1995 reader (over 100 per crop) and the modern one, whose five views were computed twice.
Rule: no UA-1995 rereads if the modern text has a mean confidence of at least 0.9 and the prefix margin prefers it. Simulated on stored readings, final answers changed / rereads skipped:
|crops|rule|no rereads at all|
|-|-|-|
|979 UA-1995 validation|0 / 1 of 83|40 (37 correct fewer)|
|1000 modern validation|0 / 538 of 549|1|
|167 dashcam crops|0 / 80 of 132|5|

Limits 0.8 and 0.95 gave the same answers, 0.7 lost two UA-1995 plates. The modern reader also no longer computes its five views twice; this cannot change a text.
Before / after in the full pipeline, 2 threads, i3-8145U, one after the other, ms:
|set|mean|median|P95|
|-|-|-|-|
|120 dashcam photos|38.8 / 30.5|24.4 / 24.6|139 / 73|
|120 other dashcam photos|46.8 / 38.0|26.9 / 27.8|135 / 96|
|615 UA-1995 test crops, OCR only|34.4 / 26.2|31.0 / 23.3|56 / 47|

Texts, boxes and confidences are equal on all of these, on 686 modern test crops and on the 214 photos of two-row plates. The dashcam photos were also used to look at the rule; the test crops were not, but they are reused data. Crops where the modern reader is unsure are as slow as before.

### CPU threads, 2026-12-30
i3-8145U (2 cores, 4 logical), 24 dashcam photos, two rounds in opposite order, best time per photo, mean / P95 ms:
|profile|1 thread|2|4|
|-|-|-|-|
|ua-dashcam|172 / 262|107 / 150|78 / 110|
|ua-balanced|68 / 145|48 / 112|38 / 83|
|ua-auto|98 / 289|84 / 214|61 / 147|

Krakow video, profile pl, 5 s, two runs: 1 thread 8.7 s (the first run, 22.4 s, was also reading the file from a cold disk cache), 2 threads 6.8 and 7.1 s, 4 threads 9.8 and 9.4 s: decoding needs a core too. Texts, boxes and confidences are equal for every thread count. The command now defaults to 2; the library stays at 1, since several readers may run side by side.

### Three tiles instead of four in ua-dashcam, 2027-01-01
i3-8145U, 2 threads. On 40 dashcam photos the detector took 70% of the time (5 passes per 1080p frame), OCR 15%. 240 photos of the tuning and later trips (used many times), variants in rotating order on every photo:
|tiles|exact / wrong of 132|mean / median / P95 ms|
|-|-|-|
|4, step 400|100 / 6|117.7 / 82.0 / 298.6|
|3, step 600|100 / 7|100.0 / 67.7 / 253.2|

Six photos have other texts. The overlap falls from 320 to 120 pixels, so 60 labeled plates were moved and scaled to 90, 130, 180 and 260 pixels (240 views per row; 1 thread):
|position|4 tiles, exact / wrong|3 tiles|
|-|-|-|
|random|188 / 9|189 / 9|
|center of the new overlap, the worst place|190 / 9|188 / 12|

Used only with the default tile_size of ua-dashcam. Tried and not adopted: turning the frame grey once before the five resizes (117.7 to 116.0 ms, within noise, and a few other texts).

### Detector input in the shape of the frame, 2027-01-01
A 16:9 frame fills only 56% of the 512x512 detector input. The networks are fully convolutional, so the same weights run on other sizes; only the declared input shape is replaced when the model is loaded. ua-balanced, 240 dashcam photos 1080p of one camera (used many times), 1 thread, two processes:
|input|exact / wrong of 132|mean ms, tuning / later trips|
|-|-|-|
|512x512, before|58 / 3|78.8 / 81.4|
|512x288|50 / 3|48.3 / 50.5|
|512x352|57 / 3|59.6 / 59.6|
|576x352, adopted|67 / 4|68.4 / 72.3|
|640x384|70 / 10|75.2 / 86.3|
|640x640|72 / 9|119.9 / 126.9|

Final code alone on the idle PC, 2 threads, mean / median / P95 ms: ua-balanced 32.6 / 28.1 / 55.1 to 28.3 / 22.6 / 59.7, ua-auto 46.3 / 32.6 / 116.5 to 43.9 / 26.2 / 124.3. The slowest photos do not get faster: more plates are found and read.

The gain is on both halves: 28 to 33 and 30 to 34. Fifteen plates were gained and six lost. Without a margin above the frame the detector loses plates. ua-auto on the same photos: 58 / 5 to 67 / 5.
Another camera, 150 frames of the Krakow video, profile pl, no labels: 76 to 84 boxes, 37 to 36 answers. So more plates are found there, but not more are read; pl keeps the square.
4:3 photos gain nothing (ua-auto, 57 photos with UA-1995 plates: 37 / 1 to 34 / 0; 29 one-line photos: 24 to 24), so the new input is used only where it saves at least a fifth of the pixels. ua-dashcam with 512x288 for the whole-frame pass: equal answers, 7% faster, not adopted yet.

### Wide detector input in the other profiles, 2027-01-01
The size found for ua-balanced (576), not tuned again; ua-dashcam keeps its scale (512, 512x320 for a 16:9 picture). The same 240 dashcam photos and 132 plates of one camera, used many times, 1 thread, two processes in parallel, square to wide:
|profile|exact|wrong|gained / lost|mean ms|
|-|-|-|-|-|
|ua-accurate|58 to 65|3 to 4|15 / 8|296 to 283|
|ua-nano|28 to 35|26 to 25|12 / 5|27.0 to 22.0|
|ua-dashcam, 1080p|100 to 100|7 to 7|0 / 0|143 to 138|
|ua-dashcam, photos reduced to 720p|75 to 77|5 to 4|5 / 3|85 to 65|

ua-accurate on the 31 wide photos of compact plates: 31 to 31; answers that match no label on dashcam photos 4 to 5. ua-1995 is not changed: there are no wide photos of such plates to measure. The gain is not checked on another camera.

### Static INT8 of the large detector and the road OCR, 2027-01-02
i3-8145U (AVX2, no VNNI), ORT 1.32. Share of the time on 40 dashcam frames, 2 threads, detector / OCR / the rest: ua-balanced 70 / 18 / 12%, ua-auto 53 / 29 / 17%, ua-dashcam 66 / 15 / 20%, ua-nano 79 / 3 / 18%, ua-accurate 39 / 9 / 52%.
python -m training.quantize_large detector, then road. QDQ, per channel, 7-bit weights, calibrated on train only. Small networks (detector-v1, modern-v1) are slower in INT8 and stay FP32.
Variants of the large detector, 2162 v2 validation frames, 1501 boxes, and 576x352 latency with 1 thread, ms (FP32 in the same run 19.9 to 21.1):
|variant|found|extra boxes|ms|
|-|-|-|-|
|FP32|1329|156|19.9-21.1|
|Conv only|not measured|not measured|20.3|
|everything|0|0|16.9|
|FP32 box decoding|1309|129|17.0|
|and FP32 output Conv|1319|136|16.9-17.3|
|and percentile 99.99|1318|138|not measured|
|and moving average ranges|1326|151|17.1|
|and first three Conv in FP32, chosen|1329|157|15.1|

Road OCR, 1914 validation rows, one view: 1890 to 1889 exact, night copies 1832 to 1829; batch of 16, 1 thread 22.7 to 18.0 ms.
Whole profiles, both networks swapped, 1 thread, two processes in parallel, FP32 to INT8 (the dashcam set is one camera, 132 plates, used many times):
|profile, photos|exact|wrong|gained / lost|mean ms|P95 ms|
|-|-|-|-|-|-|
|ua-balanced, 240 dashcam|67 to 67|4 to 6|1 / 1|38.6 to 29.7|74.8 to 53.6|
|ua-auto, 240 dashcam|67 to 67|5 to 7|1 / 1|49.0 to 38.2|148.6 to 102.1|
|ua-balanced, 29 one-line|23 to 22|0 to 0|0 / 1|58.5 to 43.9|92.0 to 69.0|
|ua-auto, 29 one-line|24 to 23|0 to 0|1 / 2|49.4 to 39.0|91.4 to 81.7|
|ua-dashcam, 240 dashcam, road OCR only|100 to 101|7 to 6|1 / 0|89.7 to 85.6|168.4 to 148.9|

The detector variant was chosen on validation, but an earlier one (FP32 output Conv, 67 to 63) had already been seen on the dashcam set. Files: 4.53 to 1.29 MB and 4.78 to 1.25 MB. Not measured: ARM, macOS, CPUs with VNNI, memory, WOG. In the library as the option int8, off by default.

GitHub hosted runners, PR #42, platefox benchmark --model ua-auto, 2 threads, blank 1080p frame (detector only, no reading), 60 runs, four values per variant from two jobs, median ms:
|system|FP32|INT8|
|-|-|-|
|Ubuntu ARM64|24.5-25.1|10.5-11.1|
|macOS Apple Silicon|18.7-28.3|7.5-12.2|
|Ubuntu x64|6.8-7.0|4.5-4.6|
|Windows x64|12.0-12.4|8.8-9.3|
|macOS Intel|26.3-32.2|14.9-21.1|

macOS runners are noisy. Accuracy was not measured on these systems.

### Static INT8 of the small detector, 2027-01-02
python -m training.quantize_large small. Full INT8 was slower than FP32; with the first Conv layers in FP32 it is faster. i3-8145U, other programs running, variants in random order, median ms, FP32 and then 1 to 5 first Conv in FP32:
|input, threads|FP32|1|2, chosen|3|4|5|
|-|-|-|-|-|-|-|
|576x352, 1|9.64|8.34|8.05|7.99|8.24|8.20|
|three 512x512, 1|38.6|32.3|31.3|31.5|31.9|33.4|
|576x352, 2|6.37|6.11|5.97|5.89|5.98|5.91|
|three 512x512, 2|26.2|22.8|23.0|21.3|22.6|22.6|

2162 v2 validation frames, 1501 boxes, found / extra: FP32 1290 / 157, two Conv 1285 / 152, three 1284 / 149, four 1283 / 154. Chosen on validation, then one run of whole profiles, 1 thread, two processes in parallel, 240 dashcam photos of one camera, 132 plates, used many times:
|profile, INT8 parts|exact|wrong|gained / lost|mean ms|
|-|-|-|-|-|
|ua-dashcam, small detector and road OCR|100 to 100|7 to 6|1 / 1|112.7 to 97.5|
|ua-nano, small detector|35 to 37|25 to 25|3 / 1|17.2 to 15.1|
|ua-accurate, small detector and road OCR|65 to 68|4 to 6|6 / 3|223.8 to 201.0|

ua-nano on 29 one-line photos: 21 to 21, 23.4 to 21.1 ms. ua-accurate on 214 compact plates: 209 to 205 exact, 4 to 8 wrong (1 gained, 5 lost), 125.9 to 108.6 ms, so INT8 is not for ua-accurate. ua-1995 is not measured. In the library as the option int8 for ua-dashcam and ua-nano.

GitHub hosted runners, PR #44, platefox benchmark --model ua-dashcam, 2 threads, blank 1080p frame (plate search only, no reading), 40 runs, four values per variant from two jobs, median ms:
|system|FP32|INT8|
|-|-|-|
|Ubuntu ARM64|57.6-58.3|25.8-26.3|
|macOS Apple Silicon|41.1-66.3|19.9-33.6|
|Ubuntu x64|11.3-14.5|9.8-12.2|
|Windows x64|14.4-20.1|11.9-18.1|
|macOS Intel|47.5-66.1|30.6-52.4|

macOS runners are noisy. Accuracy was not measured on these systems.

### Table and histogram for 8-bit crops in ua-accurate, 2027-01-02
Profile before the change, 1 thread: networks 47 to 49% of the time, fields.py 26% on dashcam photos, np.percentile 9% on compact plates. Crops are 8-bit, so the brightness formula is computed for 256 values and applied with cv2.LUT, and percentiles come from a histogram.
Answers, scores, boxes and alternatives are equal on all 483 photos (240 dashcam, 214 compact, 29 one-line). Old and new code in turn in one process, 1 network thread, mean ms per photo:
|photos|wall|CPU|
|-|-|-|
|60 dashcam|214.4 to 199.5|303.9 to 276.0|
|72 compact|132.4 to 121.1|194.7 to 179.7|

## New dashcam trips, 2027-01-02

160 frames from 32 trips never used before, same camera as the earlier sets: half night, half picked at random and half where a tiled search suspected a plate. 163 labeled plates, 74 readable, 65 different. The comparison script (`benchmarks/dashcam_judge.py`) was fixed before the labels existed and was run once. Nine label typos were corrected from the images before any profile was run; with the labels as first typed, ua-dashcam gets 50 instead of 55 and ua-accurate 33 instead of 37.

Cells are exact / wrong answers out of 74 readable plates, and mean time per frame on an i3-8145U with one thread.

| Profile | Square input | Wide input | Wide, INT8 |
|---|---|---|---|
| ua-dashcam | 55 / 2, 190 ms | 55 / 2, 176 ms | 56 / 2, 160 ms |
| ua-auto | 30 / 1, 67 ms | 37 / 1, 60 ms | 36 / 2, 53 ms |
| ua-balanced | 30 / 1, 79 ms | 37 / 1, 67 ms | 36 / 2, 51 ms |
| ua-accurate | 30 / 0, 318 ms | 37 / 6, 290 ms | not offered |
| ua-nano | 12 / 11, 24 ms | 26 / 18, 20 ms | 23 / 14, 17 ms |

- Square to wide, plates gained / lost (exact sign test): ua-auto and ua-balanced 9 / 2 (p = 0.065), ua-accurate 8 / 1 (0.039), ua-nano 14 / 0 (below 0.001), ua-dashcam 0 / 0. No correction for several comparisons; ua-auto and ua-balanced share networks and are not independent.
- Wide to INT8: at most 3 plates either way, no significant difference. A set of this size cannot exclude a small loss.
- ua-accurate gives more wrong answers with the wide input: 6 against 0, five of them with one wrong symbol, combined detection and reading confidence 0.37-0.52.
- ua-dashcam stays silent on 17 readable plates; on 13 of them the detector had found the plate.
- One camera and one region. The targeted half is easier than random driving frames, so the share of read plates is not an expected rate on the road.

## ua-accurate reading threshold, 2027-01-02

Default recognition_threshold 0.7 to 0.9, chosen on earlier sets only, both values run inside the library. 214 compact plates: 209 exact both, wrong 4 to 3. 240 dashcam frames: 65 exact both, wrong 4 to 2, readings of unreadable plates 3 to 2. 29 one-line photos: 23 exact, 2 wrong, no change. Then confirmed once on the new trips (74 readable plates): 37 exact both, wrong 6 to 5, time unchanged. On the earlier dashcam sets 7 of 10 wrong readings have reading confidence above 0.95 and a threshold cannot remove them. The ua-accurate row of the table above was measured at 0.7.
