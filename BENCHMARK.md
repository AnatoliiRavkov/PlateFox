# Windows CPU measurements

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
