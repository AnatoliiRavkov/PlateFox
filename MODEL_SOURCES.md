# Model and data register

## Shipped weights

Original MIT code and fitted weights. No third-party checkpoint or training image was incorporated.
The generator draws approximate Ukrainian layouts with the embedded default font from [Pillow](https://pillow.readthedocs.io/en/stable/reference/ImageFont.html#PIL.ImageFont.load_default) (Aileron on this machine). No font file is redistributed. This is not the registration authority's typeface.

|File|Bytes|Training and interface|
|---|---:|---|
|region.onnx|35,211|2,600 labeled feature vectors, 88 densities and gradients → 96 ReLU → 2 classes. Bright connected components supply boxes.|
|glyph.onnx|649,627|5,088 projected character crops, 14×20 → 512 ReLU → digits and uppercase Latin.|
|corners.onnx|12,490|Optional regression on 1,000 synthetic crops, 32×12 grayscale → eight normalized coordinates.|

The fitting procedure learns output weights using regularized least squares. Softmax values are uncalibrated. Check hashes in [manifests](src/platevision/models). Bundled files are part of the wheel. Downloads go to the user cache.

## Optional research profiles

[Detector registry](https://github.com/ankandrew/open-image-models/blob/main/open_image_models/detection/core/hub.py) and [release](https://github.com/ankandrew/open-image-models/releases/expanded_assets/assets). YOLOv9-t end-to-end, letterboxed NCHW RGB float [0,1], [packed predictions](https://github.com/ankandrew/open-image-models/blob/main/open_image_models/detection/core/yolo_v9/postprocess.py) with batch index, xyxy, class and confidence. No landmarks. [OCR registry](https://github.com/ankandrew/fast-plate-ocr/blob/master/fast_plate_ocr/inference/hub.py) and [assets](https://github.com/ankandrew/fast-plate-ocr/releases/expanded_assets/arg-plates). Compact convolutional transformer, fixed padded slots, the verified v1 alphabet, dimensions and color are pinned in profile_configs. Sizes below are rounded release figures.

|Profile|Detector MB|OCR MB|Total MB|
|---|---|---|---|
|nano|384, 7.41|CCT XS v1 global, 2.02|9.43|
|balanced|512, 7.44|CCT XS v1 global, 2.02|9.46|
|accurate|640, 7.47|CCT S v1 global, 7.27|14.74|

The five binary release assets were verified first in [GitHub Actions](https://github.com/AnatoliiRavkov/PlateFox/actions/runs/48959236593) and downloaded independently on Windows. Alpha 2 pins those digests before inference. These hashes establish file identity only. Review the license for the exact file before downloading. [Open Image Models](https://github.com/ankandrew/open-image-models/blob/main/LICENSE), [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr/blob/master/LICENSE) and [fast-alpr](https://github.com/ankandrew/fast-alpr/blob/master/LICENSE) use MIT code licenses. We have not established the full chain of rights to checkpoints, base weights or training data. They are excluded from distributions. Fast-ALPR provides a useful reference for interchangeable detection and OCR stages.

## Alternatives

* [Nomeroff Net](https://github.com/ria-com/nomeroff-net) uses YOLOv8 localization and pose, categorization, normalization and regional OCR. [GPLv3 repository](https://github.com/ria-com/nomeroff-net/blob/master/LICENSE). Its specialized UA training sets and handling of layout make it an important baseline. No code imported.
* [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo) uses Apache-2.0 for the project. [license-plate-recognition-barrier-0001](https://docs.openvino.ai/2023.3/omz_models_model_license_plate_recognition_barrier_0001.html) targets Chinese plates. No assumption about rights to individual IR files.
* [Keras YOLO set](https://github.com/david8862/keras-YOLOv3-model-set) offers tiny detection architectures and conversion examples. No vetted UA weights or verified license chain selected.
* [CRNN](https://arxiv.org/abs/1507.05717) with CTC handles variable length without explicit segmentation. [SVTR](https://arxiv.org/abs/2205.00159) models spatial text features. Both need task-specific weights and benchmarks. Compact CNN classifiers are easy to run but sensitive to touching glyphs. Fixed slots avoid recurrent inference but cap string length. Joint corner prediction remains preferable to a third network once labeled photos are available.

## Dataset review

* [AUTO.RIA](https://github.com/ria-com/nomeroff-net#datasets) lists segment, category and OCR archives including [UA](https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-2021-08-25.zip) and [UA 1995](https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-1995-2021-09-03.zip). Priority candidate pending provenance, split and usage review. No automatic consent.
* [CCPD](https://github.com/detectRecog/CCPD) includes Chinese plates with encoded corners. [MIT repository](https://github.com/detectRecog/CCPD/blob/master/LICENSE). Confirm image archive terms separately. Useful for geometry transfer only.
* [UFPR-ALPR](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/license-agreement/) covers Brazil. Academic, noncommercial access conditions exclude routine commercial training.
* [AOLP](https://doi.org/10.1109/TITS.2012.2207071) concerns Taiwan. No confirmed redistribution license here.

Two public reference JPEGs from Nomeroff Net were fetched for integration testing only. Neither images nor external weights are included. All synthetic examples are test inputs and do not establish geographic accuracy.


## UA road evaluation and calibration

[Nomeroff Net example data](https://github.com/ria-com/nomeroff-net/tree/0a9626d60d1c8c284a004d81a94a1855266e1f01/data/examples)
provides the single-line and multiline benchmark photos and accuracy JSON.
See benchmarks/ua_samples.json for input SHA256 pins. Use locally only.
Independent redistribution rights for the photos and labels are unverified.
Two earlier road smoke photos with brightness factors 1, 0.65 and 1.2
calibrate static U8/S8 Conv QDQ. The evaluator excludes calibration hashes
and labels, removing 18.jpeg. Shared cameras, sequences and overlap with
third-party model training cannot be ruled out. Neither the photos nor
derived weights are distributed. Conversion does not grant new rights.


## Ukrainian lower pair

ua_letters.onnx is an original MIT model trained locally with 6,336 generated
glyphs. No photos used for fitting. 280 pixel features, 512 random ReLU
units and ridge regression, 33 uppercase letters. Fonts are SIL OFL 1.1
and are not bundled. Download the upright variable TTFs from
[Oswald](https://github.com/google/fonts/tree/main/ofl/oswald),
[Roboto](https://github.com/google/fonts/tree/main/ofl/roboto) and
[IBM Plex Sans](https://github.com/google/fonts/tree/main/ofl/ibmplexsans)
into local/fonts as oswald.ttf, roboto.ttf and ibmplexsans.ttf.
Run `python -m training.train_cyrillic` to check the pinned hashes, fit
in local/ua_model and test the exported model on the third font only.


## Additional fixtures

[Motorcycle photographs](https://github.com/ria-com/nomeroff-net/tree/0a9626d60d1c8c284a004d81a94a1855266e1f01/blog/images/2lines-detection/src)
and [plate illustrations](https://github.com/ria-com/nomeroff-net/tree/0a9626d60d1c8c284a004d81a94a1855266e1f01/data/dataset/OptionsDetector/numberplate_options_example/test/img)
are downloaded only on request. SHA256 pins in benchmarks/ua_extra.py.
Photograph references come from filenames. The illustration was read manually.
No redistribution rights assumed. No training uses these files.


## Mixed Ukrainian model

ua_mixed.onnx (663,994 bytes, MIT) is trained locally on 12,384 synthetic
glyphs using the same pipeline plus [Noto Sans](https://github.com/google/fonts/tree/main/ofl/notosans).
Save NotoSans[wdth,wght].ttf as local/fonts/notosans.ttf. For the additional
synthetic test save [PT Sans](https://github.com/google/fonts/tree/main/ofl/ptsans)
PT_Sans-Web-Regular.ttf as local/fonts/ptsans.ttf. Both are OFL 1.1 and
not redistributed. SHA256 checks in training/train_cyrillic.py.
Run `python -m training.train_cyrillic --mixed`. The packaged manifest
records training font hashes, sample count, seed and weight digest.


## Standard Ukrainian OCR

ua_standard.onnx (194,277 bytes, MIT) is an original 280?160?22 dense
classifier trained from scratch with momentum SGD on 10,560 generated
isolated glyphs. No photographs or complete registration strings were used
for weight fitting. Oswald, Roboto and Noto Sans supplied 8,448 samples,
with another 2,112 from OpenCV Hershey Simplex and procedural flat-top
threes. The fonts and their provenance are listed above. Seeds and hashes
are in training/train_ua_standard.py and the packaged manifest.
Run `python -m training.train_ua_standard` with training dependencies and
the pinned fonts in local/fonts. Outputs go to local/standard. The benchmark
uses the packaged copy in src/platevision/models.


## Whole-row Ukrainian CNN

ua_sequence.onnx (384,694 bytes, MIT) was trained locally from scratch on
8,192 unique synthetic strings, seed 18379. No road images used for fitting.
The source renderer uses Oswald, Roboto and Noto Sans (OFL 1.1 as described
above), OpenCV Hershey Simplex and procedural strokes. Training includes
perspective, slant, spacing, Gaussian blur and random spots. Clean plate
interiors are approximations of the field after rectification.

The graph accepts NCHW grayscale ink strength at 128 by 24. A 24 by 24
convolution with stride 16 horizontally shares 160 filters across eight
overlapping fields. ReLU and a pointwise classifier produce 22 logits per
position. Format masking and softmax return N by 8 by 22 probabilities.
There is no recurrent or attention layer. Preprocessing estimates the
bright quadrilateral and tries four spacing patterns and seven shifts.

With the training extra and pinned fonts in local/fonts, run
`python -m training.train_sequence`. The exporter checks the graph and
compares a batch of three to the NumPy forward pass. Weights and manifest
go to local/sequence. The benchmark reads the packaged copy and verifies
the training label digest before checking overlap.

## AUTO.RIA Numberplate OCR UA Dataset (2025-01-10)

[Official ZIP](https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-2025-01-10.zip)
from the [dataset index](https://nomeroff.net.ua/datasets/), 8,138,161,484 bytes.
The embedded license.txt credits ARS Online OU, copyright 2018?2025, and
states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Preserve attribution, source, license link and modification notices.
This finding applies to this archive only.

HTTP 206 range inspection of the ZIP64 directory and CRC-checked sample
entries (license, one test annotation and one test image). Directory tail
from offset 8099178210 SHA256 ba65ef5440ae89a41aabd70b07f195715923f71b14bd843c26eb2bb96bad285a
is not a full-archive hash. Matching filename stems excluding directory
entries give 123266 train, 2302 val, 2453 test and 122 in 2lines.
No unmatched stems. No cross-split deduplication or label quality checks yet.
No data from this archive used for fitting packaged models.


training.autoria_train uses the 2025 CC BY 4.0 archive above. Local outputs retain attribution and are not bundled. Filters standard strings and excludes duplicate labels and file hashes, reserving test then validation first. Camera overlap unknown.
training/train_cnn.py fits a new convolutional reader from scratch using the same filtered AUTO.RIA CC BY 4.0 cache and retained split membership. Local weights only.


training.audit_ua found 113813 eligible train rows with 40003 labels, one reserved and eight not retained. training.extra_views admits up to two additional crops per existing training label only. It checks original file and normalized pixel SHA256s. Same AUTO.RIA attribution and license. 31311 more images for 18205 labels. Camera overlap unknown.


CNN v3 initializes from local/cnn-v2/state.pt using the same filtered and augmented AUTO.RIA cache. No new sources. Local experiment only.


V4 initializes from the local v3 best checkpoint, reuses the same 71305 AUTO.RIA crops and split policy and adds projective and low-resolution augmentation. No additional data.


Single annotated detector fixture from https://github.com/ria-com/nomeroff-net/tree/0a9626d60d1c8c284a004d81a94a1855266e1f01/data/dataset/Detector/autoria_numberplate_dataset_example/test with SHA256 pins in benchmarks/geometry_eval.py. Image and annotation not shipped. Redistribution terms unverified.


## Detector corner annotations

[AUTO.RIA Numberplate Dataset 2026-01-13](https://nomeroff.net.ua/datasets/autoriaNumberplateDataset-2026-01-13.zip), copyright 2018-2025 ARS Online OU. Low-light contribution by Oleksandr Reikin (WOG). Embedded license.txt states CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Directory SHA256 in training/corner_data.py. Range extraction checks CRC and retains 96x48 grayscale crops with transformed VIA four-point labels for numberplate regions. Image and crop hashes excluded across splits. Vehicle/camera independence and overlap with other benchmarks are unknown.


training/detector_data.py uses the same AUTO.RIA 2026-01-13 detector archive and CC BY 4.0 attribution as the corner experiment. Full images are converted to 320x320 letterboxed grayscale. Four-point numberplate regions with both sides at least three pixels are retained. Others are ignored as targets. Frame and normalized image hashes are reserved across splits, not vehicles or sequences. Local training only.


Detector v2 uses the same 2026 AUTO.RIA ZIP, licensing and hash rules as v1. Re-renders 512-square grayscale images directly from originals. Initializes from the best local v1 checkpoint. Random exposure reduction, gamma changes, sensor noise and horizontal blur apply only during training.

### UA-1995 OCR test
[AUTO.RIA Numberplate OCR UA 1995](https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-1995-2023-02-06.zip), copyright 2018-2023 ARS Online OU, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per embedded license.txt. Only test crops and labels used, deduplicated and normalized locally. No images shipped. ZIP directory SHA256 pinned in benchmarks/ua1995.py.
The UA-1995 pilot also uses train and validation crops from the same CC BY 4.0 archive, normalized for transfer learning from local CNN v4. See BENCHMARK.md for exclusions and attribution. Weights remain local.

## PlateFox UA model hub v1 (local)
Rechecked the three license.txt files using the pinned ZIP directories, byte ranges and ZIP CRC. All three state CC BY 4.0 for the data. Detector v2 descends from the local detector v1 checkpoint, trained on the 2026 detector dataset. The compact and fields checkpoints match the SHA256 of the local v4 parent and use compact crops from the 2026 dataset. CNN v4 uses the 2025 OCR data, including extra training views. The legacy profile transfers v4 to the 2023 UA-1995 dataset. Each exported ONNX file matches its source manifest. These are PlateFox-trained exports, not re-hosted Nomeroff Net weights. No upstream external detector or CCT weights included. Dataset terms are separate from the distribution license of the new weights. LicenseRef-Pending is a local marker and grants no distribution rights.

### Weights license decision, 2026-12-14
Owner chose CC BY 4.0 for the five ua-models-v1 weights (Copyright 2026 PlateFox contributors); code stays MIT. Rechecked again on 2026-12-14: each archive's license.txt (fetched by byte range) states CC BY 4.0, copyright ARS Online OU (2018-2025, UA-1995 2018-2023), with thanks to Oleksandr Reikin (WOG) for '1K Car Number Plates in Low-Light Conditions' in the detector archive. The public Nomeroff pages and README name no dataset license; the GPL-3.0 label there applies to the Nomeroff Net code, which PlateFox does not use. Root checkpoints (training/train_cnn.py Reader, training/train_detector.py Joint) start from random initialization; no torchvision, timm, YOLO or other third-party weights in the chain. training/package_hub.py --license CC-BY-4.0 writes the catalog and NOTICE.txt (attribution, changes, SHA256 pins). SHA256 of all five ONNX files unchanged.

### ua-models-v2, 2026-12-22
platefox-ua-road-v1.onnx (SHA256 db6531a4e20a18a5ac64cc52f2b8fe5ba0fd25a380340b92f9bc044dd85a9f3c), OCR of the ua-dashcam profile. training/train_cnn_big.py, random initialization, no third-party weights. Training, validation and test crops come only from the 2025 AUTO.RIA OCR archive (CC BY 4.0, ARS Online OU) as prepared by training/train_cnn_letters.py; synthetic blur, glare, noise and slant are generated in code. The owner's dashcam frames were used only to compare finished models, never for training. Owner chose CC BY 4.0, as for v1. NOTICE.txt in the release.

### ua-models-v3, 2026-12-23
platefox-ua-transit-v1.onnx (SHA256 fe7cc877e053b2b4d7a5a3ea218e6e38c864cade961450dc1c56dc1f0ff0f0be), optional reader for red transit plates. training/train_transit.py, fine-tuned from the ua-models-v2 OCR on synthetic plates composed from single symbols of the 2025 AUTO.RIA OCR archive (CC BY 4.0, ARS Online OU). Symbol positions were measured on one photo from the owner; the photo itself was not used for training. Dashcam crops were not used. Owner chose CC BY 4.0, as for v1 and v2. NOTICE.txt in the release.

### ua-models-v4, 2026-12-23
platefox-ua-transit-v2.onnx (SHA256 9e6f55ca478f48b734e5481aab248da677f499efd09f6de63fdb10591608dad5), replaces the ua-models-v3 transit reader, which could not output the first letter T. Same script and sources as v3: training/train_transit.py, fine-tuned from the ua-models-v2 OCR on synthetic plates composed from symbols of the 2025 AUTO.RIA OCR archive (CC BY 4.0, ARS Online OU). Real red plates from the AUTO.RIA Numberplate Dataset 2026-01-13 (CC BY 4.0) were used only for testing. Owner chose CC BY 4.0. NOTICE.txt in the release.

### ua-models-v5, 2026-12-24
platefox-ua-transit-v3.onnx (SHA256 86af63808fd45c87246e2b4a3aef598a6f304e45e27c4a00e0d0c8c1c2e67cb9), replaces the ua-models-v4 transit reader. training/train_transit_real.py, fine-tuned from it on 25092 real plates of the train split of the AUTO.RIA Numberplate OCR UA-transit Dataset 2024-04-04 (CC BY 4.0, Copyright 2024 ARS Online OU, https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-transit-2024-04-04.zip) and on the synthetic plates of v4. Epoch chosen on its val split; the test split and all texts found in val or test were kept out of training. Owner chose CC BY 4.0. NOTICE.txt in the release.

### ua-models-v6, 2026-12-25

platefox-ua-detector-large-v1.onnx (SHA256 32e5014cfb4bd974377394345e61e9440884a0b61e442c0b2de1ac476648ca44), plate detector of ua-balanced and ua-auto. training/train_detector_large.py, grown from the ua-models-v1 detector and trained on the train split of the AUTO.RIA Numberplate Dataset 2026-01-13 (CC BY 4.0, Copyright 2018-2025 ARS Online OU, low-light part contributed by Oleksandr Reikin). Epoch and score shift chosen on its val split. Frames of the newer 2026-06-04 archive, which has no license file, were used only for a local comparison, not for training. Owner approved the release under CC BY 4.0. NOTICE.txt in the release.

### ua-models-v7, published 2026-12-26

platefox-ua-square-v1.onnx (SHA256 d07de9d050c7e15ad056664f426188254f51d7b39f0d5ce64554c7a01d5f5912), reader of two-row UA-1995 plates for ua-auto and ua-1995. training/square1995_data.py and training/train_square1995.py, fine-tuned from the ua-models-v1 legacy reader on two-row crops of the AUTO.RIA Numberplate Options Dataset 2024-05-11 (CC BY 4.0 per its license.txt, Copyright 2018-2024 ARS Online OU, https://nomeroff.net.ua/datasets/autoriaNumberplateOptionsDataset2-2024-05-11.zip) and one-row crops of the UA-1995 OCR dataset 2023-02-06 (CC BY 4.0). Weights license: CC BY 4.0, approved by the owner.

### ua-models-v8, 2026-12-29

platefox-pl-v1.onnx (SHA256 f3b4d6248cb9da6a5e90aef14265e5dd3b64b7c444a39f3225f6a53a36030c76), reader of the pl profile. training/pl_data.py and training/train_pl.py, encoder from the ua-models-v2 OCR family (local/cnn-v8), trained on one-row plates of the AUTO.RIA Numberplate OCR EU Dataset 2023-06-26 (CC BY 4.0, Copyright 2018-2023 ARS Online OU, https://nomeroff.net.ua/datasets/autoriaNumberplateOcrEu-2023-06-26.zip). Epoch chosen on validation plates; texts of the validation and test splits were kept out of training. Weights license: CC BY 4.0, approved by the owner. NOTICE.txt in the release.

## INT8 copies, 2027-01-02 (ua-models-v9, CC BY 4.0)
platefox-ua-detector-large-v1-int8.onnx (SHA256 3e3e1320f9d59cdd8901ceafd555f2c701ab830ae2709fca980ebf82c63b73f4) from platefox-ua-detector-large-v1.onnx, and platefox-ua-road-v1-int8.onnx (SHA256 cf27e6ddb6b28b81c1df1f8e872d0afd387e17afb01c4882145369ff473b0e68) from platefox-ua-road-v1.onnx. training/quantize_large.py, no retraining. Ranges were measured on train data of the source networks only: 64 frames of the AUTO.RIA Numberplate Dataset and 512 rows of the AUTO.RIA Numberplate OCR UA Dataset. Same sources and terms as the source networks.

platefox-ua-detector-v1-int8.onnx (SHA256 d885c603995feb628ece8e4132e178c9e4e09e4d32d734e2584bb1b117d9c2c8, ua-models-v10, CC BY 4.0) from platefox-ua-detector-v1.onnx. The same script (argument small) and the same 64 train frames, no retraining. Same source and terms as the source network.
