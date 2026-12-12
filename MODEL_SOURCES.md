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

[Detector registry](https://github.com/ankandrew/open-image-models/blob/main/open_image_models/detection/core/hub.py) and [release](https://github.com/ankandrew/open-image-models/releases/expanded_assets/assets). YOLOv9-t end-to-end, letterboxed NCHW RGB float [0,1], [packed predictions](https://github.com/ankandrew/open-image-models/blob/main/open_image_models/detection/core/yolo_v9/postprocess.py) with batch index, xyxy, class and confidence. No landmarks. [OCR registry](https://github.com/ankandrew/fast-plate-ocr/blob/master/fast_plate_ocr/inference/hub.py) and [assets](https://github.com/ankandrew/fast-plate-ocr/releases/expanded_assets/arg-plates). Compact convolutional transformer, fixed padded slots, runtime reads the associated YAML for alphabet, dimensions and color. Sizes below are rounded release figures.

|Profile|Detector MB|OCR MB|Total MB|
|---|---|---|---|
|nano|384, 7.41|CCT XS v1 global, 2.02|9.43|
|balanced|512, 7.44|CCT XS v1 global, 2.02|9.46|
|accurate|640, 7.47|CCT S v1 global, 7.27|14.74|

These are candidates only. Neither inference nor byte-level verification was possible in the restricted shell. OCR and YAML hashes are pinned from GitHub. Detector assets predate published release hashes. First-use trust is explicit. Review the license for the exact file before downloading. [Open Image Models](https://github.com/ankandrew/open-image-models/blob/main/LICENSE), [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr/blob/master/LICENSE) and [fast-alpr](https://github.com/ankandrew/fast-alpr/blob/master/LICENSE) use MIT code licenses. We have not established the full chain of rights to checkpoints, base weights or training data. They are excluded from distributions. Fast-ALPR provides a useful reference for interchangeable detection and OCR stages.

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

No external dataset has been downloaded. All synthetic examples are test inputs and do not establish geographic accuracy.
