# PlateFox Model Hub

The 0.1.0a4 working tree supports pinned Ukrainian profiles. Public distribution of the weights is pending. The wheel includes manifests only. Install the OpenCV extra and use a local directory of verified ONNX exports.

| Profile | Size, bytes | Intended use |
|---|---:|---|
| ua-nano | 1296812 | Modern single-line plates, one OCR view |
| ua-balanced | 1296812 | Same weights, additional perspective retries |
| ua-accurate | 2636150 | Modern and compact layouts with field and row retries |
| ua-auto | 1966393 | Compare modern and 1995 single-line formats |
| ua-1995 | 1296724 | Five digits and two letters |

Names describe processing modes. They do not guarantee relative accuracy. The existing nano, balanced and accurate names still refer to third-party models. The default stays synthetic.

~~~text
python -m pip install ".[opencv]"
platefox models list
platefox models info ua-auto
platefox models download ua-auto --from-dir local/ua-models-v1
platefox models verify ua-auto
platefox doctor --model ua-auto
~~~

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(model="ua-auto", device="cpu", offline=True) as reader:
    result = reader.recognize_plate("crop.jpg")
    if result:
        print(result.text)
~~~

For custom storage, pass --model-dir to every command and model_dir to Python. With the same SHA256, multiple profiles reuse the same file. Repeating the download repairs corrupt assets. Profile versions and checksums are pinned by the installed package. After upgrading, run download again to install any newly pinned files. No automatic background polling. The CLI clear command preserves weights referenced by other installed profiles. See MODEL_SOURCES.md for training data.
