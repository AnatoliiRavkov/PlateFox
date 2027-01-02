# PlateFox Model Hub

PlateFox supports pinned Ukrainian profiles. The wheel includes manifests only. The weights are published as the GitHub release [ua-models-v1](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Copyright 2026 PlateFox contributors. They were trained only on the AUTO.RIA Numberplate datasets, Copyright 2018-2025 ARS Online OU, CC BY 4.0, including the low-light set contributed by Oleksandr Reikin (WOG). When you redistribute the weights, keep NOTICE.txt from the release and credit these sources. The code stays MIT. Install the OpenCV extra. `models download` fetches over HTTPS and checks SHA256; `--from-dir` imports the same files without network access. It needs every file of the profile in one folder, so put the files of the releases it uses together.

| Profile | Size, bytes | Intended use |
|---|---:|---|
| ua-nano | 1296812 | Modern single-line plates, one OCR view |
| ua-balanced | 9311745 | Modern single-line plates, larger detector (ua-models-v6) and OCR (ua-models-v2) with extra views |
| ua-accurate | 6749340 | Modern and compact layouts with field and row retries |
| ua-auto | 10650907 | Compare modern and 1995 single-line formats, two-row 1995 plates |
| ua-1995 | 1966305 | Five digits and two letters, in one row or two |
| ua-dashcam | 5410002 | Experimental: small single-line plates in wide road and dashcam frames |
| pl | 9317721 | Experimental: one-row Polish plates |
| ua-transit | 4782859 | Experimental add-on for the profiles above: red transit plates. Not a model on its own |
| ua-int8 | 2744966 | Experimental add-on for ua-balanced, ua-auto, ua-dashcam and ua-nano: faster INT8 networks. Not a model on its own |

ua-dashcam presets tile_size=720, tile_roi=(0, 0.28, 1, 0.94) recognition_threshold=0.98 and weak_box_ocr=0.98; explicit arguments override them. Its OCR comes from the release [ua-models-v2](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v2) (CC BY 4.0, same terms and NOTICE.txt rule), the detector from ua-models-v1. Tuned on 63 readable plates from one camera; on 69 plates from later trips it read 48 exactly with 3 wrong (ua-balanced: 18 and 11). See BENCHMARK.md.

pl (experimental) reads one-row Polish plates, and Ukrainian ones it meets. It answers only if the text has a Polish or Ukrainian format; signs, old and unusual plates give no answer, two-row plates are not supported. The reader comes from [ua-models-v8](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v8) (CC BY 4.0, same terms and NOTICE.txt rule), the detector from ua-models-v6. Results have country PL or UA, guessed from the format: Danish, Norwegian and some other plates look the same and are called PL. On 102 test crops: 90 correct, 2 wrong, 10 without an answer. Other profiles do not use the Polish rules; for plain checks pass country="PL". See BENCHMARK.md.

ua-balanced and ua-auto use a larger plate detector from [ua-models-v6](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v6) (CC BY 4.0, same terms and NOTICE.txt rule). It finds more plates, mostly at night and far away, but one frame takes about twice as long. For speed use ua-nano, which keeps the small detector. ua-accurate and ua-dashcam also keep it, because the larger one gave them no clear gain; ua-1995 was not measured with it. See BENCHMARK.md.

ua-auto and ua-1995 also read two-row 1995 plates: five digits above two letters, both the car form with a flag and the tractor and trailer form with cut lower corners. The reader comes from [ua-models-v7](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v7) (CC BY 4.0, same terms and NOTICE.txt rule). On held-out crops it read 95 of 115 car plates (1 wrong) and 48 of 59 tractor plates (1 wrong); an unsure plate gives no answer. Modern square plates need ua-accurate. See BENCHMARK.md.

Red transit plates (12 AB 3456 or T1 AB 2345, one row): run `platefox models download ua-transit`, then use `PlateRecognizer(model="ua-auto", transit_plates=True)` or `--transit-plates`. The weights come from [ua-models-v5](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v5) (CC BY 4.0). Do not use ua-models-v3: it reads the first letter T as 7. Results have plate_type "transit". The reader was trained on real and synthetic plates. On 2074 real crops of the AUTO.RIA transit test split, not used for training, it read 1956 exactly with 13 wrong (0.3.0: 1538 and 40); on 286 plates in whole photos ua-balanced returned 263 exact and 3 wrong (0.3.0: 200 and 12). Three-row motorcycle plates are not supported. See BENCHMARK.md.

INT8 networks (experimental, CPU only): run `platefox models download ua-int8` and download the profile as usual, then use `PlateRecognizer(model="ua-auto", int8=True)` or `--int8`. Works with ua-balanced, ua-auto, ua-dashcam and ua-nano; after an upgrade run the download again. On 240 dashcam photos on an i3-8145U the mean time of ua-balanced and ua-auto fell by 22 to 23 percent; exact answers stayed at 67 of 132, wrong ones rose by 2. ua-dashcam took 13 percent less time with the same 100 exact answers, ua-nano 12 percent less with 37 instead of 35. ua-accurate refuses the option: it made twice as many mistakes on compact plates. On 29 one-line photos ua-balanced and ua-auto read one plate fewer. On ARM, macOS and newer x86 CPUs only the speed of plate search was measured, not accuracy: compare with `platefox benchmark` first. On other devices the option is ignored with a warning. The weights come from [ua-models-v9](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v9) and [ua-models-v10](https://github.com/AnatoliiRavkov/PlateFox/releases/tag/ua-models-v10) (CC BY 4.0, same terms and NOTICE.txt rule). See BENCHMARK.md.

Names describe processing modes. They do not guarantee relative accuracy. The existing nano, balanced and accurate names still refer to third-party models. The default stays synthetic.

~~~text
python -m pip install "platefox[opencv]"
platefox models list
platefox models info ua-auto
platefox models download ua-auto
platefox models download ua-auto --from-dir path/to/folder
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
