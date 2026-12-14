"""Two public road images and a separate illustration. No private inputs."""

import argparse
import json
from pathlib import Path

from benchmarks.road_cpu import REV
from platevision import PlateRecognizer
from platevision.model_manager import ModelManager

ROAD = [
    (
        "10234617-10234617__BE0886AA.jpg",
        "3993f2861ba8fb3ab657c769c0b598ae0c28bb3b150d26b0e0a132f513f501bc",
        "BE0886AA",
    ),
    (
        "25558318-25558318__BT7181AF__Royal-Enfield-Meteor.jpg",
        "1193e521bf1cf6f79274a5060f3051dbc67f0615a2e4bc09b577ff5c281bad0f",
        "BT7181AF",
    ),
]
CUSTOM = "data/dataset/OptionsDetector/numberplate_options_example/test/img/eu-ua-2015-custom.png"
SHA = "63c298f65577c7ae49f5915222bb006a64d526fc47517ae42d2d457f7c1b9347"


def fixtures(cache, download=False):
    """Verify public files by digest before reading."""
    m = ModelManager(cache, auto_download=download, offline=not download)
    base = f"https://raw.githubusercontent.com/ria-com/nomeroff-net/{REV}/"
    photos = [
        (m.fetch(base + "blog/images/2lines-detection/src/" + name, name, sha), label)
        for name, sha, label in ROAD
    ]
    return photos, m.fetch(base + CUSTOM, Path(CUSTOM).name, SHA)


def main():
    """Evaluate each profile and the isolated word reader separately."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    photos, word = fixtures("local/extra-cache", args.download)
    for model in ["nano", "balanced", "accurate"]:
        with PlateRecognizer(
            model=model,
            model_dir="local/road",
            offline=True,
            device="cpu",
            preprocessing="opencv",
            ua_stacked=True,
            ua_cyrillic=True,
        ) as reader:
            exact = sum(
                [p.text for p in reader.recognize(path)] == [label]
                for path, label in photos
            )
            print(
                json.dumps(
                    {"road_profile": model, "exact": exact, "frames": len(photos)}
                )
            )
    with PlateRecognizer(offline=True) as reader:
        result = reader.recognize_ua_word(word)
        print(
            json.dumps({"illustration_exact": bool(result and result.text == "ПЕТРО")})
        )


if __name__ == "__main__":
    main()
