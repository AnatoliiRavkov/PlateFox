"""Download explicitly approved archives and convert JSONL boxes to YOLO labels."""
import argparse
import json
from pathlib import Path

from PIL import Image

from platevision.model_manager import ModelManager


def main():
    """Require user-provided license acceptance and an independently pinned SHA."""
    p = argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--accept-license")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.manifest.suffix==".json":
        spec = json.loads(args.manifest.read_text())
        if not spec["license"] or spec["license"]!=args.accept_license or not spec["license_url"]:
            raise ValueError("Review and explicitly accept the dataset license")
        print(ModelManager(args.output,auto_download=True).fetch(spec["url"],"archive.zip",spec["sha256"]))
        return
    with args.manifest.open(encoding="utf8") as source:
        for line in source:
            item = json.loads(line)
            image = args.manifest.parent/item["image"]
            with Image.open(image) as im:
                w,h = im.size
            with (args.output/(image.stem+".txt")).open("w") as out:
                for plate in item["plates"]:
                    x,y,r,b = plate["bbox"]
                    if not (0<=x<r<=w and 0<=y<b<=h):
                        raise ValueError("Box outside image")
                    print(0,(x+r)/2/w,(y+b)/2/h,(r-x)/w,(b-y)/h,file=out)


if __name__=="__main__":
    main()
