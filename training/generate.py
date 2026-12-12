"""Stream synthetic samples to disk without retaining the corpus."""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from training.augment import MODES, distort

REGIONS = "AA AB AC AE AH AI AK AM AO AP AT AX BA BB BC BE BH BI BK BM BO BT BX CA CB CE CH".split()
LETTERS = "ABCEHIKMOPTX"


def number(rng):
    """Generate an ordinary UA-like string."""
    return rng.choice(REGIONS) + f"{rng.randrange(10000):04}" + "".join(rng.choices(LETTERS, k=2))


def render(text, rng):
    """Draw approximate 520 by 112 layout with independently spaced glyphs."""
    im = Image.new("RGB", (520, 112), (rng.randint(218, 255),)*3)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 40, 111), "#155799")
    draw.rectangle((9, 18, 31, 25), "#37abff")
    draw.rectangle((9, 26, 31, 33), "#ffd500")
    draw.text((8, 76), "UA", font=ImageFont.load_default(16))
    font = ImageFont.load_default(108)
    for i, char in enumerate(text):
        mask = Image.new("L", (150, 160))
        ImageDraw.Draw(mask).text((3, 0), char, font=font, fill=255, stroke_width=rng.randrange(2))
        width = rng.randint(38, 46) if char != "I" else 12
        glyph = mask.crop(mask.getbbox()).resize((width, rng.randint(75, 82)))
        im.paste((20,)*3, (72+i*59-width//2, rng.randint(14, 18)), glyph)
    return im


def scene(seed, size=(1920, 1080), count=1, mode="day"):
    """Return a deterministic scene and annotations for separate horizontal bands."""
    rng = random.Random(seed)
    w, h = size
    im = Image.new("RGB", size, tuple(rng.randrange(25, 132) for _ in range(3)))
    labels = []
    for i in range(count):
        text = number(rng)
        width = min(rng.randint(150, 460), w, h//count*4)
        height = round(width*112/520)
        x = rng.randint(0, w-width)
        y = rng.randint(i*h//count, (i+1)*h//count-height)
        blur = rng.random()*.75
        crop = render(text, rng).resize((width, height)).filter(ImageFilter.GaussianBlur(blur))
        crop,pts,params = distort(crop,mode,seed*100+i)
        im.paste(crop, (x, y))
        labels.append(dict(text=text, country="UA", plate_type="standard", blur=blur,
                           bbox=[x,y,x+width,y+height],
                           corners=[[x+a,y+b] for a,b in pts],augmentation=params))
    return im, labels


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--plates", type=int, default=1)
    p.add_argument("--stress",action="store_true")
    args = p.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with (args.directory/"labels.jsonl").open("w") as f:
        for seed in range(args.seed, args.seed+args.count):
            mode = MODES[seed%len(MODES)] if args.stress else "day"
            im, labels = scene(seed, count=args.plates,mode=mode)
            name = f"{seed}.jpg"
            im.save(args.directory/name, quality=90)
            print(json.dumps(dict(image=name, seed=seed, plates=labels,tags=[mode])), file=f)
