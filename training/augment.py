"""Reproducible perspective and weather stress cases for synthetic plates."""
import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

MODES = ("day","night","tilt","blur","dust","rain","snow","shadow","glare",
         "lowres","jpeg","occlusion","infrared","contrast","scratch","motion","overexposure")


def homography(src,dst):
    """Solve a four-point projective mapping."""
    rows,target = [],[]
    for (x,y),(u,v) in zip(src,dst):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        target.extend([u,v])
    return np.linalg.solve(rows,target)


def distort(im,mode,seed):
    """Return augmented plate, ordered corner coordinates and parameters."""
    rng = random.Random(seed)
    im = im.copy()
    w,h = im.size
    corners = [(0,0),(w,0),(w,h),(0,h)]
    draw = ImageDraw.Draw(im,"RGBA")
    level = rng.uniform(.45,.95)
    if mode=="tilt":
        d = round(h*level*.36)
        target = [(0,d),(w,0),(w-2*d,h-d//2),(d,h)]
        im = im.transform(im.size,Image.Transform.PERSPECTIVE,homography(target,corners),
                          Image.Resampling.BILINEAR,fillcolor=(60,)*3)
        corners = target
    elif mode=="night":
        signal = np.asarray(im)*level*.65
        im = Image.fromarray(np.clip(signal+np.random.default_rng(seed).normal(0,7,signal.shape),0,255).astype("uint8"))
    elif mode=="blur":
        im = im.filter(ImageFilter.GaussianBlur(level*2.2))
    elif mode=="motion":
        a = np.asarray(im,dtype=float)
        im = Image.fromarray(np.mean([np.roll(a,i,1) for i in range(-3,4)],0).astype("uint8"))
    elif mode in ("dust","rain","snow","scratch"):
        for _ in range({"dust":120,"rain":24,"snow":36,"scratch":4}[mode]):
            x,y = rng.randrange(w),rng.randrange(h)
            if mode in ("dust","snow"):
                r = rng.randint(1,3)
                draw.ellipse((x-r,y-r,x+r,y+r),fill=(95,70,48,135) if mode=="dust" else (255,255,255,210))
            else:
                draw.line((x,y,x+(4 if mode=="rain" else 65),y+11),fill=(255,255,255,170))
    elif mode=="shadow":
        draw.polygon([(0,0),(w//2,0),(w//3,h),(0,h)],fill=(0,0,0,110))
    elif mode=="glare":
        draw.ellipse((w//3,-h,w*2//3,h),fill=(255,255,255,190))
    elif mode=="occlusion":
        draw.rectangle((w//3,0,w//3+w//14,h),fill=(20,)*3)
    elif mode=="infrared":
        im = ImageOps.grayscale(im).convert("RGB")
    elif mode=="contrast":
        im = ImageEnhance.Contrast(im).enhance(level*.7)
    elif mode=="overexposure":
        im = ImageEnhance.Brightness(im).enhance(1+level)
    elif mode=="lowres":
        im = im.resize((82,18)).resize(im.size)
    elif mode=="jpeg":
        buffer = io.BytesIO()
        im.save(buffer,"JPEG",quality=12)
        im = Image.open(buffer).convert("RGB")
    elif mode!="day":
        raise ValueError("Unknown distortion")
    return im,corners,dict(mode=mode,seed=seed,level=level)
