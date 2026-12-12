"""Fit a compact four-corner regressor on tight synthetic crops."""
import random
from training.export_onnx import export

import numpy as np
from PIL import Image

from training.augment import homography
from training.generate import render, number


def main():
    """Learn normalized TL TR BR BL using regularized least squares."""


    rng = random.Random(365)
    designs,targets = [],[]
    src = [(0,0),(128,0),(128,48),(0,48)]
    for i in range(1000):
        im = render(number(rng),rng).resize((128,48))
        pts = [(abs(x-rng.randrange(16)),abs(y-rng.randrange(14))) for x,y in src]
        warped = im.transform(im.size,Image.Transform.PERSPECTIVE,homography(pts,src),
                              Image.Resampling.BILINEAR,fillcolor=(rng.randrange(130),)*3)
        designs.append(np.asarray(warped.convert("L").resize((32,12))).ravel()/255)
        targets.append((np.array(pts)/[128,48]).ravel())
    x = np.c_[designs,np.ones(len(designs))]
    w = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@targets).astype(np.float32)
    export("corners",[(w[:-1],w[-1])],"")
if __name__=="__main__":
    main()

