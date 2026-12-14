import sys
from platefox import PlateRecognizer
from platefox.stream import video

with PlateRecognizer() as r:
    video(r,sys.argv[1],sys.argv[2])
