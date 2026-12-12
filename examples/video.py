import sys
from platevision import PlateRecognizer
from platevision.stream import video

with PlateRecognizer() as r:
    video(r,sys.argv[1],sys.argv[2])
