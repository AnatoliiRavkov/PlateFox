import sys
from platevision import PlateRecognizer

with PlateRecognizer() as r:
    for results in r.recognize_batch(sys.argv[1:]):
        print([item.text for item in results])
