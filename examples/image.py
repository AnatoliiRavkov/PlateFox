import sys
from platevision import PlateRecognizer

with PlateRecognizer(country="UA") as recognizer:
    for result in recognizer.recognize(sys.argv[1]):
        print(result.to_json())
