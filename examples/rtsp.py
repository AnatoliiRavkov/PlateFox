import os
from platevision import PlateRecognizer

with PlateRecognizer() as r:
    for item in r.stream(os.environ["CAMERA_URL"],fps=5,min_confirmations=2):
        print(item.to_json())
