from platevision import PlateRecognizer

with PlateRecognizer() as r:
    for item in r.stream(0,fps=5):
        print(item.to_json())
