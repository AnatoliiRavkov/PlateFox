import os
from concurrent.futures import ThreadPoolExecutor
from platevision import PlateRecognizer


def consume(source):
    with PlateRecognizer(intra_op_num_threads=1) as r:
        for item in r.stream(source,fps=5):
            print(item.to_json())


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(consume,[os.environ["CAMERA_A"],os.environ["CAMERA_B"]]))
