"""Small protobuf writer for the Gemm/Relu/Softmax subset of ONNX IR 8."""
import hashlib
import json
from pathlib import Path

import numpy as np


def varint(n):
    """Encode an unsigned protobuf integer."""
    return bytes([128 | (n & 127)]) + varint(n >> 7) if n >= 128 else bytes([n])


def field(i, x):
    """Serialize scalar or length-delimited field."""
    if isinstance(x, int):
        return varint(i*8) + varint(x)
    if isinstance(x, str):
        x = x.encode()
    return varint(i*8+2) + varint(len(x)) + x


def export(name, layers, alphabet, int8=False, directory=None):
    """Write dynamic-batch MLP and a pinned manifest."""
    f = field

    def value(key, size):
        shape = f(1, f(2, "batch")) + f(1, f(1, size))
        return f(1, key) + f(2, f(1, f(1, 1)+f(2, shape)))

    graph = f(2, name) + f(11, value("input", layers[0][0].shape[0]))
    src = "input"
    for index, layer in enumerate(layers):
        inputs = f(1, src)
        for key, a in zip(("W", "B"), layer):
            key += str(index)
            inputs += f(1, key)
            shape = b"".join(f(1, d) for d in a.shape)
            if int8 and a.ndim==2:
                scale = np.float32(max(np.abs(a).max()/127,1e-10))
                q = np.rint(a/scale).clip(-127,127).astype(np.int8)
                graph += f(5,shape+f(2,3)+f(8,key+"q")+f(9,q.tobytes()))
                graph += f(5,f(2,1)+f(8,key+"s")+f(9,scale.tobytes()))
                graph += f(5,f(2,3)+f(8,key+"z")+f(9,bytes(1)))
                graph += f(1,f(1,key+"q")+f(1,key+"s")+f(1,key+"z")+f(2,key)+f(4,"DequantizeLinear"))
            else:
                tensor = shape + f(2, 1) + f(8, key)
                graph += f(5, tensor + f(9, a.astype("<f4").tobytes()))
        tmp = f"linear{index}"
        graph += f(1, inputs + f(2, tmp) + f(4, "Gemm"))
        last = index == len(layers)-1
        src = "output" if last else f"hidden{index}"
        activation = "Identity" if name=="corners" else "Softmax"
        graph += f(1, f(1, tmp)+f(2, src)+f(4, activation if last else "Relu"))
    graph += f(12, value(src, layers[-1][0].shape[1]))
    data = f(1, 8) + f(7, graph) + f(8, f(2, 13))
    path = Path(directory) if directory else Path(__file__).resolve().parents[1]/"src/platevision/models"
    path.mkdir(exist_ok=True)
    (path/(name+".onnx")).write_bytes(data)
    cfg = dict(version="1", schema=1, source="training/train.py", license="MIT",
               file=name+".onnx", sha256=hashlib.sha256(data).hexdigest(),
               size=[14,20] if name=="glyph" else [64,12], layout="NF", color="GRAY",
               scale=1/255, input="input", outputs=["output"], format="probabilities",
               alphabet=alphabet, decoder=name)
    if name=="corners":
        cfg.update(size=[32,12],format="normalized_xy",source="training/train_corners.py")
    (path/(name+".json")).write_text(json.dumps(cfg, indent=2))
