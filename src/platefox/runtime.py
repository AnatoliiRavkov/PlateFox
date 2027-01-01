import logging
from threading import Lock

import numpy as np
import onnxruntime as ort

PROVIDERS = {"cuda": "CUDA", "directml": "Dml", "coreml": "CoreML", "openvino": "OpenVINO", "cpu": "CPU"}
LOG = logging.getLogger(__name__)
# Height and width of 512 in an ONNX input shape, and the same bytes with symbolic names instead.
FIXED_SIDES, FREE_SIDES = b"\x0a\x03\x08\x80\x04"*2, b"\x0a\x03\x12\x01H\x0a\x03\x12\x01W"


def provider(device: str) -> str:
    """Resolve a short name or full ORT provider name."""
    available = ort.get_available_providers()
    for key, prefix in PROVIDERS.items():
        name = prefix+"ExecutionProvider"
        if device.lower() in (key, name.lower(), prefix.lower(), "auto"):
            if name in available:
                return name
            if device.lower() != "auto":
                LOG.warning("Requested provider unavailable, using CPU")
                return "CPUExecutionProvider"
    raise ValueError("Unknown device")


class Network:
    """Thread-safe lazy session with batch adaptation."""
    def __init__(self, manifest, manager, device, intra, inter):
        self.cfg, self.path = manager.resolve(manifest)
        self.name = provider(device)
        self.intra, self.inter = intra, inter
        # Idle workers spinning for the next call only take the CPU from other networks and the video decoder.
        self.allow_spinning = False
        # Long side for photos that are not square, see preprocessing.wide_tensor. CPU only.
        self.wide: int | None = None
        self.session = None
        self.mutex = Lock()

    def load(self):
        """Create and reuse the inference session."""
        with self.mutex:
            if self.session is None:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.intra
                opts.inter_op_num_threads = self.inter
                if not self.allow_spinning:
                    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if self.name == "DmlExecutionProvider":
                    opts.enable_mem_pattern = False
                source: str | bytes = str(self.path)
                if self.wide:
                    # The network is fully convolutional; only the declared input shape is fixed.
                    raw = self.path.read_bytes()
                    if raw.count(FIXED_SIDES) == 1:
                        source = raw.replace(FIXED_SIDES, FREE_SIDES)
                    else:
                        self.wide = None
                try:
                    self.session = ort.InferenceSession(source, opts, providers=[self.name])
                except (RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail):
                    if self.name == "CPUExecutionProvider":
                        raise
                    LOG.warning("Accelerator initialization failed, using CPU")
                    self.session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
                if self.name not in self.session.get_providers():
                    LOG.warning("ORT switched to CPU")
            return self.session

    def run(self, items):
        """Yield one list of output tensors per image."""
        session = self.load()
        inp = session.get_inputs()[0]
        dtype = {"tensor(float)":np.float32,"tensor(float16)":np.float16,
                 "tensor(uint8)":np.uint8,"tensor(int8)":np.int8}[inp.type]
        fixed = isinstance(inp.shape[0], int)
        step = inp.shape[0] if fixed else 32
        i = 0
        while i < len(items):
            group = items[i:i+step]
            # Inputs of one batch share a shape.
            n = next((k for k,a in enumerate(group) if a.shape != group[0].shape),len(group))
            group = group[:n]
            i += n
            if n == 1 and (not fixed or step == 1):
                batch = np.ascontiguousarray(group[0], dtype=dtype)[None]
            else:
                batch = np.stack(group + [group[-1]]*(step-n if fixed else 0)).astype(dtype,copy=False)
            outputs = session.run(self.cfg.get("outputs"), {self.cfg.get("input") or inp.name:batch})
            for j in range(n):
                if len(outputs)==1 and outputs[0].ndim==2 and outputs[0].shape[-1]==7:
                    rows = outputs[0]
                    yield [rows[rows[:,0]==j]]
                else:
                    yield [a[j] for a in outputs]


def tensor(im, cfg):
    """Convert RGB PIL image to manifest layout and scale."""
    x = np.asarray(im.convert("L") if cfg["color"]=="GRAY" else im)
    if x.ndim == 2:
        x = x[...,None]
    if cfg["color"]=="BGR":
        x = x[...,::-1]
    if cfg["layout"]=="NCHW":
        x = x.transpose(2,0,1)
    return x if cfg["scale"]==1 else x.astype(np.float32)*cfg["scale"]
