"""Quantize the dense layers or optimize a model for ORT."""
import argparse

import onnxruntime as ort


def main():
    """Run offline graph optimizations or dynamic INT8 quantization."""
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("destination")
    p.add_argument("--int8",action="store_true")
    a = p.parse_args()
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(a.source,a.destination,weight_type=QuantType.QInt8)
    else:
        opts = ort.SessionOptions()
        opts.optimized_model_filepath = a.destination
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        ort.InferenceSession(a.source,opts,providers=["CPUExecutionProvider"])
    ort.InferenceSession(a.destination,providers=["CPUExecutionProvider"])


if __name__=="__main__":
    main()
