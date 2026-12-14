from time import perf_counter

import numpy as np


def measure(recognizer, image, runs=30):
    """Measure one cold and N warm calls, including input decoding."""
    if runs<1:
        raise ValueError("Positive runs required")
    times = []
    for _ in range(runs+1):
        start = perf_counter()
        results = recognizer.recognize(image)
        times.append(1000*(perf_counter()-start))
    cold = times.pop(0)
    median,p95,p99 = np.percentile(times,[50,95,99])
    nets=[recognizer.ocr.net,recognizer.detector.net,recognizer.compact_net,recognizer.field_net]
    if recognizer.ocr.legacy:
        nets.append(recognizer.ocr.legacy.net)
    stats = {"runs": runs,"cold_ms": cold,"mean_ms": np.mean(times),"median_ms": median,
                 "p95_ms": p95,"p99_ms": p99,"fps": 1000/np.mean(times),"plates": len(results),
                 "model_bytes": sum(n.path.stat().st_size for n in nets if n is not None)}
    try:
        import psutil
    except ImportError:
        return stats
    stats["rss_bytes"] = psutil.Process().memory_info().rss
    return stats
