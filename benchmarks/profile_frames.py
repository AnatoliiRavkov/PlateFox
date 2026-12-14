"""Where does CPU time go per frame? Decides whether INT8 or native code is worth it.

python -m benchmarks.profile_frames
Real AUTO.RIA development frames from local/ua (all layouts), decoded once,
warm sessions, 2 intra-op threads. Reports wall time per frame and the share of
ONNX Runtime calls versus Python/OpenCV work, by caller.
"""
import cProfile
import pstats
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.ua_road import dataset
from platefox import PlateRecognizer
from platefox.preprocessing import read_bgr


def main():
    frames = [read_bgr(raw) for _, _, _, raw in dataset(Path("local/ua"), False)]
    print("frames", len(frames))
    for profile in ("ua-balanced", "ua-accurate"):
        with PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True,
                             device="cpu", intra_op_num_threads=2) as reader:
            reader.recognize(frames[0])
            times = []
            prof = cProfile.Profile()
            prof.enable()
            for frame in frames:
                start = perf_counter()
                reader.recognize(frame)
                times.append(1000 * (perf_counter() - start))
            prof.disable()
            stats = pstats.Stats(prof)
            total = sum(times) / 1000
            ort = 0.0
            by_net = defaultdict(float)
            for (path, _, func), (_, _, tt, ct, callers) in stats.stats.items():
                if func == "run" and "onnxruntime" in path:
                    ort += ct
                if func == "run" and path.endswith("runtime.py"):
                    for (cpath, _, cfunc), timing in callers.items():
                        by_net[f"{Path(cpath).stem}.{cfunc}"] += timing[3]
            print(f"{profile}: median {np.median(times):.1f} ms, P95 {np.percentile(times, 95):.1f} ms, "
                  f"ONNX Runtime {100 * ort / total:.0f}% of wall time")
            for key, value in sorted(by_net.items(), key=lambda kv: -kv[1])[:6]:
                print(f"   network calls from {key}: {100 * value / total:.0f}%")
            stats.sort_stats("tottime")
            print("   top self time:")
            for (path, line, func), (_, _, tt, _, _) in sorted(
                    stats.stats.items(), key=lambda kv: -kv[1][2])[:6]:
                print(f"     {100 * tt / total:4.0f}%  {Path(path).name}:{func}")


if __name__ == "__main__":
    main()
