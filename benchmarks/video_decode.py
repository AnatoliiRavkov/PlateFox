"""Compare conversion costs with a deterministic one-in-five frame sampler."""

import argparse
from statistics import median
from time import perf_counter

from platevision.stream import frames


def measure(path, defer):
    """Time local decode including conversion, excluding inference and network."""
    start = perf_counter()
    count = check = 0
    for _ in range(10):
        for i, item in enumerate(frames(path, defer_conversion=defer)):
            count += 1
            if i % 5 == 0:
                pixels = item.to_ndarray(format="bgr24") if defer else item
                check += int(pixels.sum())
    return count, check, perf_counter() - start


def main():
    """Alternate runs and verify equality on selected frames."""
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    times = [[], []]
    reference = measure(args.path, False)[:2]
    for i in range(6):
        for mode in [i % 2, 1 - i % 2]:
            n, total, t = measure(args.path, bool(mode))
            if (n, total) != reference:
                raise ValueError("Frame mismatch")
            times[mode].append(t)
    print(
        "decoded",
        reference[0],
        "median ms eager/deferred",
        *[round(median(a) * 1000, 2) for a in times],
    )


if __name__ == "__main__":
    main()
