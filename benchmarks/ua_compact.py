"""Report exact compact-plate results separately for tuning and remaining frames."""

import argparse
from time import perf_counter

from benchmarks.ua_originals import PlateRecognizer, canonical, iou, np, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", action="store_true", help="Retry missing results")
    parser.add_argument("--compact-ocr", help="Optional secondary compact CNN manifest")
    parser.add_argument("--compact-retry", action="store_true")
    parser.add_argument("--field-ocr")
    parser.add_argument("--three-row-retry", action="store_true")
    parser.add_argument("--field-candidates", type=int)
    parser.add_argument("--zoom-threshold", type=float, default=0.1)
    parser.add_argument("--retry-views", type=int, help="Per-frame cap on extra field views")
    args = parser.parse_args()
    counts = np.zeros((2, 3), dtype=int)
    times = []
    outputs = single = 0
    with PlateRecognizer(
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest="local/cnn-v4/ocr-perspective.json",
        ua_stacked=True,
        compact_ocr_manifest=args.compact_ocr,
        compact_retry=args.compact_retry,
        field_ocr_manifest=args.field_ocr,
        three_row_retry=args.three_row_retry,
        field_candidates=args.field_candidates,
        zoom_threshold=args.zoom_threshold,
        recover=args.recover,
        retry_views=args.retry_views,
        adaptive_zoom=True,
        offline=True,
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as reader:
        for i, (raw, label, box) in enumerate(samples()):
            started = perf_counter()
            results = reader.recognize(raw)
            times.append((perf_counter() - started) * 1000)
            outputs += len(results)
            hits = [p for p in results if iou(box, p.bbox) >= 0.5]
            single += int(
                len(results) == 1
                and len(hits) == 1
                and canonical(hits[0].text) == label
            )
            counts[i % 2] += [
                1,
                bool(hits),
                any(canonical(p.text) == label for p in hits),
            ]
    print("targets, matched, exact (even / odd)", counts.tolist())
    print("outputs, single exact", outputs, single)
    if times:
        print(
            "mean, median, P95 ms",
            np.round([np.mean(times), np.median(times), np.percentile(times, 95)], 2),
        )


if __name__ == "__main__":
    main()
