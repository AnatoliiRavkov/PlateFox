"""Compare saved predictions against the same per-image JSONL manifest."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from platevision import PlateRecognizer
from platevision.detector import iou


def distance(a,b):
    """Levenshtein distance with linear auxiliary space."""
    row = list(range(len(b)+1))
    for i,c in enumerate(a,1):
        curr = [i]
        for j,d in enumerate(b,1):
            curr.append(min(curr[-1]+1,row[j]+1,row[j-1]+(c!=d)))
        row = curr
    return row[-1]


def evaluate(labels, predictions):
    """One class, one-to-one greedy assignment, interpolated 101-point AP."""
    truth = {x["image"]:x["plates"] for x in labels}
    if len(truth)!=len(labels) or set(predictions)!=set(truth):
        raise ValueError("Expected exactly one predictions entry per distinct image")
    total = sum(map(len,truth.values()))
    if total==0:
        raise ValueError("Need positive examples for AP")
    ranked = sorted(((name,p) for name,items in predictions.items() for p in items),
                    key=lambda pair:-pair[1]["detection_confidence"])
    aps = []
    report = {}
    for step in range(50,96,5):
        taken = set()
        pairs = []
        tp = []
        for name,pred in ranked:
            best,k = max(((iou(pred["bbox"],g["bbox"]),j) for j,g in enumerate(truth[name])
                          if (name,j) not in taken),default=(0,-1))
            tp.append(best>=step/100)
            if tp[-1]:
                taken.add((name,k))
                pairs.append((truth[name][k],pred))
        hits = np.cumsum(tp)
        recall = hits/total
        precision = hits/np.arange(1,len(hits)+1)
        aps.append(float(np.mean([precision[recall>=r].max(initial=0)
                                  for r in np.linspace(0,1,101)])))
        if step==50:
            exact = sum(g["text"]==p["text"] for g,p in pairs)
            errors = sum(distance(g["text"],p["text"]) for g,p in pairs)
            chars = sum(len(g["text"]) for g,p in pairs)
            codes = [(g["country"],p.get("country")) for g,p in pairs if g.get("country")]
            negatives = [k for k,v in truth.items() if not v]
            report.update(images=len(labels),plates=total,hits=len(pairs),exact_count=exact,
                          precision=len(pairs)/max(1,len(ranked)),recall=len(pairs)/total,
                          exact=exact/len(pairs) if pairs else None,end_to_end=exact/total,
                          cer=errors/chars if chars else None,character_accuracy=1-errors/chars if chars else None,
                          country=sum(g==p for g,p in codes)/len(codes) if codes else None,
                          negative_frame_fpr=sum(bool(predictions[k]) for k in negatives)/len(negatives) if negatives else None)
    return report | dict(map50=aps[0],map50_95=float(np.mean(aps)))


def main():
    """Evaluate a local model or another system's predictions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--model",default="synthetic")
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--train",type=Path)
    args = parser.parse_args()
    labels = [json.loads(s) for s in args.manifest.read_text(encoding="utf8").splitlines()]
    if args.train:
        train = [json.loads(s) for s in args.train.read_text(encoding="utf8").splitlines()]
        for key in ("vehicle","camera","sequence","seed","sha256"):
            overlap = {a[key] for a in labels if key in a} & {a[key] for a in train if key in a}
            if overlap:
                raise ValueError(f"Leakage on {key}")
    pred = {}
    times = []
    if args.predictions:
        pred = json.loads(args.predictions.read_text(encoding="utf8"))
    else:
        with PlateRecognizer(model=args.model,device="cpu") as r:
            for item in labels:
                name = item["image"]
                start = perf_counter()
                results = r.recognize(args.manifest.parent/name)
                times.append(1000*(perf_counter()-start))
                pred[name] = [p.to_dict() for p in results]
    if args.save:
        args.save.write_text(json.dumps(pred),encoding="utf8")
    report = evaluate(labels,pred)
    if len(times)>1:
        import psutil
        report.update(cold_ms=times[0],mean_ms=np.mean(times[1:]),
                      p50_95_99_ms=np.percentile(times[1:],[50,95,99]).tolist(),
                      fps=1000/np.mean(times[1:]),rss=psutil.Process().memory_info().rss)
    for tag in {tag for item in labels for tag in item.get("tags",[])}:
        subset = [x for x in labels if tag in x.get("tags",[])]
        if any(x["plates"] for x in subset):
            report[tag] = evaluate(subset,{x["image"]:pred[x["image"]] for x in subset})
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
