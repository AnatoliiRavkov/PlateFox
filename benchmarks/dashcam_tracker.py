"""Replay cached dashcam readings through platefox.tracker: broken tracks and voted texts.

python -m benchmarks.dashcam_tracker

Development trips only. The cached readings of neighboring frames (every second frame) hold plate
texts and stay in local/. Prints counts, never texts.
"""
import json
from collections import Counter, defaultdict
from itertools import pairwise

from benchmarks.commons_ua import canonical
from benchmarks.dashcam_score import ROOT, load, match
from platefox import tracker
from platefox.detector import iou
from platefox.types import PlateResult


def overlap(result, history):
    score = iou(result.bbox, history[-1].bbox)
    return score if score >= .25 else 0.


def near(result, history):
    """Overlap, or a similar box less than 0.6 of a plate width away (scored below any real overlap)."""
    a, b = result.bbox, history[-1].bbox
    if iou(a, b) >= .25:
        return iou(a, b)
    wa, wb = a[2] - a[0], b[2] - b[0]
    shift = max(abs(a[0] + a[2] - b[0] - b[2]), abs(a[1] + a[3] - b[1] - b[3])) / 2
    if shift <= .6 * max(wa, wb) and .7 <= wa / max(1, wb) <= 1.43:
        return .2 - .1 * shift / max(wa, wb)
    return 0.


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def result(p):
    return PlateResult(p["text"], p["text"], p["confidence"], p["confidence"], p["rec"], None, None, None,
                       tuple(p["bbox"]), None, p["chars"], [], False, 0.)


def replay(item, stride, floor, window, minimum):
    """Tracks after the last frame: every member with its frame index, and the emitted texts."""
    start = item["target"] % stride
    members, events = defaultdict(list), defaultdict(list)
    follow = tracker.Tracker(min_confirmations=minimum, voting_window=window)
    for n, i in enumerate(range(start, len(item["frames"]), stride)):
        found = [result(p) for p in item["frames"][i] if p["rec"] >= floor]
        for event in follow.update(found, now=n * stride / item["fps"] * 2):
            events[event.track_id].append(event.text)
        for key, (frame, history, _, _) in follow.tracks.items():
            if frame == follow.frame:
                members[key].append((i, history[-1]))
    return members, events


def main():
    data, rows = json.loads((ROOT / "vote-dev.json").read_text("utf8")), load("dev")
    rows = [(f, lab) for f, lab in rows if f["file"] in data]
    print("clips", len(rows), "readable", sum(bool(g["text"]) for _, lab in rows for g in lab["plates"]))
    for stride in (1, 3):
        for name, score in (("overlap", overlap), ("near", near), ("library", tracker.link)):
            tracker.link = score
            for window, minimum in ((7, 1), (7, 2), (15, 2)):
                c = Counter()
                for f, lab in rows:
                    item = data[f["file"]]
                    members, events = replay(item, stride, .93, window, minimum)
                    c["tracks"] += len(members)
                    c["single"] += sum(len(m) == 1 for m in members.values())
                    texts = [m[-1][1].text for m in members.values()]
                    c["split"] += len(texts) - len(set(texts))
                    c["mixed"] += any(distance(a.text, b.text) >= 4 for m in members.values()
                                      for (_, a), (_, b) in pairwise(m))
                    c["events"] += sum(map(len, events.values()))
                    gold = lab["plates"]
                    at = [(k, r) for k, m in members.items() for i, r in m if i == item["target"]]
                    for a, g in match([r.bbox for _, r in at], gold):
                        answer = events.get(at[a][0])
                        if not answer:
                            continue
                        want = canonical(gold[g]["text"])
                        c["unreadable" if not want else
                          "exact" if canonical(answer[-1]) == want else "wrong"] += 1
                        if not want:
                            seen = [r.text for _, r in members[at[a][0]]]
                            c["unreadable3"] += seen.count(answer[-1]) >= 3
                    wants = {canonical(g["text"]) for g in gold if g["text"]}
                    c["clip"] += len(wants & {canonical(t) for e in events.values() for t in e[-1:]})
                print(f"{15 // stride:2} fps {name:7} window {window:2} agree {minimum}: "
                      + " ".join(f"{k} {c[k]}" for k in ("exact", "wrong", "unreadable", "unreadable3", "clip",
                                                         "tracks", "single", "split", "mixed", "events")),
                      flush=True)


if __name__ == "__main__":
    main()
