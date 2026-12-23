from collections import defaultdict, deque
from dataclasses import replace
from difflib import SequenceMatcher
from itertools import count
from time import monotonic

from .detector import iou


def vote(history):
    """Choose an observed string by weighted votes and positional agreement."""
    weights = defaultdict(float)
    chars = defaultdict(float)
    for item in history:
        weights[item.text] += item.confidence
        for i,c in enumerate(item.text):
            chars[i,c] += item.confidence
    def score(s):
        agreement = sum(chars[i,c] for i,c in enumerate(s))/max(1,len(s))
        return weights[s]+.3*agreement
    winner = max(weights,key=score)
    return max((p for p in history if p.text==winner),key=lambda p:p.confidence)


def link(result,history):
    """Score a reading against a track: overlap first, then the same text, then a near box with similar text."""
    last = history[-1]
    overlap = iou(result.bbox,last.bbox)
    if overlap>=.25:
        return overlap
    if any(result.text==p.text for p in history):
        return .2
    a,b = result.bbox,last.bbox
    wide,other = a[2]-a[0],b[2]-b[0]
    shift = max(abs(a[0]+a[2]-b[0]-b[2]),abs(a[1]+a[3]-b[1]-b[3]))/2
    if (shift<=.6*max(wide,other) and .7*other<=wide<=1.43*other
            and SequenceMatcher(None,result.text,last.text,autojunk=False).ratio()>=.6):
        return .1
    return 0.


class Tracker:
    """Greedy one-to-one association by place and text with bounded evidence per track."""
    def __init__(self, min_confirmations=1,max_track_age=10,deduplication_seconds=5.,
                 min_confidence=0., voting_window=7,deduplicate=True,callback=None):
        if not 1<=min_confirmations<=voting_window or max_track_age<0:
            raise ValueError("Invalid tracking window")
        self.minimum,self.age,self.window = min_confirmations,max_track_age,voting_window
        self.interval = deduplication_seconds if deduplicate else 0.
        self.threshold,self.callback = min_confidence,callback
        self.tracks = {}
        self.ids = count(1)
        self.frame = 0

    def _emit(self,name,result):
        if self.callback:
            self.callback("plate_"+name,result)

    def update(self,results,now=None):
        """Update tracks once per processed frame and return confirmed events."""
        now = monotonic() if now is None else now
        self.frame += 1
        out = []
        available = set(self.tracks)
        for p in sorted(results,key=lambda r:-r.confidence):
            if p.confidence<self.threshold:
                continue
            score,key = max(((link(p,self.tracks[k][1]),k)
                             for k in available),default=(0,None))
            if not score:
                key = next(self.ids)
                history = deque(maxlen=self.window)
                last,when = None,float("-inf")
                self._emit("detected",replace(p,track_id=key))
            else:
                available.remove(key)
                _,history,last,when = self.tracks[key]
            history.append(replace(p,track_id=key))
            best = vote(history)
            if (sum(v.text==best.text for v in history)>=self.minimum
                    and (last!=best.text or now-when>=self.interval)):
                self._emit("confirmed" if last is None else "updated",best)
                out.append(best)
                last,when = best.text,now
            self.tracks[key] = self.frame,history,last,when
        for key in available:
            idx,hist,_,_ = self.tracks[key]
            if self.frame-idx>self.age:
                del self.tracks[key]
                self._emit("lost",vote(hist))
        return out

    def finish(self):
        """Release active tracks at EOF."""
        for _,hist,_,_ in self.tracks.values():
            self._emit("lost",vote(hist))
        self.tracks.clear()
