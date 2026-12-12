from collections import defaultdict

import numpy as np
from PIL import Image

from .geometry import letterbox
from .preprocessing import glyphs
from .runtime import tensor


def beam_search(probs, alphabet, blank, width=5):
    """CTC prefix beam search with separate blank/nonblank masses."""
    beams = {"":(1.,0.)}
    for row in probs:
        new = defaultdict(lambda:[0.,0.])
        for prefix,(b,n) in beams.items():
            for i,p in enumerate(row):
                c = alphabet[i]
                if i==blank:
                    new[prefix][0] += (b+n)*p
                elif prefix.endswith(c):
                    new[prefix][1] += n*p
                    new[prefix+c][1] += b*p
                else:
                    new[prefix+c][1] += (b+n)*p
        beams = dict(sorted(new.items(),key=lambda t:-sum(t[1]))[:width])
    return [key for key in beams if sum(beams[key])>0]


def decode(probs, alphabet, blank=None, ctc=False, beam=0):
    """Return text, per-character probabilities and alternative sequences."""
    text, scores, alternatives = "", [], []
    previous = None
    for row in probs:
        i = int(row.argmax())
        if i!=blank and not (ctc and i==previous):
            text += alphabet[i]
            scores.append(float(row[i]))
        previous = i
    if ctc and beam:
        ranked = beam_search(probs,alphabet,blank,beam)
        if ranked and ranked[0]!=text:
            text = ranked[0]
            scores = alignment(probs,alphabet,blank,text)
        alternatives = ranked[1:]
    elif text and not ctc:
        positions = [row for row in probs if row.argmax()!=blank]
        for k in np.argsort(scores)[:3]:
            row = positions[k]
            j = row.argsort()[-2]
            if j!=blank and row[j]>.02:
                alternatives.append(text[:k]+alphabet[j]+text[k+1:])
    return text,scores,alternatives


def alignment(probs,alphabet,blank,text):
    """Trace the best CTC alignment for a beam-selected prefix."""
    states = [blank]
    for char in text:
        states.extend([alphabet.index(char),blank])
    cost = np.full(len(states),-np.inf)
    cost[0] = 0.
    path = []
    for row in probs:
        back = []
        for j,label in enumerate(states):
            skip = j>1 and label!=blank and label!=states[j-2]
            back.append(max(range(max(0,j-1-int(skip)),j+1),key=cost.__getitem__))
        cost = cost[back]+np.log(np.maximum(row[states],1e-300))
        path.append(back)
    j = max(range(max(len(states)-2,0),len(states)),key=cost.__getitem__)
    scores = [0.]*len(text)
    for back,row in zip(reversed(path),reversed(probs)):
        if j%2:
            scores[j//2] = max(scores[j//2],float(row[states[j]]))
        j = back[j]
    return scores


class PlateOCR:
    """Batched segmented or sequence plate OCR."""
    def __init__(self,network):
        self.net = network

    def recognize_batch(self,crops):
        """Run one batched pass over crops or segmented glyphs."""
        cfg = self.net.cfg
        alphabet = cfg["alphabet"]
        if cfg["decoder"]=="glyph":
            parts = [glyphs(im) for im in crops]
            flat = [tile for group in parts for tile in group]
            outs = iter(self.net.run(flat)) if flat else iter(())
            return [decode([next(outs)[0] for _ in group],alphabet) for group in parts]
        batch = []
        for im in crops:
            im = letterbox(im,cfg["size"])[0] if cfg.get("keep") else im.resize(cfg["size"],Image.Resampling.BILINEAR)
            batch.append(tensor(im,cfg))
        result = []
        for output in self.net.run(batch):
            p = output[0].reshape(-1,len(alphabet)).astype(float)
            if cfg["format"]=="logits":
                p = np.exp(p-p.max(1,keepdims=True))
                p /= p.sum(1,keepdims=True)
            blank = alphabet.index(cfg["pad"]) if "pad" in cfg else None
            result.append(decode(p,alphabet,blank,cfg["decoder"]=="ctc",cfg.get("beam",0)))
        return result
