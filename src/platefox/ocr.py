from collections import defaultdict

import numpy as np
from PIL import Image

from .geometry import letterbox
from .preprocessing import glyphs
from .runtime import tensor


def beam_search(probs, alphabet, blank, width=5):
    """CTC prefix beam search with separate blank/nonblank masses."""
    beams = {"": (1.0, 0.0)}
    for row in probs:
        new = defaultdict(lambda: [0.0, 0.0])
        for prefix, (b, n) in beams.items():
            for i, p in enumerate(row):
                c = alphabet[i]
                if i == blank:
                    new[prefix][0] += (b + n) * p
                elif prefix.endswith(c):
                    new[prefix][1] += n * p
                    new[prefix + c][1] += b * p
                else:
                    new[prefix + c][1] += (b + n) * p
        beams = dict(sorted(new.items(), key=lambda t: -sum(t[1]))[:width])
    return [key for key in beams if sum(beams[key]) > 0]


def weighted_ctc(probs, alphabet, blank, weight=1.0, beam=0):
    """Adjust blank mass before decoding without imposing a length or format."""
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Expected a positive finite CTC blank weight")
    if weight != 1.0:
        probs = np.array(probs, dtype=np.float64, copy=True)
        probs[:, blank] *= weight
        probs /= probs.sum(axis=1, keepdims=True)
    return decode(probs, alphabet, blank, True, beam)


def decode(probs, alphabet, blank=None, ctc=False, beam=0):
    """Return text, per-character probabilities and alternative sequences."""
    text, scores, alternatives = "", [], []
    previous = None
    for row in probs:
        i = int(row.argmax())
        if i != blank and not (ctc and i == previous):
            text += alphabet[i]
            scores.append(float(row[i]))
        previous = i
    if ctc and beam:
        ranked = beam_search(probs, alphabet, blank, beam)
        if ranked and ranked[0] != text:
            text = ranked[0]
            scores = alignment(probs, alphabet, blank, text)
        alternatives = ranked[1:]
    elif text and not ctc:
        positions = [row for row in probs if row.argmax() != blank]
        for k in np.argsort(scores)[:3]:
            row = positions[k]
            j = row.argsort()[-2]
            if j != blank and row[j] > 0.02:
                alternatives.append(text[:k] + alphabet[j] + text[k + 1 :])
    return text, scores, alternatives


def alignment(probs, alphabet, blank, text):
    """Trace the best CTC alignment for a beam-selected prefix."""
    states = [blank]
    for char in text:
        states.extend([alphabet.index(char), blank])
    cost = np.full(len(states), -np.inf)
    cost[0] = 0.0
    path = []
    for row in probs:
        back = []
        for j, label in enumerate(states):
            skip = j > 1 and label != blank and label != states[j - 2]
            back.append(
                max(range(max(0, j - 1 - int(skip)), j + 1), key=cost.__getitem__)
            )
        cost = cost[back] + np.log(np.maximum(row[states], 1e-300))
        path.append(back)
    j = max(range(max(len(states) - 2, 0), len(states)), key=cost.__getitem__)
    scores = [0.0] * len(text)
    for back, row in zip(reversed(path), reversed(probs)):
        if j % 2:
            scores[j // 2] = max(scores[j // 2], float(row[states[j]]))
        j = back[j]
    return scores


# With a modern text this sure, rereading the 1995 one changed no answer on validation crops (BENCHMARK.md).
SURE_MODERN = 0.9


class PlateOCR:
    """Batched segmented or sequence plate OCR."""

    def __init__(self, network, secondary=None, legacy=None, route=None,
                 format_prior=True, threshold=0.7):
        self.net = network
        self.secondary = secondary
        self.legacy = None
        self.format_prior = format_prior
        self.threshold = threshold
        if route is not None:
            lo, hi = map(float, route)
            if legacy is None or not lo <= hi:
                raise ValueError("route needs a legacy OCR and (low, high) with low <= high")
            route = (lo, hi)
        self.route = route
        if legacy is not None:
            if (
                network.cfg.get("decoder") != "ua_cnn"
                or legacy.cfg.get("decoder") != "ua_cnn"
                or network.cfg.get("slots") != "LLDDDDLL"
                or legacy.cfg.get("slots") != "DDDDDLL"
                or network.cfg.get("size") != legacy.cfg.get("size")
            ):
                raise ValueError("UA auto format requires LLDDDDLL and DDDDDLL CNNs")
            self.legacy = PlateOCR(legacy)
        if secondary is not None and (
            network.cfg["decoder"] != "ua_cnn"
            or any(
                network.cfg.get(k) != secondary.cfg.get(k)
                for k in ("decoder", "alphabet", "size", "slots", "preprocessing")
            )
        ):
            raise ValueError("Voting requires compatible UA CNN manifests")

    def recognize_batch(self, crops):
        """Run one batched pass over crops or segmented glyphs."""
        cfg = self.net.cfg
        alphabet = cfg["alphabet"]
        if cfg["decoder"] == "ctc" and cfg.get("preprocessing") == "sequence_tensor":
            from .standard import sequence_tensor

            rows = [sequence_tensor(crop) for crop in crops]
            valid = [row for row in rows if row is not None]
            from .cnn import ensemble, perspective

            if cfg.get("perspective_retry"):
                outputs = perspective(self.net, valid)
            elif cfg.get("views") == 5:
                outputs = ensemble(self.net, valid)
            else:
                outputs = iter(self.net.run(valid)) if valid else iter(())
            return [
                weighted_ctc(
                    next(outputs)[0],
                    alphabet,
                    alphabet.index(cfg["pad"]),
                    cfg.get("blank_weight", 1.0),
                    cfg.get("beam", 0),
                )
                if row is not None
                else ("", [], [])
                for row in rows
            ]
        if cfg["decoder"] == "ua_cnn":
            from .standard import sequence_tensor

            rows = [sequence_tensor(crop) for crop in crops]
            if self.legacy is None:
                return self._read_rows(crops, rows)
            if self.route is not None:
                return self._routed(crops, rows)
            return self._both(crops, rows)
        if cfg["decoder"] == "ua_sequence":
            from .standard import predict_sequence

            return predict_sequence(crops, self.net)
        if cfg["decoder"] == "ua_standard":
            from .standard import predict_standard

            return predict_standard(crops, self.net)
        return self._generic(crops)

    def _routed(self, crops, rows):
        """Pick the format from one cheap view per network; read both only if unclear."""
        lo, hi = self.route
        valid = [i for i, row in enumerate(rows) if row is not None]
        modern = list(self.net.run([rows[i] for i in valid])) if valid else []
        legacy = list(self.legacy.net.run([rows[i] for i in valid])) if valid else []
        groups: dict[str, list[int]] = {"modern": [], "legacy": [], "both": []}
        for i, m, lg in zip(valid, modern, legacy, strict=True):
            margin = ua_prefix_margin(m[0], lg[0])
            groups["modern" if margin > hi else "legacy" if margin < lo else "both"].append(i)
        out = [("", [], [])] * len(rows)
        readers = {"modern": self._read_rows, "legacy": self.legacy._read_rows, "both": self._both}
        for key, indices in groups.items():
            if indices:
                results = readers[key]([crops[i] for i in indices], [rows[i] for i in indices])
                for i, result in zip(indices, results, strict=True):
                    out[i] = result
        return out

    def _both(self, crops, rows):
        """Read with both generation-specific networks and choose by prefix evidence."""
        from .cnn import ensemble

        valid = [i for i, row in enumerate(rows) if row is not None]
        views = [rows[i] for i in valid]
        first = list(ensemble(self.net, views))
        legacy = dict(zip(valid, (p[0] for p in ensemble(self.legacy.net, views)), strict=True))
        margins = [0.0] * len(rows)
        for i, (p,) in zip(valid, first, strict=True):
            margins[i] = ua_prefix_margin(p, legacy[i])
        modern = self._read_rows(crops, rows, first)
        # Rereading a 1995 text costs over 100 views. Skip it where the modern text is sure and preferred.
        older = [decode(legacy[i], self.legacy.net.cfg["alphabet"]) if i in legacy else ("", [], [])
                 for i in range(len(rows))]
        unsure = [i for i in valid if margins[i] <= 0 or not modern[i][0]
                  or sum(modern[i][1]) / len(modern[i][1]) < SURE_MODERN]
        reread = self.legacy._read_rows([crops[i] for i in unsure], [rows[i] for i in unsure])
        for i, reading in zip(unsure, reread, strict=True):
            older[i] = reading
        prior = ua_format_prior() if self.format_prior else None
        return [
            choose_ua_format(m, l, gap, prior, self.threshold)
            for m, l, gap in zip(modern, older, margins, strict=True)
        ]

    def _generic(self, crops):
        """Glyph segmentation or a single fixed-size sequence network."""
        cfg = self.net.cfg
        alphabet = cfg["alphabet"]
        if cfg["decoder"] == "glyph":
            parts = [glyphs(im) for im in crops]
            flat = [tile for group in parts for tile in group]
            outs = iter(self.net.run(flat)) if flat else iter(())
            return [decode([next(outs)[0] for _ in group], alphabet) for group in parts]
        batch = []
        for im in crops:
            im = (
                letterbox(im, cfg["size"])[0]
                if cfg.get("keep")
                else im.resize(cfg["size"], Image.Resampling.BILINEAR)
            )
            batch.append(tensor(im, cfg))
        result = []
        for output in self.net.run(batch):
            p = output[0].reshape(-1, len(alphabet)).astype(float)
            if cfg["format"] == "logits":
                p = np.exp(p - p.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
            blank = alphabet.index(cfg["pad"]) if "pad" in cfg else None
            result.append(
                decode(p, alphabet, blank, cfg["decoder"] == "ctc", cfg.get("beam", 0))
            )
        return result

    def _read_rows(self, crops, rows, first=None):
        """``first``: ensemble() outputs of the readable rows, if already computed."""
        cfg = self.net.cfg
        alphabet = cfg["alphabet"]
        valid = [row for row in rows if row is not None]
        if self.secondary is not None:
            from .cnn import vote

            paired = vote(self.net, self.secondary, valid)
            predictions = []
            for row in rows:
                if row is None:
                    predictions.append(("", [], []))
                    continue
                chosen, other = next(paired)
                text, scores, alts = decode(chosen, alphabet)
                if other is not None:
                    candidate = "".join(alphabet[j] for j in other.argmax(1))
                    if candidate != text and candidate not in alts:
                        alts.insert(0, candidate)
                predictions.append((text, scores, alts))
            return predictions
        if cfg.get("refine_rows") and "early_exit" in cfg:
            from .cnn import adaptive_rows

            outputs = adaptive_rows(self.net, valid, cfg["early_exit"])
        elif cfg.get("refine_rows"):
            from .cnn import refine_rows

            outputs = refine_rows(self.net, valid)
        elif cfg.get("perspective_retry"):
            from .cnn import perspective

            outputs = perspective(self.net, valid, first)
        elif cfg.get("views") == 5:
            from .cnn import ensemble

            outputs = ensemble(self.net, valid) if first is None else iter(first)
        else:
            outputs = iter(self.net.run(valid)) if valid else iter(())
        if cfg.get("retry_original"):
            from .cnn import retry_original

            originals = [
                crop for crop, row in zip(crops, rows, strict=True) if row is not None
            ]
            outputs = retry_original(
                self.net,
                originals,
                outputs,
                trim_vertical=cfg.get("trim_vertical", False),
                glyph_vote=cfg.get("glyph_vote", False),
            )
        return [
            decode(next(outputs)[0], alphabet) if row is not None else ("", [], [])
            for row in rows
        ]


def ua_prefix_margin(modern, legacy):
    """Compare top-two log odds where modern plates have letters and legacy plates digits."""

    def gap(p):
        top = np.sort(np.log(np.maximum(p[:2], 1e-30)), axis=1)
        return float((top[:, -1] - top[:, -2]).mean())

    return gap(modern) - gap(legacy)


_PRIOR = None


def ua_format_prior():
    """Load the bundled UA format selector (region-code priors and logistic weights)."""
    global _PRIOR
    if _PRIOR is None:
        import json
        from pathlib import Path

        _PRIOR = json.loads(
            (Path(__file__).parent / "models" / "ua_format_prior.json").read_text("utf-8")
        )
    return _PRIOR


def _code_logp(table, code):
    total = sum(table.values())
    return float(np.log((table.get(code, 0) + 0.5) / (total + 0.5 * 400)))


def ua_modern_probability(modern, legacy, margin, prior, threshold=0.7):
    """Logistic score that a crop is LLDDDDLL rather than DDDDDLL; > 0 means modern."""

    def mean(item):
        return float(np.log(np.maximum(item[1], 1e-12)).mean()) if item[1] else -30.0

    def rejected(item):
        return not item[0] or sum(item[1]) / max(1, len(item[1])) < threshold

    x = np.array([
        margin,
        mean(modern) - mean(legacy),
        _code_logp(prior["modern_prefix"], modern[0][:2]) if modern[0] else -12.0,
        _code_logp(prior["legacy_suffix"], legacy[0][5:]) if len(legacy[0]) == 7 else -12.0,
        float(rejected(modern)) - float(rejected(legacy)),
    ])
    z = (x - np.asarray(prior["mean"])) / np.asarray(prior["scale"])
    return float(z @ np.asarray(prior["weights"]) + prior["bias"])


def choose_ua_format(modern, legacy, margin, prior=None, threshold=0.7):
    """Trust clear prefix evidence, using whole-row scores for ambiguous prefixes.

    With ``prior`` (see ua_format_prior) a fitted selector that also weighs how common
    each reading's region code is replaces the fixed margin rule.
    """

    def score(item):
        return float(np.log(np.maximum(item[1], 1e-12)).mean()) if item[1] else -np.inf

    if prior is not None:
        prefer_legacy = ua_modern_probability(modern, legacy, margin, prior, threshold) <= 0
    else:
        prefer_legacy = margin < -2 or (margin <= 1 and score(legacy) > score(modern))
    if not modern[0] or not legacy[0]:
        return modern if modern[0] else legacy
    winner, other = (legacy, modern) if prefer_legacy else (modern, legacy)
    text, scores, alts = winner
    if other[0] != text:
        alts = [other[0], *[a for a in alts if a != other[0]]]
    return text, scores, alts
