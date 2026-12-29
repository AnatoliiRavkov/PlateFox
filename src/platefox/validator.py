import json
import re
from pathlib import Path


class PlateValidator:
    """Apply conservative syntax rules only with explicit country evidence."""
    def __init__(self, country="auto", directory=None, extra=()):
        self.country = None if country=="auto" else country.upper()
        root = Path(directory) if directory else Path(__file__).parent/"countries"
        self.rules = {}
        for path in root.glob("*.json"):
            rule = json.loads(path.read_text(encoding="utf8"))
            # Formats marked explicit would overlap with other countries, so auto does not try them.
            if not rule.get("explicit") or rule["code"] == self.country or rule["code"] in extra:
                self.rules[rule["code"]] = rule
        if self.country and not re.fullmatch("[A-Z]{2}",self.country):
            raise ValueError("Expected alpha-2 country code")

    def classify(self, text):
        """Return a unique matching format or unknown."""
        matches = []
        for code,rule in self.rules.items():
            if self.country and code!=self.country:
                continue
            if rule.get("regions") and text[:2] not in rule["regions"]:
                continue
            for kind,pattern in rule["formats"].items():
                if re.fullmatch(pattern,text):
                    matches.append((code,kind))
        return matches[0] if len(matches)==1 else (self.country,None)

    def validate(self, raw, scores, alternatives):
        """Only accept one low-confidence substitution corroborated by OCR."""
        code,kind = self.classify(raw)
        if kind or not self.country:
            return raw,code,kind
        candidates = set()
        for i,(char,p) in enumerate(zip(raw,scores)):
            if p>=.65:
                continue
            for pair in ("0O","1I","2Z","5S","6G","8B","4A"):
                if char in pair:
                    candidate = raw[:i]+pair.replace(char,"")+raw[i+1:]
                    if candidate in alternatives and self.classify(candidate)[1]:
                        candidates.add(candidate)
        if len(candidates)==1:
            text = candidates.pop()
            return text,*self.classify(text)
        return raw,code,None
