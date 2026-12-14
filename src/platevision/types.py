import json
from dataclasses import dataclass, field, fields

import numpy as np

Box = tuple[int,int,int,int]


@dataclass
class Detection:
    bbox: Box
    confidence: float
    corners: list[tuple[float,float]] | None = None
    contour_estimated: bool = False


@dataclass
class PlateResult:
    text: str
    raw_text: str
    confidence: float
    detection_confidence: float
    recognition_confidence: float
    country: str | None
    country_confidence: float | None
    plate_type: str | None
    bbox: Box
    corners: list[tuple[float,float]] | None
    char_confidences: list[float]
    alternatives: list[str]
    corrected: bool
    processing_ms: float
    track_id: int | None = None
    crop: np.ndarray | None = field(default=None,repr=False,compare=False)

    @property
    def corrected_text(self) -> str:
        """Return the final text after optional correction."""
        return self.text

    def to_dict(self) -> dict:
        """Serialize metadata, excluding image pixels."""
        return {f.name:getattr(self,f.name) for f in fields(self) if f.name!="crop"} | {"corrected_text":self.text}

    def to_json(self) -> str:
        """Encode Unicode metadata."""
        return json.dumps(self.to_dict(),ensure_ascii=False)
