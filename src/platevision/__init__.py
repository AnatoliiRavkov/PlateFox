"""Compatibility imports for applications migrating to PlateFox."""

import sys
from importlib import import_module

from platefox import Detection, PlateRecognizer, PlateResult
from platefox import __version__ as __version__

__all__ = ["Detection", "PlateRecognizer", "PlateResult"]

# Share class identity, module state and caches with the canonical package.
for _name in (
    "benchmark",
    "cli",
    "cnn",
    "compact_glyphs",
    "contours",
    "cyrillic",
    "detector",
    "fields",
    "geometry",
    "hub",
    "model_manager",
    "ocr",
    "preprocessing",
    "recognizer",
    "runtime",
    "stacked",
    "standard",
    "stream",
    "tracker",
    "types",
    "validator",
):
    _module = import_module(f"platefox.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
