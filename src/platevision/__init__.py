"""Compatibility imports for applications migrating to PlateFox."""

from importlib import import_module
import sys

from platefox import Detection, PlateRecognizer, PlateResult, __version__ as __version__

__all__ = ["PlateRecognizer", "PlateResult", "Detection"]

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
