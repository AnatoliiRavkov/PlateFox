"""Pinned model profiles. No network requests during profile discovery."""

import json
from pathlib import Path

PROFILES = {
    "ua-nano": ("detector", "modern"),
    "ua-balanced": ("detector-large", "road"),
    "ua-accurate": ("detector", "road", "compact", "fields"),
    "ua-auto": ("detector-large", "road", "legacy", "square"),
    "ua-1995": ("detector", "legacy", "square"),
    "ua-dashcam": ("detector", "road"),
    "pl": ("detector-large", "polish"),
}
# Optional parts for the profiles above. Not usable as a model on their own.
EXTRAS = {"ua-transit": ("transit",), "ua-int8": ("detector-large-int8", "detector-int8", "road-int8")}
PACKAGES = {**PROFILES, **EXTRAS}


def catalog(profile: str) -> dict[str, dict]:
    """Load a fresh, release-pinned manifest for every profile component."""
    if profile not in PACKAGES:
        raise ValueError(f"Unknown PlateFox profile: {profile}")
    assets = json.loads(
        Path(__file__).with_name("ua-hub.json").read_text(encoding="utf8")
    )
    result = {role: assets[role] for role in PACKAGES[profile]}
    if profile == "ua-nano":
        result["modern"].pop("perspective_retry", None)
        result["modern"].pop("views", None)
    return result
