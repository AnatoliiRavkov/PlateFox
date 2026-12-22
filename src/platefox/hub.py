"""Pinned model profiles. No network requests during profile discovery."""

import json
from pathlib import Path

PROFILES = {
    "ua-nano": ("detector", "modern"),
    "ua-balanced": ("detector", "modern"),
    "ua-accurate": ("detector", "modern", "compact", "fields"),
    "ua-auto": ("detector", "modern", "legacy"),
    "ua-1995": ("detector", "legacy"),
    "ua-dashcam": ("detector", "road"),
}


def catalog(profile: str) -> dict[str, dict]:
    """Load a fresh, release-pinned manifest for every profile component."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown PlateFox profile: {profile}")
    assets = json.loads(
        Path(__file__).with_name("ua-hub.json").read_text(encoding="utf8")
    )
    result = {role: assets[role] for role in PROFILES[profile]}
    if profile == "ua-nano":
        result["modern"].pop("perspective_retry", None)
        result["modern"].pop("views", None)
    return result
