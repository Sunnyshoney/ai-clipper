"""Paths, settings and the safety switches that keep the studio local, free and private."""
from __future__ import annotations

import ipaddress
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:  # makes Clipsmith's `clipper` package importable
    sys.path.insert(0, str(SCRIPTS))


class StudioError(Exception):
    """A failure with a message that can be shown to the user as-is."""


def data_dir() -> Path:
    d = Path(os.environ.get("STUDIO_DATA", REPO / "studio-data")).expanduser().resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


# --- Safety switches -------------------------------------------------------------------------
# Off unless the owner turns them on. Nothing in the studio can publish anywhere: there is no
# upload/publish code at all, only MP4 files to download.
def network_apis_approved() -> bool:
    """Free-but-online services (Pexels stock footage, Microsoft Edge voices, URL downloads via
    yt-dlp are separate). Off by default so a render never leaves the machine unasked."""
    return flag("STUDIO_ALLOW_NETWORK_APIS")


def remote_llm_approved() -> bool:
    """A non-local LLM endpoint may cost money, so it needs explicit approval."""
    return flag("STUDIO_ALLOW_REMOTE_LLM")


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host in {"localhost", "host.docker.internal"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False
