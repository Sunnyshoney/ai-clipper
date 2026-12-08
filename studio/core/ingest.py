"""Getting a source video in: an uploaded file, or a URL.

URLs: platform links (YouTube, Vimeo, ...) need yt-dlp (free, local) and go through Clipsmith's
downloader. A direct link to a media file (.mp4/.mov/.webm/.mkv/.m4a/.mp3) is downloaded with
requests. Only clip videos you own or have permission to use.
"""
from __future__ import annotations

import ipaddress
import re
import shutil
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

from .env import StudioError

MEDIA_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".mp3", ".m4a", ".wav"}
SUB_EXT = {".srt", ".vtt"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_DOWNLOAD = 4 * 1024 ** 3  # 4 GB


def ytdlp_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return bool(shutil.which("yt-dlp"))


def safe_name(name: str, default: str = "upload") -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name or default).name).strip(" .") or default
    return stem[:120]


def check_public_url(url: str) -> None:
    """Refuse links to this machine or the local network (SSRF), unless STUDIO_ALLOW_PRIVATE_URLS=1."""
    from .env import flag
    if flag("STUDIO_ALLOW_PRIVATE_URLS"):
        return
    host = urlparse(url).hostname or ""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as e:
        raise StudioError(f"Can't resolve {host}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise StudioError(f"Links to local or private addresses ({host}) are blocked.")


def fetch_url(url: str, folder: Path, log=print) -> Path:
    """Download `url` into folder and return the local video path."""
    if not re.match(r"^https?://", url or "", re.I):
        raise StudioError("The link must start with http:// or https://")
    folder.mkdir(parents=True, exist_ok=True)
    ext = Path(urlparse(url).path).suffix.lower()
    if ext in MEDIA_EXT:
        import requests
        dst = folder / f"source{ext}"
        log(f"Downloading {url}")
        try:
            for _ in range(6):  # follow redirects by hand so every hop is checked
                check_public_url(url)
                r = requests.get(url, stream=True, timeout=60, allow_redirects=False)
                if r.is_redirect:
                    url = urljoin(url, r.headers.get("Location", ""))
                    r.close()
                    continue
                break
            else:
                raise StudioError("Too many redirects.")
            with r:
                r.raise_for_status()
                size = 0
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        size += len(chunk)
                        if size > MAX_DOWNLOAD:
                            raise StudioError("That file is larger than 4 GB.")
                        f.write(chunk)
        except StudioError:
            raise
        except Exception as e:  # noqa: BLE001
            raise StudioError(f"Couldn't download the file: {e}") from e
        return dst
    check_public_url(url)
    if not ytdlp_available():
        raise StudioError("This link needs yt-dlp to download (pip install yt-dlp). "
                          "Or upload the video file directly.")
    from clipper.download import get_video
    from clipper.util import ClipperError
    try:
        meta = get_video(url, folder, {"max_height": 1080}, None, None)
    except ClipperError as e:
        raise StudioError(str(e)) from e
    return Path(meta["video"])
