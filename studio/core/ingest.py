"""Getting a source video in: an uploaded file, or a URL.

URLs: platform links (YouTube, Vimeo, ...) need yt-dlp (free, local) and go through Clipsmith's
downloader. A direct link to a media file (.mp4/.mov/.webm/.mkv/.m4a/.mp3) is downloaded with
requests. Only clip videos you own or have permission to use.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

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
            with requests.get(url, stream=True, timeout=60) as r:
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
