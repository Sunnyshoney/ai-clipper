"""Visuals for original videos: the user's own media, optional Pexels stock (approval needed),
or generated scene cards (no network, no cost) animated with a slow Ken Burns move."""
from __future__ import annotations

import os
import random
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .env import StudioError, network_apis_approved

FONT_CANDIDATES = {
    True: ["/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf", "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
           "C:/Windows/Fonts/arialbd.ttf"],
    False: ["/usr/share/fonts/truetype/google-fonts/Poppins-Medium.ttf", "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf"],
}
# (top, bottom, accent) colour sets for generated cards.
PALETTES = [((14, 23, 52), (37, 99, 235), (250, 204, 21)), ((24, 10, 48), (147, 51, 234), (34, 211, 238)),
            ((6, 40, 38), (13, 148, 136), (253, 224, 71)), ((48, 12, 12), (220, 38, 38), (254, 240, 138)),
            ((15, 23, 42), (71, 85, 105), (56, 189, 248)), ((40, 20, 4), (234, 88, 12), (255, 255, 255))]
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES[bold] + FONT_CANDIDATES[not bold]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def _gradient(w: int, h: int, top, bottom) -> Image.Image:
    base = Image.new("RGB", (w, h), top)
    grad = Image.linear_gradient("L").resize((w, h)).rotate(0)
    return Image.composite(Image.new("RGB", (w, h), bottom), base, grad)


def scene_card(out: Path, size: tuple[int, int], title: str, kicker: str = "", seed: int = 0,
               brand: str = "") -> Path:
    """A clean title card: gradient, soft shapes, big wrapped headline. The lower third is kept
    clear (vertical) or the bottom band (horizontal) so burned-in captions never collide."""
    w, h = size
    rnd = random.Random(seed)
    top, bottom, accent = PALETTES[seed % len(PALETTES)]
    img = _gradient(w, h, top, bottom)
    shapes = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(shapes)
    for _ in range(6):
        r = rnd.randint(int(min(w, h) * 0.12), int(min(w, h) * 0.45))
        x, y = rnd.randint(-r // 2, w), rnd.randint(-r // 2, h)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(*accent, rnd.randint(18, 42)))
    shapes = shapes.filter(ImageFilter.GaussianBlur(min(w, h) // 18))
    img = Image.alpha_composite(img.convert("RGBA"), shapes)
    d = ImageDraw.Draw(img)
    vertical = h > w
    title = (title or "").strip()
    fs = int(w * (0.085 if vertical else 0.052))
    chars = 16 if vertical else 28
    lines = textwrap.wrap(title, chars)[:5]
    while len(lines) > 4 and fs > 30:
        fs, chars = int(fs * 0.88), chars + 3
        lines = textwrap.wrap(title, chars)[:5]
    f_title = font(fs, True)
    line_h = int(fs * 1.18)
    block_h = line_h * len(lines)
    y0 = int(h * (0.30 if vertical else 0.36)) - block_h // 2
    x0 = int(w * 0.08)
    if kicker:
        f_k = font(int(fs * 0.42), True)
        d.rounded_rectangle([x0, y0 - int(fs * 1.0), x0 + int(d.textlength(kicker, font=f_k)) + int(fs * 0.5),
                             y0 - int(fs * 0.35)], radius=int(fs * 0.18), fill=(*accent, 255))
        d.text((x0 + int(fs * 0.25), y0 - int(fs * 0.97)), kicker, font=f_k, fill=top)
    for i, ln in enumerate(lines):
        d.text((x0 + 4, y0 + i * line_h + 5), ln, font=f_title, fill=(0, 0, 0, 120))
        d.text((x0, y0 + i * line_h), ln, font=f_title, fill=(255, 255, 255, 255))
    bar_y = y0 + block_h + int(fs * 0.35)
    d.rounded_rectangle([x0, bar_y, x0 + int(w * 0.18), bar_y + max(6, fs // 9)], radius=4, fill=(*accent, 255))
    if brand:
        f_b = font(int(fs * 0.36), False)
        d.text((x0, int(h * (0.93 if not vertical else 0.95))), brand, font=f_b, fill=(255, 255, 255, 170))
    img.convert("RGB").save(out, quality=95)
    return out


def _ff(args: list[str], what: str) -> None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True,
                       timeout=900)
    if p.returncode:
        raise StudioError(f"{what} failed: {p.stderr.strip()[-400:]}")


def still_segment(image: Path, seconds: float, size: tuple[int, int], out: Path, fps: int = 30,
                  zoom_in: bool = True) -> Path:
    """Animate a still image with a slow push-in (or pull-out)."""
    w, h = size
    frames = max(1, int(round(seconds * fps)))
    z = "min(1+0.0009*on,1.12)" if zoom_in else "max(1.12-0.0009*on,1)"
    # Upscale first so zoompan has pixels to work with (avoids jitter).
    _ff(["-loop", "1", "-i", str(image), "-vf",
         f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase,crop={w * 2}:{h * 2},"
         f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps},"
         f"format=yuv420p", "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-an", str(out)], "Animating a scene image")
    return out


def video_segment(src: Path, seconds: float, size: tuple[int, int], out: Path, fps: int = 30) -> Path:
    """Fill the frame with the user's clip (cropped to fit), looped if it is too short."""
    w, h = size
    _ff(["-stream_loop", "-1", "-i", str(src), "-t", f"{seconds:.3f}", "-vf",
         f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an", str(out)], "Preparing a video clip")
    return out


def pexels_video(query: str, dest: Path, orientation: str) -> Path | None:
    """One stock clip from Pexels (free API key). Only with STUDIO_ALLOW_NETWORK_APIS=1."""
    key = os.environ.get("PEXELS_API_KEY", "")
    if not key or not network_apis_approved():
        return None
    import requests
    try:
        r = requests.get("https://api.pexels.com/videos/search", headers={"Authorization": key},
                         params={"query": query, "orientation": orientation, "per_page": 5}, timeout=30)
        r.raise_for_status()
        for v in r.json().get("videos", []):
            files = sorted((f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4"),
                           key=lambda f: abs((f.get("height") or 0) - 1920))
            if files:
                with requests.get(files[0]["link"], stream=True, timeout=120) as resp:
                    resp.raise_for_status()
                    with open(dest, "wb") as fh:
                        for chunk in resp.iter_content(1 << 20):
                            fh.write(chunk)
                return dest
    except Exception:  # noqa: BLE001 - fall back to generated cards
        return None
    return None
