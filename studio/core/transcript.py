"""Transcripts with word timings, in Clipsmith's format:
    {"segments": [{"start", "end", "text", "words": [{"word", "start", "end"}]}], ...}

Sources, in order:
  1. A subtitle file the user uploaded with the video (.srt / .vtt) — exact text.
  2. faster-whisper (local, free) through Clipsmith's transcribe(), when it is installed.
  3. A .srt/.vtt sitting next to the video file.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..vendor.purffle_timing import estimate_timings, tokenize
from .env import StudioError

_TS = r"(\d{1,2}:)?(\d{1,2}):(\d{2})[.,](\d{1,3})"


def _secs(m: re.Match) -> float:
    h = int((m.group(1) or "0:")[:-1] or 0)
    return h * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4).ljust(3, "0")) / 1000


def parse_subtitles(text: str) -> list[dict]:
    """SRT or WebVTT -> [{"start", "end", "text"}]."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        for i, ln in enumerate(lines):
            m = re.search(_TS + r"\s*-->\s*" + _TS, ln)
            if m:
                a = _secs(re.match(_TS, m.group(0)))
                b = _secs(re.search(_TS + r"\s*$", m.group(0).split("-->")[1].strip() + ""))
                body = " ".join(lines[i + 1:])
                body = re.sub(r"<[^>]+>|\{[^}]+\}", "", body).strip()
                if body and b > a:
                    cues.append({"start": a, "end": b, "text": body})
                break
    return cues


def cues_to_transcript(cues: list[dict], source: str) -> dict:
    segs = []
    for c in cues:
        toks = tokenize(c["text"])
        ws = estimate_timings(toks, c["end"] - c["start"], lead=0.02, tail=0.05)
        segs.append({"start": c["start"], "end": c["end"], "text": c["text"],
                     "words": [{"word": w.text, "start": round(c["start"] + w.start, 3),
                                "end": round(c["start"] + w.end, 3)} for w in ws]})
    if not segs:
        raise StudioError("The subtitle file has no usable cues.")
    return {"model": source, "backend": "subtitles", "language": "en", "offset": 0.0,
            "duration": segs[-1]["end"], "segments": segs}


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def sidecar_for(video: Path) -> Path | None:
    for ext in (".srt", ".vtt", ".en.srt", ".en.vtt"):
        p = video.with_name(video.stem + ext)
        if p.exists():
            return p
    return None


def get_transcript(meta: dict, folder: Path, cfg: dict, subtitles: Path | None = None,
                   log=print) -> tuple[dict, str]:
    """(transcript, how) for the prepared video. `meta` is Clipsmith's meta.json dict."""
    from clipper.util import write_json
    if subtitles:
        tr = cues_to_transcript(parse_subtitles(Path(subtitles).read_text(encoding="utf-8", errors="replace")),
                                f"subtitles:{Path(subtitles).name}")
        write_json(folder / "transcript.json", tr)
        log(f"Transcript from uploaded subtitles ({len(tr['segments'])} cues)")
        return tr, "uploaded subtitles"
    if whisper_available():
        from clipper.audio import extract_wav
        from clipper.transcribe import transcribe
        wav = extract_wav(meta, folder)
        a, b = meta["window"]
        tr = transcribe(wav, folder, cfg, a, b - a)
        return tr, f"faster-whisper ({tr.get('model')}, {tr.get('backend')})"
    side = sidecar_for(Path(meta["video"]))
    if side:
        tr = cues_to_transcript(parse_subtitles(side.read_text(encoding="utf-8", errors="replace")),
                                f"subtitles:{side.name}")
        write_json(folder / "transcript.json", tr)
        log(f"faster-whisper not installed; using {side.name} next to the video")
        return tr, f"sidecar subtitles ({side.name})"
    raise StudioError("Can't transcribe: faster-whisper is not installed here. Install it with "
                      "`pip install faster-whisper` (free, local), or upload a .srt/.vtt subtitle file "
                      "with the video.")
