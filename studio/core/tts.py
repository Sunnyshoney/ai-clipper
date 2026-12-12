"""Voiceover: local, free text-to-speech with word timings.

Engines, in order of preference for `engine="auto"`:
  edge     Microsoft Edge neural voices (free, but online): only when the edge-tts package is
           installed AND STUDIO_ALLOW_NETWORK_APIS=1. Gives exact word boundaries.
  espeak   espeak-ng, if installed (local).
  flite    ffmpeg's built-in flite voices (local, always there when ffmpeg has --enable-libflite).

Each sentence is synthesised on its own, so sentence start/end times are exact; word times
inside a sentence are spread by PurffleShorts' estimate_timings (length + punctuation pauses).
"""
from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..vendor.purffle_timing import estimate_timings, tokenize
from .env import StudioError, network_apis_approved

SR = 24000
GAP = 0.22  # seconds of silence between sentences
FLITE_VOICES = {"female": "slt", "male": "rms"}
EDGE_VOICES = {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural"}


@dataclass
class Speech:
    wav: Path
    duration: float
    words: list[dict]          # [{"word", "start", "end"}] on the speech timeline
    sentences: list[dict]      # [{"text", "start", "end"}]
    engine: str


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise StudioError("ffmpeg is not installed.")
    return exe


@lru_cache(maxsize=1)
def flite_available() -> bool:
    try:
        out = subprocess.run([_ffmpeg(), "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20).stdout
        return bool(re.search(r"\bflite\b", out))
    except (OSError, subprocess.SubprocessError, StudioError):
        return False


def edge_available() -> bool:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        return False
    return network_apis_approved()


def engines() -> dict:
    return {"edge": edge_available(), "espeak": bool(shutil.which("espeak-ng")), "flite": flite_available()}


def pick_engine(engine: str = "auto") -> str:
    avail = engines()
    if engine != "auto":
        if not avail.get(engine):
            raise StudioError(f"Voice engine '{engine}' is not available here ({avail}).")
        return engine
    for name in ("edge", "espeak", "flite"):
        if avail[name]:
            return name
    raise StudioError("No text-to-speech engine found. Install espeak-ng or an ffmpeg build with libflite.")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Very long sentences are split at commas so captions and pacing stay natural.
        while len(p) > 220 and "," in p[:200]:
            cut = p[:200].rfind(",") + 1
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        out.append(p)
    return out


def speakable(text: str) -> str:
    """What the voice reads: emoji and markup removed, symbols spelled out."""
    t = re.sub(r"[\U0001F000-\U0001FAFF☀-➿]", "", text)
    t = t.replace("&", " and ").replace("%", " percent").replace("$", " dollars ")
    t = re.sub(r"[*_#`<>{}\[\]|~^]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _to_wav(src: Path, dst: Path) -> None:
    subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
                    "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)], check=True, capture_output=True, timeout=120)


def _flite(text: str, dst: Path, voice: str) -> None:
    txt = dst.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    # textfile= avoids escaping the text inside the filtergraph. Paths with ':' or '\' would need
    # escaping too, so run from the folder and pass just the file name.
    v = FLITE_VOICES.get(voice, voice if voice in {"kal", "kal16", "awb", "rms", "slt"} else "slt")
    subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"flite=textfile={txt.name}:voice={v}", "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5",
                    "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", dst.name],
                   check=True, capture_output=True, timeout=120, cwd=str(dst.parent))


def _espeak(text: str, dst: Path, voice: str) -> None:
    raw = dst.with_suffix(".raw.wav")
    v = "en-us+m3" if voice == "male" else "en-us+f3"
    # Text goes through stdin, never argv, so a line starting with "-" can't become an option.
    subprocess.run(["espeak-ng", "-v", v, "-s", "160", "-w", str(raw), "--stdin"], input=text.encode("utf-8"),
                   check=True, capture_output=True, timeout=120)
    _to_wav(raw, dst)


def _edge(text: str, dst: Path, voice: str) -> list[dict]:
    import edge_tts
    mp3 = dst.with_suffix(".mp3")
    marks: list[dict] = []

    async def go():
        comm = edge_tts.Communicate(text, EDGE_VOICES.get(voice, voice), boundary="WordBoundary")
        with open(mp3, "wb") as f:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    s = chunk["offset"] / 1e7
                    marks.append({"word": chunk["text"], "start": s, "end": s + chunk["duration"] / 1e7})
    asyncio.run(go())
    _to_wav(mp3, dst)
    return marks


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def _write(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(samples.astype(np.int16).tobytes())


def _trim(x: np.ndarray, thresh: int = 300) -> np.ndarray:
    """Cut leading/trailing silence (keeps 40 ms either side)."""
    idx = np.flatnonzero(np.abs(x) > thresh)
    if not len(idx):
        return x
    pad = int(0.04 * SR)
    return x[max(0, idx[0] - pad): idx[-1] + pad]


def synthesize(text: str, out_wav: Path, voice: str = "female", engine: str = "auto",
               rate: float = 1.0) -> Speech:
    """Speak `text` into out_wav (mono 24 kHz) and return word + sentence timings."""
    eng = pick_engine(engine)
    sents = [s for s in (speakable(x) for x in split_sentences(text)) if re.search(r"\w", s)]
    if not sents:
        raise StudioError("Nothing to say: the narration text is empty.")
    work = out_wav.parent / (out_wav.stem + "_parts")
    work.mkdir(parents=True, exist_ok=True)
    pieces, words, sentences, t = [], [], [], 0.0
    gap = np.zeros(int(GAP * SR), dtype=np.int16)
    for i, s in enumerate(sents):
        part = work / f"s{i:03d}.wav"
        marks: list[dict] = []
        if eng == "edge":
            marks = _edge(s, part, voice)
        elif eng == "espeak":
            _espeak(s, part, voice)
        else:
            _flite(s, part, voice)
        x = _read(part)
        if eng != "edge":
            x = _trim(x)
        if rate and abs(rate - 1.0) > 0.01:
            idx = np.arange(0, len(x), rate)
            x = np.interp(idx, np.arange(len(x)), x.astype(np.float32)).astype(np.int16)
        dur = len(x) / SR
        toks = tokenize(s)
        if marks and len(marks) == len(toks):
            timed = [{"word": tok, "start": round(t + m["start"], 3), "end": round(t + m["end"], 3)}
                     for tok, m in zip(toks, marks)]
        else:
            timed = [{"word": w.text, "start": round(t + w.start, 3), "end": round(t + w.end, 3)}
                     for w in estimate_timings(toks, dur, lead=0.03, tail=0.06)]
        words += timed
        sentences.append({"text": s, "start": round(t, 3), "end": round(t + dur, 3)})
        pieces += [x, gap]
        t += dur + GAP
    audio = np.concatenate(pieces[:-1]) if len(pieces) > 1 else pieces[0]
    _write(out_wav, audio)
    shutil.rmtree(work, ignore_errors=True)
    return Speech(out_wav, round(len(audio) / SR, 3), words, sentences, eng)
