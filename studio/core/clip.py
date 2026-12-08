"""Module 1: prompt-driven clipping.

instruction ("2 vertical clips about fuel costs, 20-40 s, with a voiceover intro")
  -> prompt.parse_clip_instruction
  -> transcript (uploaded subtitles / faster-whisper)            core/transcript.py
  -> loudness + sentence-aligned candidate windows               Clipsmith select.generate_candidates
  -> re-rank by how well each window matches the prompt          rank_by_prompt (+ local LLM if on)
  -> boundary snapping, reframing, word-by-word captions, MP4    Clipsmith snap_moments + render_clips
  -> optional spoken intro (local TTS) mixed over the opening    add_voiceover
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

from . import llm
from .env import StudioError
from .prompt import parse_clip_instruction
from .transcript import get_transcript
from .tts import synthesize


def _stem(w: str) -> str:
    w = w.lower().strip(".,!?;:'\"()")
    for suf in ("ing", "ers", "er", "ies", "es", "ed", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def relevance(text: str, topics: list[str], boost: list[str], df: Counter, n_docs: int) -> float:
    """TF-IDF-style match between a window's text and the prompt's topic words (0..1-ish)."""
    if not topics and not boost:
        return 0.0
    toks = [_stem(t) for t in re.findall(r"[A-Za-z][A-Za-z'\-]+", text)]
    tf = Counter(toks)
    score = 0.0
    for t in topics:
        s = _stem(t)
        idf = math.log((n_docs + 1) / (df.get(s, 0) + 1)) + 1
        score += min(tf.get(s, 0), 4) * idf
    for t in boost:
        score += 0.4 * min(tf.get(_stem(t), 0), 3)
    # Full topic phrase appearing verbatim counts extra.
    return score / max(1.0, math.sqrt(len(toks)))


def rank_by_prompt(cands: list[dict], spec: dict) -> list[dict]:
    docs = [{_stem(t) for t in re.findall(r"[A-Za-z][A-Za-z'\-]+", c["text"])} for c in cands]
    df = Counter(t for d in docs for t in d)
    rels = [relevance(c["text"], spec["topics"], spec["boost_words"], df, len(cands)) for c in cands]
    phrase = spec.get("topic", "").lower()
    if phrase and len(phrase.split()) > 1:
        rels = [r + (1.5 if phrase in c["text"].lower() else 0) for r, c in zip(rels, cands)]
    # A clip that opens on the topic hooks better than one that drifts into it.
    tstems = {_stem(t) for t in spec["topics"]}
    rels = [r * (1.35 if tstems & {_stem(x) for x in c.get("first", "").split()} else 1.0)
            for r, c in zip(rels, cands)]
    hi_r = max(rels) if rels else 0
    raws = [c["raw"] for c in cands]
    lo, hi = min(raws), max(raws)
    for c, r in zip(cands, rels):
        q = (c["raw"] - lo) / (hi - lo) if hi > lo else 1.0
        rn = r / hi_r if hi_r > 0 else 0.0
        c["prompt_match"] = round(rn, 3)
        c["rank"] = (0.7 * rn + 0.3 * q) if hi_r > 0 else q
    return sorted(cands, key=lambda c: -c["rank"])


def llm_rerank(cands: list[dict], spec: dict, log=print) -> list[dict]:
    """Let a local LLM reorder the top candidates for the instruction (optional)."""
    top = cands[:12]
    listing = "\n".join(f"[{i}] ({c['end'] - c['start']:.0f}s) {c['text'][:600]}" for i, c in enumerate(top))
    prompt = (f"Instruction from the video owner: {spec['instruction']}\n\nCandidate clips:\n{listing}\n\n"
              f"Return JSON {{\"order\": [ids best first]}} with the {spec['count']} candidates that best "
              "follow the instruction and work as stand-alone short videos.")
    try:
        order = llm.parse_json(llm.chat(prompt)).get("order", [])
        ids = [int(i) for i in order if str(i).isdigit() and int(i) < len(top)]
    except Exception as e:  # noqa: BLE001 - the rule-based order stands
        log(f"Local LLM re-rank skipped ({e})")
        return cands
    seen = set(ids)
    log(f"Local LLM re-ranked candidates: {ids}")
    return [top[i] for i in ids] + [c for i, c in enumerate(top) if i not in seen] + cands[12:]


def all_windows(transcript: dict, loud: dict, cfg: dict) -> list[dict]:
    """Every sentence-aligned window between min and max seconds, scored with Clipsmith's
    heuristic weights. Unlike generate_candidates() there is no non-maximum suppression, so a
    window that matches the prompt is never dropped for overlapping a louder one."""
    from clipper.select import HEURISTIC_WEIGHTS, _sentences, window_features
    from clipper.signals import SignalView
    from clipper.topics import TopicView, build_topics
    from clipper.transcribe import all_words
    words = all_words(transcript)
    if not words:
        raise StudioError("No speech found in the transcript.")
    sents = _sentences(words)
    tv = TopicView(build_topics([" ".join(w["word"] for w in words[a:b + 1]) for a, b in sents],
                                [words[b]["end"] for _, b in sents], cfg, method="tfidf"))
    sv = SignalView(None)
    out = []
    lo_s, hi_s = float(cfg["min_seconds"]), float(cfg["max_seconds"])
    spans = []  # every (first sentence, last sentence) pair that fits the length range
    for k, (si, _) in enumerate(sents):
        for _, ej in sents[k:]:
            d = words[ej]["end"] - words[si]["start"]
            if d > hi_s:
                break
            if d >= lo_s:
                spans.append((si, ej, sents[k]))
    for si, ei, first in spans:
        f = window_features(words, si, ei, loud, sv, tv)
        out.append({"start": words[si]["start"], "end": words[ei]["end"],
                    "raw": sum(HEURISTIC_WEIGHTS[k] * v for k, v in f.items()),
                    "text": " ".join(w["word"] for w in words[si:ei + 1]),
                    "first": " ".join(w["word"] for w in words[first[0]:first[1] + 1])})
    if not out:
        raise StudioError(f"No stretch of speech between {cfg['min_seconds']:.0f} and {cfg['max_seconds']:.0f} "
                          "seconds was found. Ask for a shorter clip length.")
    lo, hi = min(c["raw"] for c in out), max(c["raw"] for c in out)
    for c in out:
        c["score"] = round(1 + 9 * ((c["raw"] - lo) / (hi - lo) if hi > lo else 1), 1)
    return out


def _overlap(a: dict, b: dict, margin: float = 1.0) -> bool:
    return a["start"] < b["end"] + margin and b["start"] < a["end"] + margin


def pick(cands: list[dict], n: int) -> list[dict]:
    picked: list[dict] = []
    for c in cands:
        if any(_overlap(c, p) for p in picked):
            continue
        picked.append(c)
        if len(picked) == n:
            break
    return sorted(picked, key=lambda c: c["start"])


def _title(text: str, topics: list[str]) -> str:
    """Headline: the earliest of the first sentences that names the topic (or asks a question)."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())[:4]
    tst = {_stem(t) for t in topics}

    def score(i_s):
        i, s = i_s
        hits = len(tst & {_stem(x) for x in s.split()})
        return hits * 2 + ("?" in s) - i * 1.2 - abs(len(s.split()) - 8) * 0.05
    best = max(enumerate(sents), key=score, default=(0, text))[1] if sents else text
    best = re.sub(r"^(?:(?:now|so|okay|ok|well|and|but|first|second|third|next|finally|also)\b[,\s]+)+", "",
                  best.strip(), flags=re.I)
    words = re.sub(r"[^\w\s'?!$%-]", "", best).split()
    words = words[:8]
    while len(words) > 3 and words[-1].lower() in {"but", "and", "or", "the", "a", "an", "of", "to", "is", "so", "for"}:
        words.pop()
    t = " ".join(words)
    return (t[:1].upper() + t[1:]) if t else "Clip"


def studio_cfg(spec: dict, folder: Path) -> dict:
    from clipper.config import load_config
    cfg = load_config(cwd=folder)
    horizontal = spec["aspect"] == "16:9"
    cfg.update({"aspect": spec["aspect"], "min_seconds": spec["min_seconds"], "max_seconds": spec["max_seconds"],
                "reframe": "face" if spec["reframe"] == "auto" else spec["reframe"],
                "clips_per_video": spec["count"]})
    cfg.setdefault("captions", {})
    cfg["captions"]["enabled"] = bool(spec["captions"])
    if horizontal:  # sizes in Clipsmith are pixels of a 1080-wide frame; tone down for 1920x1080
        cfg["captions"]["font_size"] = 58
        cfg["captions"]["position_y"] = 0.84
    cfg.setdefault("headline", {})
    cfg["headline"]["enabled"] = bool(spec["headline"])
    if horizontal:
        cfg["headline"]["font_size"] = 46
    cfg.setdefault("video", {})["encoder"] = "libx264"
    return cfg


def add_voiceover(clip: Path, text: str, out: Path, voice: str = "male", log=print) -> float:
    """Speak `text` over the start of the clip, with the original audio ducked underneath."""
    vo = synthesize(text, out.with_suffix(".vo.wav"), voice=voice)
    d = vo.duration
    fg = (f"[0:a]volume='if(lt(t,{d + 0.3:.2f}),0.18,1)':eval=frame[a0];"
          f"[1:a]adelay=150|150,volume=1.6,apad[a1];[a0][a1]amix=inputs=2:duration=first:normalize=0,"
          f"alimiter=limit=0.95[a]")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip), "-i", str(vo.wav),
                    "-filter_complex", fg, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", str(out)],
                   check=True, capture_output=True, timeout=600)
    vo.wav.unlink(missing_ok=True)
    log(f"Voiceover intro added ({d:.1f}s, {vo.engine}): \"{text}\"")
    return d


def run_clip(source: Path, instruction: str, folder: Path, subtitles: Path | None = None, log=print) -> dict:
    """Make clips from `source` following `instruction`. Returns a summary dict."""
    from clipper.audio import compute_loudness, extract_wav
    from clipper.download import get_video
    from clipper.render import render_clips
    from clipper.select import snap_moments
    from clipper.transcribe import all_words
    from clipper.util import ClipperError, write_json
    from clipper.util import log as clog

    spec = parse_clip_instruction(instruction)
    log(f"Instruction understood as: {json.dumps({k: v for k, v in spec.items() if k != 'instruction'})}")
    folder.mkdir(parents=True, exist_ok=True)
    clog.set_folder(folder)
    try:
        cfg = studio_cfg(spec, folder)
        meta = get_video(str(source), folder, cfg, None, None)
        tr, how = get_transcript(meta, folder, cfg, subtitles, log=log)
        log(f"Transcript source: {how}")
        wav = extract_wav(meta, folder)
        loud = compute_loudness(wav, folder, meta["window"][0])
        words = all_words(tr)
        cands = all_windows(tr, loud, cfg)
        log(f"{len(cands)} candidate windows between {spec['min_seconds']:.0f} and {spec['max_seconds']:.0f}s")
        groups = spec.get("topic_groups") or []
        if len(groups) > 1 and spec["count"] > 1:
            # Several sub-topics: each clip focuses on one of them, in turn, then the rest by overall match.
            chosen = []
            for k in range(spec["count"]):
                sub = dict(spec, topics=groups[k % len(groups)], topic="")
                ranked = rank_by_prompt([dict(c) for c in cands], sub)
                nxt = next((c for c in ranked if not any(_overlap(c, o) for o in chosen)), None)
                if nxt is None:
                    break
                nxt["focus"] = groups[k % len(groups)]
                chosen.append(nxt)
                log(f"Clip {k + 1} focus: {' '.join(groups[k % len(groups)])}")
            chosen = sorted(chosen, key=lambda c: c["start"])
        else:
            ranked = rank_by_prompt(cands, spec)
            if llm.available():
                ranked = llm_rerank(ranked, spec, log)
            chosen = pick(ranked, spec["count"])
        if spec["topics"] and chosen and max(c["prompt_match"] for c in chosen) == 0:
            log(f"WARNING: nothing in the transcript matched '{spec['topic']}'; using the strongest moments instead.")
        moments = []
        for c in chosen:
            moments.append({"start": c["start"], "end": c["end"], "title": _title(c["text"], c.get("focus") or spec["topics"]),
                            "score": c["score"], "prompt_match": c["prompt_match"],
                            "reason": f"prompt match {c['prompt_match']:.2f}, clip strength {c['score']}/10",
                            "captions": [c["text"][:140]]})
        clean, warns = snap_moments(moments, words, cfg, meta["window"], n=spec["count"])
        for w in warns:
            log("note: " + w)
        if not clean:
            raise StudioError("No clip survived boundary snapping; try a wider length range.")
        write_json(folder / "moments.json", clean)
        try:
            results = render_clips(meta, clean, words, folder, cfg)
        except ClipperError:
            raise  # encode/ffmpeg failures: report them, don't hide them behind a second render
        except Exception as e:  # noqa: BLE001 - face detector errors (cv2 etc.); blur always works
            if cfg["reframe"] != "face":
                raise
            log(f"Face framing failed ({type(e).__name__}: {str(e)[:160]}); rendering with blur framing.")
            cfg["reframe"] = "blur"
            results = render_clips(meta, clean, words, folder, cfg)
    except ClipperError as e:
        raise StudioError(str(e)) from e
    outputs = []
    for r in results:
        f = folder / r["file"]
        if spec["voiceover"]:
            final = f.with_name(f.stem + "_vo.mp4")
            add_voiceover(f, r.get("headline") or r["title"], final, log=log)
            f.unlink()
            final.rename(f)
        outputs.append({"file": str(f.relative_to(folder)), "srt": r["srt"], "title": r["title"],
                        "start": round(r["start"], 2), "end": round(r["end"], 2), "duration": r["duration"],
                        "width": r["width"], "height": r["height"], "reframe": r["reframe"],
                        "reason": r.get("reason", ""), "voiceover": spec["voiceover"]})
    summary = {"module": "clip", "spec": spec, "transcript": how, "outputs": outputs}
    write_json(folder / "result.json", summary)
    return summary
