"""Module 2: prompt-driven original video creation (the MoneyPrinterTurbo / PurffleShorts flow,
rebuilt to run fully offline).

instruction -> script (your own 'Script:' text, a local LLM, or the offline writer)
            -> voiceover with word timings (local TTS)                      core/tts.py
            -> one visual per scene (your media, Pexels if approved, generated cards)
            -> word-by-word captions (Clipsmith's caption renderer)
            -> MP4 (+ .srt, script.json)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from . import llm
from .env import StudioError
from .prompt import parse_create_instruction
from .tts import speakable, split_sentences, synthesize
from .visuals import IMAGE_EXT, VIDEO_EXT, pexels_video, scene_card, still_segment, video_segment

WORDS_PER_SECOND = 2.4   # local voices speak a little slower than people do
SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080), "4:5": (1080, 1350)}

# MoneyPrinterTurbo's script brief (app/services/llm.py build_script_prompt), adapted to return
# scenes with an on-screen headline and a stock-footage search term per scene.
LLM_SCRIPT_PROMPT = """# Role: Video Script Generator
Write the narration for a short {style} video.
Subject: {subject}
Target length: about {words} spoken words ({seconds:.0f} seconds).
{points}{cta}Rules:
1. Open with a strong one-sentence hook. No greetings, no "welcome to this video".
2. Plain spoken English, short sentences, no markdown, no stage directions, no emoji.
3. Only state things that are true and general; do not invent statistics.
4. Split the narration into 4 to 7 scenes.
Return JSON: {{"title": "...", "scenes": [{{"narration": "...", "headline": "3-6 word on-screen text",
"search": "1-3 word stock footage term"}}]}}"""


def _cap(s: str) -> str:
    s = s.strip()
    return s[:1].upper() + s[1:]


def _short(text: str, n: int = 6) -> str:
    words = re.sub(r"[^\w\s'$%&-]", "", text).split()
    return " ".join(words[:n])


def offline_script(spec: dict) -> dict:
    """A structured script from the instruction alone (no AI service). It only restates what the
    user asked for, so it never invents facts; a local LLM or your own Script: text reads better."""
    subj = spec["subject"].strip().rstrip(".")
    subj_l = subj[:1].lower() + subj[1:]
    pts = spec["points"]
    budget = int(spec["seconds"] * WORDS_PER_SECOND)
    scenes = []
    hooks = {"listicle": f"Want to get better at {subj_l}? Start here.",
             "story": f"This is the story of {subj_l}.",
             "promo": f"If {subj_l} matters to you, keep watching.",
             "explainer": f"Here is {subj_l}, explained in under a minute."}
    if re.match(r"(how|why|what|when|where)\b", subj_l):
        hooks["explainer"] = f"{_cap(subj_l)}? Here is the short answer."
    support = ["It is one of the simplest places to start.",
               "This is where time and money quietly slip away.",
               "Get this right and the rest gets easier.",
               "Make it a weekly habit, not a one-off fix.",
               "Track it, and you will see exactly what is working.",
               "Small changes here add up fast."]
    scenes.append({"narration": hooks.get(spec["style"], hooks["explainer"]), "headline": _cap(subj)})
    if pts:
        scenes.append({"narration": f"Here are {len(pts) if len(pts) > 1 else 'the'} moves that make the biggest difference.",
                       "headline": f"{len(pts)} moves that matter" if len(pts) > 1 else "The move that matters"})
        ords = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth"]
        for i, p in enumerate(pts):
            o = "Finally" if i == len(pts) - 1 and len(pts) > 2 else ords[i]
            scenes.append({"narration": f"{o}, {p}.", "headline": _cap(p), "support": support[i % len(support)]})
    else:
        scenes += [
            {"narration": f"Most people only see the surface of {subj_l}.", "headline": "Look closer"},
            {"narration": "The details are where the real difference is made.", "headline": "The details matter",
             "support": support[1]},
            {"narration": "Small, steady improvements add up faster than you think.", "headline": "Small steps add up",
             "support": support[3]},
        ]
    close = spec["cta"] or "Follow for more like this."
    scenes.append({"narration": _cap(close.rstrip(".!")) + ".", "headline": _short(close, 6) or "Follow for more"})
    # Fit the time budget: add the supporting line to scenes while there is room for it.
    used = sum(len(sc["narration"].split()) for sc in scenes)
    for sc in scenes:
        extra = sc.pop("support", None)
        if extra and used + len(extra.split()) <= budget:
            sc["narration"] += " " + extra
            used += len(extra.split())
    if used < budget * 0.7 and spec["cta"]:
        scenes.insert(-1, {"narration": "Start with one of these this week, and build from there.",
                           "headline": "Start this week"})
    return {"title": _cap(subj), "scenes": scenes, "writer": "offline template"}


def script_from_text(text: str, spec: dict) -> dict:
    sents = split_sentences(text)
    per = 2 if len(sents) > 6 else 1
    scenes = []
    for i in range(0, len(sents), per):
        nar = " ".join(sents[i:i + per])
        scenes.append({"narration": nar, "headline": _short(sents[i], 6)})
    return {"title": _cap(spec["subject"]), "scenes": scenes, "writer": "your script"}


def llm_script(spec: dict, log=print) -> dict | None:
    pts = ("Cover these points: " + "; ".join(spec["points"]) + "\n") if spec["points"] else ""
    cta = f"End with this call to action: {spec['cta']}\n" if spec["cta"] else ""
    prompt = LLM_SCRIPT_PROMPT.format(style=spec["style"], subject=spec["subject"],
                                      words=int(spec["seconds"] * WORDS_PER_SECOND), seconds=spec["seconds"],
                                      points=pts, cta=cta)
    try:
        data = llm.parse_json(llm.chat(prompt))
        scenes = [{"narration": str(s["narration"]).strip(), "headline": str(s.get("headline") or "")[:60],
                   "search": str(s.get("search") or "")} for s in data.get("scenes", []) if s.get("narration")]
        if scenes:
            return {"title": str(data.get("title") or spec["subject"]), "scenes": scenes, "writer": "local LLM"}
    except Exception as e:  # noqa: BLE001
        log(f"Local LLM script failed ({e}); using the offline writer.")
    return None


def write_script(spec: dict, log=print) -> dict:
    if spec["script"]:
        return script_from_text(spec["script"], spec)
    if llm.available():
        s = llm_script(spec, log)
        if s:
            return s
    return offline_script(spec)


def _scene_bounds(scenes: list[dict], sentences: list[dict], total: float) -> list[tuple[float, float]]:
    """Start/end of each scene on the voice timeline (scenes own whole sentences)."""
    counts = [len([s for s in (speakable(x) for x in split_sentences(sc["narration"])) if re.search(r"\w", s)])
              for sc in scenes]
    bounds, i = [], 0
    for c in counts:
        first = sentences[i]["start"] if i < len(sentences) else total
        i += c
        bounds.append(first)
    out = []
    for k, a in enumerate(bounds):
        b = bounds[k + 1] if k + 1 < len(bounds) else total
        out.append((0.0 if k == 0 else a, b))
    return out


def run_create(instruction: str, folder: Path, media: list[Path] | None = None, log=print) -> dict:
    from clipper.captions import build_ass, build_srt
    from clipper.config import load_config

    spec = parse_create_instruction(instruction)
    log(f"Instruction understood as: {json.dumps({k: v for k, v in spec.items() if k != 'instruction'})}")
    folder.mkdir(parents=True, exist_ok=True)
    work = folder / "work"
    work.mkdir(exist_ok=True)
    size = SIZES[spec["aspect"]]
    w, h = size
    fps = 30

    script = write_script(spec, log)
    narration = " ".join(s["narration"] for s in script["scenes"])
    log(f"Script ({script['writer']}): {len(script['scenes'])} scenes, {len(narration.split())} words")
    (folder / "script.json").write_text(json.dumps(script, indent=2), encoding="utf-8")

    if spec["voiceover"]:
        speech = synthesize(narration, work / "voice.wav", voice=spec["voice"])
        log(f"Voiceover: {speech.duration:.1f}s with {speech.engine}")
        total = speech.duration + 0.8
        words, sentences = speech.words, speech.sentences
    else:  # silent video: time scenes by reading speed
        from ..vendor.purffle_timing import estimate_timings, tokenize
        total = max(spec["seconds"], len(narration.split()) / WORDS_PER_SECOND)
        toks = tokenize(narration)
        words = [{"word": x.text, "start": x.start, "end": x.end} for x in estimate_timings(toks, total)]
        sentences, t = [], 0.0
        for s in split_sentences(narration):
            n = len(s.split())
            sentences.append({"text": s, "start": t})
            t += total * n / max(1, len(toks))
        speech = None

    bounds = _scene_bounds(script["scenes"], sentences, total)
    media = [Path(m) for m in (media or []) if Path(m).suffix.lower() in VIDEO_EXT | IMAGE_EXT]
    orient = "portrait" if h > w else ("landscape" if w > h else "square")
    segs = []
    for i, (sc, (a, b)) in enumerate(zip(script["scenes"], bounds)):
        dur = max(0.5, b - a)
        seg = work / f"seg{i:02d}.mp4"
        src = media[i % len(media)] if media else None
        how = "generated card"
        if src is None and sc.get("search"):
            src = pexels_video(sc["search"], work / f"stock{i:02d}.mp4", orient)
            how = "Pexels" if src else how
        if src is not None and src.suffix.lower() in VIDEO_EXT:
            video_segment(src, dur, size, seg, fps)
            how = how if how == "Pexels" else f"your clip {src.name}"
        else:
            img = src if src is not None else scene_card(work / f"card{i:02d}.jpg", size, sc["headline"] or _short(sc["narration"]),
                                                          kicker=f"{i + 1:02d} / {len(script['scenes']):02d}", seed=i)
            if src is not None:
                how = f"your image {src.name}"
            still_segment(img, dur, size, seg, fps, zoom_in=i % 2 == 0)
        segs.append(seg)
        log(f"Scene {i + 1}: {dur:.1f}s, {how}")

    concat = work / "concat.txt"
    concat.write_text("".join(f"file '{s.name}'\n" for s in segs), encoding="utf-8")
    silent = work / "visuals.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                    concat.name, "-c", "copy", silent.name], check=True, capture_output=True, cwd=str(work), timeout=600)

    cfg = load_config(cwd=folder)
    cap = dict(cfg.get("captions") or {})
    if w > h:
        cap.update(font_size=56, position_y=0.86)
    slug = re.sub(r"[^a-z0-9]+", "-", script["title"].lower())[:40].strip("-") or "video"
    out = folder / f"{slug}_{spec['aspect'].replace(':', 'x')}.mp4"
    srt = out.with_suffix(".srt")
    srt.write_text(build_srt(words, total), encoding="utf-8")
    vf = "format=yuv420p"
    if spec["captions"]:
        (work / "captions.ass").write_text(build_ass(words, 0.0, total, cap, play_res=size), encoding="utf-8")
        vf = "subtitles=captions.ass,format=yuv420p"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", silent.name]
    if speech:
        cmd += ["-i", speech.wav.name, "-filter_complex",
                f"[0:v]{vf}[v];[1:a]apad,atrim=end={total:.3f},aresample=48000[a]", "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", f"[0:v]{vf}[v]",
                "-map", "[v]", "-map", "1:a"]
    cmd += ["-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(fps),
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out.resolve())]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(work), timeout=1800)
    if p.returncode:
        raise StudioError(f"Final render failed: {p.stderr.strip()[-500:]}")
    log(f"Rendered {out.name} ({w}x{h}, {total:.1f}s)")
    summary = {"module": "create", "spec": spec, "script": script,
               "outputs": [{"file": out.name, "srt": srt.name, "title": script["title"], "duration": round(total, 2),
                            "width": w, "height": h, "voice_engine": speech.engine if speech else None}]}
    (folder / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not (folder / "keep_work").exists():
        shutil.rmtree(work, ignore_errors=True)
    return summary
