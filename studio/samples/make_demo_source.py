"""Build a ~2.5-minute talk video (16:9, voice + slides + waveform) with a matching .srt, to use as
the source for the clipping sample. Everything is generated locally, so there are no rights issues.

    python -m studio.samples.make_demo_source OUT_DIR
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ..core.tts import synthesize
from ..core.visuals import scene_card

SECTIONS = [
    ("Welcome", "Welcome back to the small fleet show. Today we are talking about the money that leaks out of a "
                "trucking business without anyone noticing. I run through four areas, and you can jump to the one you "
                "care about. Let's get into it."),
    ("Deadhead miles", "Let's start with deadhead miles. A deadhead mile is any mile your truck drives without a "
                       "paying load. The truck still burns fuel. The driver still gets paid. The tires still wear out. "
                       "For a lot of small fleets, deadhead is the single biggest hidden cost on the books. "
                       "The fix is planning the next load before you deliver the current one, so the truck never sits "
                       "empty waiting for a call."),
    ("Fuel costs", "Now, fuel costs. Fuel is the line item everyone watches, but most owners only look at the price "
                   "per gallon. The real number is cost per mile. Idling, speed and empty running all push it up. "
                   "Drop your cruising speed by a few miles an hour and your fuel cost per mile goes down noticeably. "
                   "Pair that with fewer empty miles and the savings stack on top of each other."),
    ("Driver retention", "Third, driver retention. Replacing a driver is expensive. You pay for recruiting, "
                         "onboarding and the loads you cannot cover while the seat is empty. Drivers stay when they get "
                         "home on time and get paid on time. Predictable routes do more for retention than a "
                         "one-time bonus ever will."),
    ("Wrap-up", "So here is the wrap-up. Cut deadhead with better load planning. Watch fuel cost per mile, not "
                "price per gallon. And keep your drivers by making their week predictable. Thanks for watching, and "
                "I will see you in the next episode."),
]


def build(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "demo_work"
    work.mkdir(exist_ok=True)
    text = " ".join(t for _, t in SECTIONS)
    speech = synthesize(text, work / "talk.wav", voice="male")
    # One SRT cue per sentence (exact sentence timings from the TTS).
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    srt = out_dir / "demo_talk.srt"
    srt.write_text("".join(f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n\n"
                           for i, s in enumerate(speech.sentences, 1)), encoding="utf-8")
    # Section boundaries -> one slide per section.
    from ..core.tts import speakable, split_sentences
    starts, k = [], 0
    for _, t in SECTIONS:
        starts.append(speech.sentences[k]["start"])
        k += len([s for s in (speakable(x) for x in split_sentences(t)) if s])
    total = speech.duration + 0.5
    concat = []
    for i, (title, _) in enumerate(SECTIONS):
        a = 0.0 if i == 0 else starts[i]
        b = starts[i + 1] if i + 1 < len(SECTIONS) else total
        img = scene_card(work / f"slide{i}.jpg", (1920, 1080), title, kicker="THE SMALL FLEET SHOW", seed=i + 2,
                         brand="Demo source video - generated locally")
        concat.append(f"file '{img.name}'\nduration {b - a:.3f}\n")
    concat.append(f"file 'slide{len(SECTIONS) - 1}.jpg'\n")
    (work / "slides.txt").write_text("".join(concat), encoding="utf-8")
    video = out_dir / "demo_talk.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", "slides.txt", "-i", "talk.wav", "-filter_complex",
                    "[1:a]asplit=2[aw][ao];[aw]showwaves=s=1920x220:mode=cline:colors=white@0.55:rate=30[wav];"
                    "[0:v]fps=30,scale=1920:1080,format=yuv420p[bg];[bg][wav]overlay=0:H-h-60,format=yuv420p[v]",
                    "-map", "[v]", "-map", "[ao]", "-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "22", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(video.resolve())],
                   check=True, cwd=str(work), timeout=900)
    return video, srt


if __name__ == "__main__":
    v, s = build(Path(sys.argv[1] if len(sys.argv) > 1 else "studio-samples"))
    print(v, s)
