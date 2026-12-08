"""End-to-end renders for both studio modules (real ffmpeg, real TTS). Skipped when this ffmpeg
has no flite voice. Takes about a minute."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.core.tts import engines, synthesize  # noqa: E402

pytestmark = pytest.mark.skipif(not any(engines().values()), reason="no local TTS engine")


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height:"
                          "format=duration", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_tts_timings(tmp_path):
    sp = synthesize("First sentence here. And a second one!", tmp_path / "v.wav")
    assert sp.duration > 1.0 and len(sp.sentences) == 2 and len(sp.words) == 7
    assert sp.words[-1]["end"] <= sp.duration + 1e-3
    assert sp.sentences[1]["start"] > sp.sentences[0]["end"]


@pytest.mark.parametrize("aspect,size", [("vertical", (1080, 1920)), ("horizontal", (1920, 1080))])
def test_create_renders_mp4(tmp_path, aspect, size):
    from studio.core.create import run_create
    r = run_create(f"A {aspect} 12 second video about tea, covering green tea and black tea. End with: Enjoy.",
                   tmp_path)
    o = r["outputs"][0]
    info = probe(tmp_path / o["file"])
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == size and v["codec_name"] == "h264"
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    assert abs(float(info["format"]["duration"]) - o["duration"]) < 0.5
    assert (tmp_path / o["srt"]).read_text().count("-->") >= 3


def test_clip_renders_from_subtitled_source(tmp_path):
    from studio.core.clip import run_clip
    src = tmp_path / "src"
    src.mkdir()
    text = ("Hello and welcome to the show. Today we cover two things, pricing and support. " * 2 +
            "Let's talk about pricing. Pricing should be simple. Our pricing has one plan and no hidden fees. "
            "People love simple pricing because they can decide fast. " +
            "Now support. Support means answering within an hour. Good support keeps customers for years. "
            "That is the whole show, thanks for watching.")
    sp = synthesize(text, src / "talk.wav", voice="male")

    def ts(t):
        ms = int(t * 1000)
        return f"00:{ms // 60000:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    (src / "talk.srt").write_text("".join(f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n\n"
                                          for i, s in enumerate(sp.sentences, 1)))
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=navy:s=1280x720:d={sp.duration}", "-i", str(src / "talk.wav"), "-shortest",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(src / "talk.mp4")], check=True)
    r = run_clip(src / "talk.mp4", "Make 1 vertical clip of 8-20 seconds about pricing", tmp_path / "out",
                 subtitles=src / "talk.srt")
    assert len(r["outputs"]) == 1
    o = r["outputs"][0]
    v = next(s for s in probe(tmp_path / "out" / o["file"])["streams"] if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1080, 1920)
    assert "pricing" in (tmp_path / "out" / o["srt"]).read_text().lower()
    r2 = run_clip(src / "talk.mp4", "1 horizontal clip of 8-20 seconds about support", tmp_path / "out2",
                  subtitles=src / "talk.srt")
    v2 = next(s for s in probe(tmp_path / "out2" / r2["outputs"][0]["file"])["streams"] if s["codec_type"] == "video")
    assert (v2["width"], v2["height"]) == (1920, 1080)
    assert "support" in (tmp_path / "out2" / r2["outputs"][0]["srt"]).read_text().lower()
