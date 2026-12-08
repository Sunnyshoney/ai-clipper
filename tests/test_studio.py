"""Unit tests for the AI Video Studio (studio/): prompt parsing, transcripts, ranking, safety
gates and the dashboard API. Fast: no rendering here (see test_studio_e2e.py)."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.core import llm  # noqa: E402
from studio.core.clip import _overlap, _title, pick, rank_by_prompt  # noqa: E402
from studio.core.create import offline_script, script_from_text  # noqa: E402
from studio.core.env import is_local_url  # noqa: E402
from studio.core.prompt import (  # noqa: E402
    parse_aspect,
    parse_clip_instruction,
    parse_create_instruction,
    parse_seconds,
)
from studio.core.transcript import cues_to_transcript, parse_subtitles  # noqa: E402
from studio.core.tts import speakable, split_sentences  # noqa: E402


# ------------------------------------------------------------------ prompt parsing
@pytest.mark.parametrize("text,aspect", [
    ("make vertical clips", "9:16"), ("for YouTube Shorts", "9:16"), ("a horizontal video", "16:9"),
    ("16:9 please", "16:9"), ("landscape cut", "16:9"), ("square post", "1:1"), ("4:5 feed post", "4:5"),
    ("no format named", "9:16")])
def test_aspect(text, aspect):
    assert parse_aspect(text) == aspect


def test_seconds_forms():
    assert parse_seconds("20-40 seconds") == (20, 40)
    assert parse_seconds("between 15 to 30 sec") == (15, 30)
    assert parse_seconds("under 45 seconds") == (None, 45)
    assert parse_seconds("a 2 minute video") == (120, 120)
    assert parse_seconds("no length") == (None, None)


def test_clip_instruction_full():
    s = parse_clip_instruction("Make 2 vertical clips of 20-40 seconds about deadhead miles and fuel costs, "
                               "with captions and a voiceover intro")
    assert s["count"] == 2 and s["aspect"] == "9:16"
    assert (s["min_seconds"], s["max_seconds"]) == (20, 40)
    assert s["topics"] == ["deadhead", "miles", "fuel", "costs"]
    assert s["topic_groups"] == [["deadhead", "miles"], ["fuel", "costs"]]
    assert s["captions"] and s["voiceover"]


def test_clip_instruction_words_and_negations():
    s = parse_clip_instruction("Give me three funny 30-second horizontal highlights, no captions")
    assert s["count"] == 3 and s["aspect"] == "16:9" and not s["captions"]
    assert 20 <= s["min_seconds"] < 30 < s["max_seconds"] <= 40
    assert "funny" in s["tones"] and "laugh" in s["boost_words"]
    assert not s["voiceover"]
    assert parse_clip_instruction("cut 50 shorts")["count"] == 10  # capped


def test_create_instruction():
    s = parse_create_instruction("Create a 30-second vertical video about how small fleets cut empty miles, "
                                 "covering backhauls, load boards and route planning. End with: Try it free.")
    assert s["subject"] == "how small fleets cut empty miles"
    assert s["points"] == ["backhauls", "load boards", "route planning"]
    assert s["cta"] == "Try it free" and s["seconds"] == 30 and s["aspect"] == "9:16"
    assert s["script"] is None and s["voiceover"] and s["captions"]


def test_create_instruction_with_script_and_style():
    s = parse_create_instruction("horizontal 20 second promo for our app\nScript: Posting a load takes ten seconds. Done.")
    assert s["script"] == "Posting a load takes ten seconds. Done."
    assert s["aspect"] == "16:9" and s["seconds"] == 20 and s["style"] == "promo"
    assert parse_create_instruction("5 tips for new owner operators")["style"] == "listicle"
    assert parse_create_instruction("explain what a load board is")["style"] == "explainer"


# ------------------------------------------------------------------ transcripts / text
SRT = "1\n00:00:01,000 --> 00:00:03,500\nHello <b>big</b> world.\n\n2\n00:00:04.000 --> 00:00:06.000\nSecond line here.\n"


def test_parse_srt_and_vtt():
    assert parse_subtitles(SRT) == [{"start": 1.0, "end": 3.5, "text": "Hello big world."},
                                    {"start": 4.0, "end": 6.0, "text": "Second line here."}]
    assert parse_subtitles("WEBVTT\n\n01:02.500 --> 01:04.000\nvtt cue\n") == \
        [{"start": 62.5, "end": 64.0, "text": "vtt cue"}]


def test_cues_to_transcript_word_times_inside_cues():
    tr = cues_to_transcript(parse_subtitles(SRT), "test")
    words = [w for s in tr["segments"] for w in s["words"]]
    assert [w["word"] for w in words] == ["Hello", "big", "world.", "Second", "line", "here."]
    assert all(1.0 <= w["start"] < w["end"] <= 3.5 for w in words[:3])
    assert all(4.0 <= w["start"] < w["end"] <= 6.0 for w in words[3:])
    assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(words, words[1:]))


def test_sentences_and_speakable():
    assert split_sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]
    long = "word, " * 60 + "end."
    assert all(len(p) <= 220 for p in split_sentences(long))
    assert speakable("Save 20% & win $5 🚚") == "Save 20 percent and win dollars 5"


# ------------------------------------------------------------------ ranking
def _cands():
    return [{"start": 0, "end": 30, "raw": 5.0, "text": "Welcome to the show. Today we talk about many things.",
             "first": "Welcome to the show."},
            {"start": 31, "end": 60, "raw": 1.0, "text": "Fuel costs are rising. Fuel is the biggest cost per mile.",
             "first": "Fuel costs are rising."},
            {"start": 61, "end": 90, "raw": 3.0, "text": "Drivers stay when they get home on time. Retention matters.",
             "first": "Drivers stay when they get home on time."}]


def test_rank_prefers_prompt_topic_over_raw_strength():
    spec = parse_clip_instruction("1 clip about fuel costs")
    ranked = rank_by_prompt(_cands(), spec)
    assert ranked[0]["start"] == 31 and ranked[0]["prompt_match"] == 1.0


def test_rank_without_topic_uses_clip_strength():
    ranked = rank_by_prompt(_cands(), parse_clip_instruction("give me 2 clips"))
    assert [c["start"] for c in ranked] == [0, 61, 31]


def test_pick_skips_overlaps_and_sorts():
    c = [{"start": 10, "end": 40}, {"start": 30, "end": 50}, {"start": 60, "end": 80}]
    assert pick(c, 2) == [{"start": 10, "end": 40}, {"start": 60, "end": 80}]
    assert _overlap({"start": 0, "end": 10}, {"start": 10.5, "end": 20})


def test_title_uses_topic_sentence():
    assert _title("Okay so. Fuel costs are the real problem here. More text.", ["fuel"]).startswith("Fuel costs")


# ------------------------------------------------------------------ scripts
def test_offline_script_covers_points_and_cta():
    spec = parse_create_instruction("30 second video about cutting empty miles, covering backhauls and route "
                                    "planning. End with: Try it free.")
    sc = offline_script(spec)
    text = " ".join(s["narration"] for s in sc["scenes"])
    assert "backhauls" in text and "route planning" in text and text.endswith("Try it free.")
    words = len(text.split())
    assert 25 <= words <= 30 * 2.4 + 5


def test_user_script_is_narrated_verbatim():
    spec = parse_create_instruction("video\nScript: A. B. C.")
    sc = script_from_text(spec["script"], spec)
    assert " ".join(s["narration"] for s in sc["scenes"]) == "A. B. C."


# ------------------------------------------------------------------ safety gates
def test_local_url_detection():
    assert is_local_url("http://127.0.0.1:11434") and is_local_url("http://localhost:1234/v1")
    assert is_local_url("http://192.168.1.20:11434") and is_local_url("http://gpu-box.local")
    assert not is_local_url("https://api.openai.com/v1") and not is_local_url("https://example.com")


def test_remote_llm_is_refused_without_approval(monkeypatch):
    monkeypatch.setenv("STUDIO_LLM_URL", "https://api.openai.com/v1")
    monkeypatch.delenv("STUDIO_ALLOW_REMOTE_LLM", raising=False)
    assert not llm.available()
    assert "blocked" in llm.status()
    from studio.core.env import StudioError
    with pytest.raises(StudioError, match="Refusing"):
        llm.chat("hi")


def test_llm_off_by_default(monkeypatch):
    monkeypatch.delenv("STUDIO_LLM_URL", raising=False)
    assert not llm.available() and llm.status().startswith("off")


def test_pexels_needs_approval(monkeypatch, tmp_path):
    from studio.core.visuals import pexels_video
    monkeypatch.setenv("PEXELS_API_KEY", "x")
    monkeypatch.delenv("STUDIO_ALLOW_NETWORK_APIS", raising=False)
    assert pexels_video("truck", tmp_path / "a.mp4", "portrait") is None


def test_no_publishing_code_in_studio():
    src = " ".join(p.read_text(encoding="utf-8").lower() for p in (ROOT / "studio").rglob("*.py")
                   if "vendor" not in p.parts)
    for needle in ("youtube.upload", "googleapiclient", "upload_post", "tiktok_upload", "instagram_graph"):
        assert needle not in src


# ------------------------------------------------------------------ dashboard API
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_TOKEN", raising=False)
    from studio.app import create_app
    from studio.jobs import JobStore

    def fake_runner(job, folder, log):
        out = folder / "out"
        out.mkdir(parents=True, exist_ok=True)
        (out / "x.mp4").write_bytes(b"fakevideo")
        log("rendered")
        return {"module": job["module"], "outputs": [{"file": "x.mp4", "srt": None, "title": "t", "duration": 1,
                                                       "width": 1080, "height": 1920}]}
    app = create_app(JobStore(tmp_path), runner=fake_runner)
    app.testing = True
    return app.test_client()


def _wait(client, job_id):
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").get_json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_dashboard_page_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and b"AI Video Studio" in r.data and b"viewport" in r.data
    h = client.get("/api/health").get_json()
    assert h["publishing"].startswith("disabled") and h["paid_apis"] == "none called"


def test_create_job_flow_and_download(client):
    r = client.post("/api/jobs", data={"module": "create", "instruction": "a 10 second video about tea"})
    assert r.status_code == 201
    j = _wait(client, r.get_json()["id"])
    assert j["status"] == "done" and j["outputs"][0]["file"] == "x.mp4"
    d = client.get(f"/api/jobs/{j['id']}/files/x.mp4?download=1")
    assert d.status_code == 200 and d.data == b"fakevideo" and "attachment" in d.headers["Content-Disposition"]
    assert client.get(f"/api/jobs/{j['id']}/files/job.json").status_code == 404  # only listed outputs
    assert client.get(f"/api/jobs/{j['id']}/files/../job.json").status_code == 404
    assert client.delete(f"/api/jobs/{j['id']}").get_json()["ok"]


def test_clip_job_upload_validation(client):
    assert client.post("/api/jobs", data={"module": "clip", "instruction": "2 clips"}).status_code == 400
    assert client.post("/api/jobs", data={"module": "clip", "instruction": ""}).status_code == 400
    assert client.post("/api/jobs", data={"module": "nope", "instruction": "x"}).status_code == 400
    bad = {"module": "clip", "instruction": "2 clips", "video": (io.BytesIO(b"x"), "evil.exe")}
    assert client.post("/api/jobs", data=bad, content_type="multipart/form-data").status_code == 400
    ok = {"module": "clip", "instruction": "2 clips", "video": (io.BytesIO(b"x"), "talk.mp4"),
          "subtitles": (io.BytesIO(SRT.encode()), "talk.srt")}
    r = client.post("/api/jobs", data=ok, content_type="multipart/form-data")
    assert r.status_code == 201
    j = _wait(client, r.get_json()["id"])
    assert j["inputs"]["video"].endswith("talk.mp4") and j["inputs"]["subtitles"].endswith("talk.srt")


def test_token_required_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_TOKEN", "s3cret")
    from studio.app import create_app
    from studio.jobs import JobStore
    c = create_app(JobStore(tmp_path)).test_client()
    assert c.get("/api/health").status_code == 401
    assert c.get("/api/health", headers={"X-Studio-Token": "s3cret"}).status_code == 200
    r = c.get("/?token=s3cret")
    assert r.status_code == 302 and r.headers["Location"].endswith("/") and "token" not in r.headers["Location"]
    assert "studio_token" in r.headers.get("Set-Cookie", "")
    assert c.get("/api/health").status_code == 200  # cookie now set


def test_restart_marks_stale_jobs_failed(tmp_path):
    from studio.jobs import JobStore
    s = JobStore(tmp_path)
    job = s.new("create", "x", {})
    job["status"] = "running"
    (s.folder(job["id"]) / "job.json").write_text(json.dumps(job))
    assert JobStore(tmp_path).get(job["id"])["status"] == "failed"


def test_cross_site_post_and_foreign_host_refused(client):
    data = {"module": "create", "instruction": "x"}
    assert client.post("/api/jobs", data=data, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/jobs", data=data, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/jobs", headers={"Host": "attacker.example"}).status_code == 403  # DNS rebinding
    assert client.post("/api/jobs", data=data, headers={"Origin": "http://localhost"}).status_code == 201


def test_same_name_uploads_kept_apart(client):
    data = {"module": "create", "instruction": "x",
            "media": [(io.BytesIO(b"a"), "image.jpg"), (io.BytesIO(b"b"), "image.jpg")]}
    r = client.post("/api/jobs", data=data, content_type="multipart/form-data")
    media = _wait(client, r.get_json()["id"])["inputs"]["media"]
    assert len(set(media)) == 2 and [Path(m).read_bytes() for m in media] == [b"a", b"b"]


@pytest.mark.parametrize("url", ["http://127.0.0.1/a.mp4", "http://169.254.169.254/latest/x.mp4",
                                 "http://192.168.1.5/v.mp4", "http://localhost:8765/x.mp4"])
def test_private_urls_blocked(url, tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_ALLOW_PRIVATE_URLS", raising=False)
    from studio.core.env import StudioError
    from studio.core.ingest import fetch_url
    with pytest.raises(StudioError, match="blocked"):
        fetch_url(url, tmp_path)
