#!/usr/bin/env python3
"""Unit tests for .srt export, the no-burn option and the 4:5 / 1:1 output sizes. No ffmpeg needed.

    python3 tests/test_export_formats.py          (or: python3 -m pytest tests/test_export_formats.py)
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from clipper import render  # noqa: E402
from clipper.captions import _srt_ts, build_ass, build_srt, srt_cues, wrap_srt  # noqa: E402
from clipper.config import load_config, normalize_aspect  # noqa: E402
from clipper.tighten import plan_keeps, remap_words  # noqa: E402
from clipper.util import ClipperError  # noqa: E402

SRT_CUE = re.compile(r"(\d+)\n(\d\d):(\d\d):(\d\d),(\d\d\d) --> (\d\d):(\d\d):(\d\d),(\d\d\d)\n(.+?)(?:\n\n|\n?$)", re.S)


def parse_srt(text: str) -> list[tuple[int, float, float, list[str]]]:
    out = []
    for m in SRT_CUE.finditer(text):
        g = m.groups()
        a = int(g[1]) * 3600 + int(g[2]) * 60 + int(g[3]) + int(g[4]) / 1000
        b = int(g[5]) * 3600 + int(g[6]) * 60 + int(g[7]) + int(g[8]) / 1000
        out.append((int(g[0]), a, b, g[9].split("\n")))
    return out


def ass_starts(ass: str) -> list[float]:
    return [int(h) * 3600 + int(m) * 60 + float(s)
            for h, m, s in re.findall(r"Dialogue: 0,(\d+):(\d+):(\d+\.\d+),", ass)]


def talk(t0: float, text: str, step: float = 0.35, dur: float = 0.3) -> list[dict]:
    out, t = [], t0
    for w in text.split():
        out.append({"word": " " + w, "start": round(t, 3), "end": round(t + dur, 3)})
        t += step
    return out


class SrtFormat(unittest.TestCase):
    def test_timestamps(self):
        self.assertEqual(_srt_ts(0), "00:00:00,000")
        self.assertEqual(_srt_ts(1.2345), "00:00:01,234" if round(1.2345 * 1000) == 1234 else "00:00:01,235")
        self.assertEqual(_srt_ts(61.5), "00:01:01,500")
        self.assertEqual(_srt_ts(3725.007), "01:02:05,007")
        self.assertEqual(_srt_ts(-3), "00:00:00,000")

    def test_wrap_one_line_when_it_fits(self):
        self.assertEqual(wrap_srt(["hello", "there"]), ["hello there"])

    def test_wrap_two_balanced_lines(self):
        toks = "this sentence is quite a bit longer than forty two characters".split()
        lines = wrap_srt(toks)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(ln) <= 42 for ln in lines), lines)
        self.assertLessEqual(abs(len(lines[0]) - len(lines[1])), 12)
        self.assertEqual(" ".join(lines), " ".join(toks))

    def test_wrap_single_huge_word(self):
        self.assertEqual(wrap_srt(["x" * 60]), ["x" * 60])

    def test_cues_respect_limits_and_breaks(self):
        words = talk(0.0, "so this is the first sentence of the clip and it keeps going for a while "
                          "until the speaker finally stops talking.")
        words += talk(words[-1]["end"] + 1.5, "Then after a long pause another thought.")
        words += talk(words[-1]["end"] + 0.1, "Short one!")
        dur = words[-1]["end"] + 1.0
        cues = srt_cues(words, dur)
        for a, b, lines in cues:
            self.assertLessEqual(len(lines), 2)
            self.assertTrue(all(len(ln) <= 42 for ln in lines), lines)
            self.assertLess(a, b)
            self.assertLessEqual(b, dur)
        for (_, b1, _), (a2, _, _) in zip(cues, cues[1:]):
            self.assertLessEqual(b1, a2 + 1e-9, "cues must not overlap")
        texts = [" ".join(ln) for _, _, ln in cues]
        # Sentence ends close a cue; the next sentence starts a new one.
        self.assertTrue(any(t.endswith("talking.") for t in texts), texts)
        self.assertTrue(any(t.startswith("Then") for t in texts), texts)
        self.assertEqual(texts[-1], "Short one!")
        # Every word appears once, in order, with Whisper's leading spaces removed.
        self.assertEqual(" ".join(texts).split(), [w["word"].strip() for w in words])
        # Each cue starts exactly when its first word starts.
        starts = {round(w["start"], 3) for w in words}
        self.assertTrue(all(round(a, 3) in starts for a, _, _ in cues))

    def test_long_cue_is_split_by_time(self):
        words = talk(0.0, "a b c d e f g h i j k l m n o p q r s t u v w x y z", step=0.5)
        cues = srt_cues(words, 20.0)
        self.assertTrue(all(b - a <= 6.0 + 0.2 for a, b, _ in cues), cues)
        self.assertGreater(len(cues), 1)

    def test_build_srt_text(self):
        text = build_srt(talk(0.5, "Hello world."), 3.0)
        self.assertTrue(text.startswith("1\n00:00:00,500 --> "), text)
        cues = parse_srt(text)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0][3], ["Hello world."])
        self.assertEqual(build_srt([], 3.0), "")


class SrtOnTightenedTimeline(unittest.TestCase):
    """The .srt is built from the same remapped words as the burned captions."""

    def setUp(self):
        self.words = (talk(10.0, "This is how it starts.")
                      + [{"word": " um", "start": 11.8, "end": 12.2}]
                      + talk(12.3, "and then a very long pause")
                      + talk(16.0, "before the punchline lands right here.")
                      + talk(30.0, "Second part joined on at the end."))
        self.moment = {"start": 10.0, "end": 33.0, "segments": [[10.0, 18.7], [30.0, 33.0]]}
        cfg = {"tighten": {}, "captions": {}}
        groups = [render.snap_keeps(g, 30) for g in plan_keeps(self.words, self.moment, cfg)]
        self.keeps = [k for g in groups for k in g]
        self.dur = sum(b - a for a, b in self.keeps)
        self.clip_words = remap_words(self.words, self.keeps)

    def test_cut_words_and_time_are_gone(self):
        self.assertGreater(len(self.keeps), 2, "the um, the pause and the join all cut")
        cues = parse_srt(build_srt(self.clip_words, self.dur))
        text = " ".join(" ".join(c[3]) for c in cues)
        self.assertNotIn("um", text.split())
        self.assertIn("punchline", text)
        self.assertIn("Second part", text)
        self.assertLessEqual(cues[-1][2], self.dur + 1e-3)
        # "before" is said at 16.0 s in the source (6.0 s into the moment); the cuts move it earlier.
        before = next(w for w in self.clip_words if w["word"].strip() == "before")
        self.assertLess(before["start"], 6.0 - 1.0)
        # Each cue starts exactly at the clip time of its first word.
        i = 0
        for _, a, _, lines in cues:
            self.assertAlmostEqual(a, self.clip_words[i]["start"], places=3)
            i += len(" ".join(lines).split())
        self.assertEqual(i, len(self.clip_words))

    def test_srt_cues_line_up_with_burned_captions(self):
        cues = parse_srt(build_srt(self.clip_words, self.dur))
        ass = build_ass(self.clip_words, 0.0, self.dur, {"words_per_line": 3})
        starts = ass_starts(ass)
        for _, a, _, lines in cues:
            self.assertTrue(any(abs(a - s) <= 0.011 for s in starts),
                            f"cue {lines} at {a} has no matching caption event")


class OutputSize(unittest.TestCase):
    def test_out_size(self):
        self.assertEqual(render.out_size({}), (1080, 1920))
        self.assertEqual(render.out_size({"aspect": "9:16"}), (1080, 1920))
        self.assertEqual(render.out_size({"aspect": "4:5"}), (1080, 1350))
        self.assertEqual(render.out_size({"aspect": "1:1"}), (1080, 1080))
        self.assertEqual(render.out_size({"aspect": "16:9"}), (1920, 1080))  # horizontal (studio)
        self.assertEqual(render.face_crop_w(1920, 1080, 1920, 1080), 1920)
        with self.assertRaises(ClipperError):
            render.out_size({"aspect": "21:9"})

    def test_face_crop_width(self):
        self.assertEqual(render.face_crop_w(1920, 1080), 608)                # 9:16, as before
        self.assertEqual(render.face_crop_w(1920, 1080, 1080, 1350), 864)    # 4:5
        self.assertEqual(render.face_crop_w(1920, 1080, 1080, 1080), 1080)   # 1:1
        self.assertEqual(render.face_crop_w(1280, 720, 1080, 1350), 576)
        self.assertEqual(render.face_crop_w(1080, 1920, 1080, 1080), 1080)   # can't be wider than the source

    def test_nine_sixteen_filter_unchanged(self):
        cfg = {"blur_strength": 25, "split": {"facecam_share": 0.35}}
        for mode in ("face", "blur", "split"):
            self.assertEqual(render.build_filter(mode, 1920, 1080, cfg, 1.02, None, "x.ass", 30),
                             render.build_filter(mode, 1920, 1080, cfg, 1.02, None, "x.ass", 30,
                                                 out_w=1080, out_h=1920))
        face = render.build_filter("face", 1920, 1080, cfg, 1.0, None, "x.ass", 30)
        self.assertIn("crop=608:1080:x=656:y=0,scale=1080:1920", face)
        blur = render.build_filter("blur", 1920, 1080, cfg, 1.0, None, None, 30)
        self.assertIn("scale=270:480:force_original_aspect_ratio=increase,crop=270:480", blur)

    def test_other_sizes(self):
        cfg = {"blur_strength": 25, "split": {"facecam_share": 0.35}}
        for w, h in ((1080, 1350), (1080, 1080)):
            face = render.build_filter("face", 1920, 1080, cfg, 1.03, "123", "x.ass", 30, out_w=w, out_h=h)
            cw = render.face_crop_w(1920, 1080, w, h)
            self.assertIn(f"crop={cw}:1080:x=123:y=0,scale={w}:{h}", face)
            self.assertIn(f"crop={w}:{h}[zoomed]", face)
            blur = render.build_filter("blur", 1920, 1080, cfg, 1.0, None, None, 30, out_w=w, out_h=h)
            self.assertIn(f"scale={w}:{h},setsar=1[bg]", blur)
            self.assertIn(f"scale={w}:{h}:force_original_aspect_ratio=decrease", blur)
            for size in re.findall(r"scale=(\d+):(\d+)", blur):
                self.assertTrue(all(int(v) % 2 == 0 for v in size), size)
            split = render.build_filter("split", 1920, 1080, cfg, 1.0, None, None, 30, out_w=w, out_h=h)
            top = int(re.search(r"scale=1080:(\d+):force_original_aspect_ratio=increase,crop=1080:\d+,setsar=1\[top\]",
                                split).group(1))
            bot = int(re.search(r"crop=1080:(\d+),setsar=1\[bot\]", split).group(1))
            self.assertEqual(top + bot, h)
            self.assertEqual(top % 2, 0)

    def test_no_burn_has_no_subtitles_filter(self):
        f = render.build_filter("blur", 1920, 1080, {}, 1.0, None, None, 30, out_w=1080, out_h=1080)
        self.assertNotIn("subtitles=", f)
        self.assertNotIn(".ass", f)

    def test_size_is_in_the_fingerprint(self):
        meta = {"video": "v.mp4", "width": 1920, "height": 1080}
        keeps = [(1.0, 5.0)]
        fps = {a: render.render_fingerprint(meta, keeps, {"aspect": a}, 1.0, None) for a in ("9:16", "4:5", "1:1")}
        self.assertEqual(len(set(fps.values())), 3)
        self.assertEqual(fps["9:16"], render.render_fingerprint(meta, keeps, {}, 1.0, None))

    def test_ass_play_res_and_margin(self):
        w = talk(0.0, "hi there")
        tall = build_ass(w, 0.0, 2.0, {}, position_y=0.70)
        self.assertIn("PlayResY: 1920", tall)
        self.assertIn(",60,60,576,1", tall)   # (1 - 0.70) * 1920, as before
        feed = build_ass(w, 0.0, 2.0, {}, position_y=0.70, play_res=(1080, 1350))
        self.assertIn("PlayResX: 1080\nPlayResY: 1350", feed)
        self.assertIn(",60,60,405,1", feed)   # (1 - 0.70) * 1350


class AspectConfig(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_aspect(None), "9:16")
        self.assertEqual(normalize_aspect("4:5"), "4:5")
        self.assertEqual(normalize_aspect(245), "4:5")    # unquoted 4:5 in YAML
        self.assertEqual(normalize_aspect(61), "1:1")     # unquoted 1:1
        self.assertEqual(normalize_aspect(556), "9:16")   # unquoted 9:16
        self.assertEqual(normalize_aspect("1x1"), "1:1")
        self.assertEqual(normalize_aspect("16:9"), "16:9")
        self.assertEqual(normalize_aspect(969), "16:9")   # unquoted 16:9
        with self.assertRaises(ClipperError):
            normalize_aspect("21:9")

    def test_load_config(self):
        self.assertEqual(load_config()["aspect"], "9:16")
        self.assertTrue(load_config()["captions"]["burn"])
        cfg = load_config(overrides={"aspect": "1:1", "captions": {"burn": False}})
        self.assertEqual(cfg["aspect"], "1:1")
        self.assertFalse(cfg["captions"]["burn"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
