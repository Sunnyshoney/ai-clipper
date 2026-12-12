"""Turn a plain-English instruction into render settings, with no AI service needed.

    "Make 3 vertical 30-second clips about pricing, with captions"  ->  count 3, 9:16, 23-38 s,
    topics ["pricing"], captions on.

When a local LLM is configured (core/llm.py) it can refine the picks, but every setting here
comes from these rules, so the studio works fully offline.
"""
from __future__ import annotations

import re

NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "couple": 2, "pair": 2, "three": 3,
                "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NUM = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
CLIP_NOUNS = r"(?:clips?|shorts?|reels?|tiktoks?|videos?|highlights?|moments?|segments?|cuts?)"

STOPWORDS = set("""a an the and or but if of to in on at by for with from into about over under than then
this that these those it its is are was were be been being do does did doing have has had i me my we our
you your he she they them their what which who whom where when why how all any both each few more most
other some such no nor not only own same so very can will just should now make create give get find pull
cut clip clips short shorts reel reels video videos moment moments highlight highlights segment segments
vertical horizontal portrait landscape square widescreen caption captions subtitle subtitles voiceover
voice over narration narrate narrated seconds second sec secs minute minutes min long length format
please want need best top good great one two three four five six seven eight nine ten tiktok youtube
instagram talk talks talking discuss discusses discussing mention mentions mentioning part parts bit bits
where speaker says said say include including also add using use them each around up out like""".split())

# Tone words in the prompt -> extra words to look for in the transcript.
TONE_LEXICON = {
    "funny": ["laugh", "funny", "joke", "hilarious", "haha", "crazy", "ridiculous"],
    "emotional": ["feel", "love", "hard", "cried", "heart", "never", "family", "struggle"],
    "surprising": ["surprising", "shocking", "actually", "secret", "nobody", "wow", "insane", "crazy"],
    "advice": ["tip", "should", "how", "mistake", "key", "rule", "step", "advice", "never", "always"],
    "controversial": ["wrong", "disagree", "unpopular", "myth", "lie", "truth", "problem"],
    "story": ["remember", "once", "story", "happened", "day", "first", "then"],
}
TONE_TRIGGERS = {
    "funny": r"funn|hilarious|laugh|comed|joke", "emotional": r"emotion|touching|heartfelt|moving",
    "surprising": r"surpris|shocking|mind.?blow|wild|crazy", "advice": r"advice|tips?\b|how.?to|lesson|actionable",
    "controversial": r"controvers|hot take|debate|spicy", "story": r"stor(y|ies)|anecdote",
}


def _num(tok: str) -> int:
    tok = tok.lower()
    return int(tok) if tok.isdigit() else NUMBER_WORDS.get(tok, 1)


def parse_aspect(text: str, default: str = "9:16") -> str:
    t = text.lower()
    if re.search(r"\b16\s*[:x/]\s*9\b|horizontal|landscape|widescreen|wide screen|youtube video|full.?width", t):
        return "16:9"
    if re.search(r"\b1\s*[:x/]\s*1\b|square", t):
        return "1:1"
    if re.search(r"\b4\s*[:x/]\s*5\b|feed post", t):
        return "4:5"
    if re.search(r"\b9\s*[:x/]\s*16\b|vertical|portrait|shorts?\b|reels?\b|tiktok|story format", t):
        return "9:16"
    return default


def parse_seconds(text: str) -> tuple[float | None, float | None]:
    """(min, max) seconds named in the text, or (None, None)."""
    t = text.lower().replace("–", "-")
    unit = r"(s|sec|secs|seconds?|m|min|mins|minutes?)\b"

    def sec(v: str, u: str) -> float:
        return float(v) * (60 if u.startswith("m") else 1)

    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*-?\s*" + unit, t)
    if m:
        a, b = sorted((sec(m.group(1), m.group(3)), sec(m.group(2), m.group(3))))
        return a, b
    m = re.search(r"(?:under|less than|max(?:imum)?|at most|no (?:more|longer) than|up to)\s*(\d+(?:\.\d+)?)\s*-?\s*" + unit, t)
    if m:
        return None, sec(m.group(1), m.group(2))
    m = re.search(r"(?:over|more than|at least|min(?:imum)?)\s*(\d+(?:\.\d+)?)\s*-?\s*" + unit, t)
    if m:
        return sec(m.group(1), m.group(2)), None
    m = re.search(r"(\d+(?:\.\d+)?)\s*-?\s*" + unit, t)
    if m:
        v = sec(m.group(1), m.group(2))
        return v, v
    return None, None


def keywords(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9'\-]+", text.lower())
    out: list[str] = []
    for w in words:
        w = w.strip("'-")
        if len(w) > 2 and w not in STOPWORDS and w not in out:
            out.append(w)
    return out


def topic_phrase(text: str) -> str:
    """The subject the user asked for: the words after 'about', 'on', 'where ... talks about'..."""
    m = re.search(r"\b(?:about|on the topic of|regarding|related to|focus(?:ed|ing)? on|covering|"
                  r"discuss(?:es|ing)?|mentions?|explaining|explains?|on)\s+(.+?)(?:[.;!?\n]|,\s*(?:with|and make|"
                  r"in|as|add|no|without|under|keep|covering|including|cover|include|mention|end(?:ing)? with)\b|\s+(?:with|in \d|as a|for (?:tiktok|youtube|instagram|reels|shorts))\b|$)",
                  text, re.I)
    return m.group(1).strip(" ,") if m else ""


def tones(text: str) -> list[str]:
    return [k for k, pat in TONE_TRIGGERS.items() if re.search(pat, text, re.I)]


def wants(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, re.I))


def parse_clip_instruction(text: str) -> dict:
    """Settings for Module 1 (clipping) from a plain-English instruction."""
    text = (text or "").strip()
    count = 3
    m = re.search(_NUM + r"\s+(?:\w+[\s-]+){0,4}?" + CLIP_NOUNS, text, re.I)
    if m:
        count = _num(m.group(1))
    count = max(1, min(count, 10))
    lo, hi = parse_seconds(text)
    if lo is None and hi is None:
        lo, hi = 20.0, 60.0
    elif lo is not None and hi is not None and lo == hi:  # "30-second clips" -> roughly 30 s
        lo, hi = max(5.0, lo * 0.75), lo * 1.25
    elif lo is None:
        lo = max(5.0, min(15.0, hi * 0.5))
    elif hi is None:
        hi = max(lo * 2, lo + 20)
    phrase = topic_phrase(text)
    topic_words = keywords(phrase) if phrase else []
    tone = tones(text)
    boost = [w for t in tone for w in TONE_LEXICON[t]]
    no_caps = wants(text, r"\b(no|without|skip|disable)\s+(burned.?in\s+)?(captions?|subtitles?)")
    return {
        "count": count,
        "min_seconds": round(lo, 1),
        "max_seconds": round(hi, 1),
        "aspect": parse_aspect(text),
        "topic": phrase,
        "topics": topic_words,
        # "about A and B" -> one clip per sub-topic when several clips are asked for
        "topic_groups": [g for g in (keywords(x) for x in re.split(r",|\band\b|&|/|\bor\b", phrase)) if g],
        "tones": tone,
        "boost_words": boost,
        "captions": not no_caps,
        "voiceover": wants(text, r"voice.?over|narrat|voice intro|spoken intro") and
        not wants(text, r"\b(no|without)\s+(voice.?over|narration)"),
        "headline": not wants(text, r"\b(no|without)\s+(headline|title)"),
        "reframe": "face" if wants(text, r"face|speaker|follow") else
        ("split" if wants(text, r"split|gameplay|facecam") else "auto"),
        "instruction": text,
    }


STYLE_TRIGGERS = [("listicle", r"\btips?\b|ways? to|steps?\b|reasons?|mistakes|checklist|\d+\s+(?:things|ideas)"),
                  ("story", r"stor(y|ies)|narrative|journey"),
                  ("explainer", r"explain|how does|what is|why\b|guide|intro to"),
                  ("promo", r"promo|\bads?\b|advert|launch|announce|product|feature|sign ?up|\bdemo")]


def parse_create_instruction(text: str) -> dict:
    """Settings for Module 2 (original video) from a plain-English instruction.
    A 'Script:' block (or text in triple quotes) is narrated word for word."""
    raw = (text or "").strip()
    script = None
    m = re.search(r"(?:^|\n)\s*script\s*:\s*(.+)$", raw, re.I | re.S) or re.search(r'"""(.+?)"""', raw, re.S)
    head = raw
    if m:
        script = m.group(1).strip()
        head = raw[:m.start()].strip()
    lo, hi = parse_seconds(head)
    seconds = hi or lo or 30.0
    seconds = max(10.0, min(seconds, 180.0))
    phrase = topic_phrase(head)
    if not phrase:  # "Create a video: why load boards matter" / bare topic
        phrase = re.sub(r"^(please\s+)?(make|create|generate|produce|build)\s+(me\s+)?(an?\s+)?", "", head, flags=re.I)
        phrase = re.sub(r"\b\d+(\.\d+)?\s*-?\s*(s|sec|seconds?|min|minutes?)\b", "", phrase, flags=re.I)
        phrase = re.sub(r"\b(vertical|horizontal|square|landscape|portrait|short|video|clip|reel)\b", "", phrase, flags=re.I)
        phrase = re.sub(r"\s+", " ", phrase).strip(" :,-.")
    style = next((s for s, pat in STYLE_TRIGGERS if re.search(pat, head, re.I)), "explainer")
    points: list[str] = []
    pm = re.search(r"\b(?:covering|cover|including|include|mention|points?:?)\s+(.+?)(?:[.;!?\n]|$)", head, re.I)
    if pm:
        points = [p.strip(" ,.") for p in re.split(r",|\band\b|;", pm.group(1)) if len(p.strip(" ,.")) > 2]
    cta = None
    cm = re.search(r"\b(?:end with|ending with|call to action|cta)\s*:?\s*(.+?)(?:[.;!?\n]|$)", head, re.I)
    if cm:
        cta = cm.group(1).strip(' "\'')
    voice = "male" if wants(head, r"\bmale voice|\bman'?s voice|deep voice") else "female"
    return {
        "subject": phrase or "an interesting idea",
        "seconds": seconds,
        "aspect": parse_aspect(head),
        "style": style,
        "points": points[:6],
        "cta": cta,
        "script": script,
        "voice": voice,
        "captions": not wants(head, r"\b(no|without)\s+(captions?|subtitles?)"),
        "voiceover": not wants(head, r"\b(no|without)\s+(voice.?over|narration|voice)"),
        "tones": tones(head),
        "instruction": raw,
    }
