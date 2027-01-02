"""Reels boost: make a clip feel fast and catchy.

* dead-air removal: pauses between words are cut out (jump cuts)
* cold open: the clip starts with its most gripping line, then plays from the beginning
* tight ending: stop right after the last word so the replay loops cleanly
* punch-in zooms: alternate zoom levels at every cut (hides jump cuts) and every few seconds
* key words: the AI marks the words worth popping in the captions

All times here are clip-relative seconds. The edit is a list of source ranges played one after another;
`map_words` / `map_lines` move caption timings onto that new timeline.
"""
from __future__ import annotations

import logging
import re

from app import llm

log = logging.getLogger("flamingo")

GAPS = {"off": None, "natural": 0.6, "tight": 0.35}      # cut pauses longer than this (seconds)
ZOOMS = {"off": 0.0, "subtle": 1.06, "strong": 1.12}     # punch-in zoom level
PAD = 0.12          # keep this much air around words at a cut
TAIL = 0.35         # tight ending: keep this much after the last word
MAX_SEGMENTS = 60   # keep the FFmpeg graph small

_NUM = re.compile(r"\d|₹|%|\$")
_STRONG = {
    "secret", "never", "crazy", "insane", "shocking", "truth", "mistake", "money", "free", "best", "worst", "biggest",
    "scam", "wow", "omg", "love", "hate", "danger", "warning", "million", "billion", "lakh", "crore",
    "sach", "galti", "raaz", "paisa", "paise", "sabse", "pagal", "kamaal", "dhamaka", "zabardast", "khatarnak",
    "सच", "गलती", "राज़", "पैसा", "पैसे", "सबसे", "पागल", "कमाल", "धमाका", "ज़बरदस्त", "खतरनाक", "लाख", "करोड़",
}


# --------------------------------------------------------------------------- timeline

def keep_segments(words: list[dict], clip_len: float, gap: float | None, tight_end: bool,
                  silences: list[tuple[float, float]] | None = None, keep_until: float = 0.0) -> list[tuple[float, float]]:
    """Source ranges to keep, in order: pauses longer than `gap` removed; optionally end after the last word.

    `silences` (measured from the audio) are preferred: speech-to-text word timings often swallow the pause
    that follows a word. Without them, gaps between words are used.
    `keep_until`: a tight ending never cuts before this (laughter after the last word is part of the clip)."""
    ws = sorted((w for w in words if w["e"] > 0 and w["s"] < clip_len), key=lambda w: w["s"])
    if not ws:
        return [(0.0, round(clip_len, 3))]
    pauses = sorted(silences) if silences is not None else [(a["e"], b["s"]) for a, b in zip(ws, ws[1:])]
    end = clip_len
    if tight_end:
        end = min(clip_len, ws[-1]["e"] + TAIL)
        for a, b in pauses:  # the last word "ends" inside a trailing silence: stop where the sound stops
            if a < end <= b + 0.05 and a > ws[-1]["s"]:
                end = min(end, a + TAIL)
        end = min(clip_len, max(end, keep_until))
    if gap is None:
        return [(0.0, round(end, 3))]
    start = 0.0
    first = next((b for a, b in pauses if a <= 0.05), 0.0)  # leading silence
    if first > 0.4:
        start = max(0.0, first - PAD)
    cuts = [(a + PAD, b - PAD) for a, b in pauses if b - a > gap and start < a + PAD and b - PAD < end]
    cuts = [(a, b) for a, b in cuts if b - a > 0.05]
    if len(cuts) >= MAX_SEGMENTS:  # keep only the longest pauses out
        cuts = sorted(sorted(cuts, key=lambda c: c[1] - c[0], reverse=True)[:MAX_SEGMENTS - 1])
    segs, pos = [], start
    for a, b in cuts:
        segs.append((pos, a))
        pos = b
    segs.append((pos, end))
    return [(round(a, 3), round(b, 3)) for a, b in segs if b - a > 0.05]


def snap_words(words: list[dict], segments: list[tuple[float, float]]) -> list[dict]:
    """Pull word timings out of removed pauses so captions stay with the speech that's kept."""
    out = []
    for w in words:
        s, e = w["s"], w["e"]
        seg = next(((a, b) for a, b in segments if a <= s < b), None)
        if seg is None:  # starts in a removed pause: move to where speech resumes
            seg = next(((a, b) for a, b in segments if a > s), None)
            if seg is None:
                continue
            s = seg[0]
        e = min(max(e, s + 0.08), seg[1])
        out.append({**w, "s": round(s, 3), "e": round(e, 3)})
    return out


def snap_span(span: tuple[float, float] | None, silences: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Move both ends of a cold-open span into real pauses. None when there is no pause near enough: speech-to-text
    timings are too rough to cut by, and a teaser that starts or stops inside a word sounds like a broken clip."""
    if not span:
        return None
    a, b = span
    before = [q for q in silences if a - 0.8 <= q[1] <= a + 0.35]  # the voice starts where a pause ends
    after = [q for q in silences if b - 0.5 <= q[0] <= b + 0.8]    # and stops where the next one begins
    if not before or not after:
        return None
    s0, s1 = min(before, key=lambda q: abs(q[1] - a))
    e0, e1 = min(after, key=lambda q: abs(q[0] - b))
    a, b = max(s0, s1 - 0.1), min(e1, e0 + 0.15)
    return (round(a, 3), round(b, 3)) if b - a >= 1.0 else None


def build_timeline(segments: list[tuple[float, float]], cold: tuple[float, float] | None = None) -> tuple[list[dict], float]:
    """[{a, b, o, cold}] where source range a..b plays at output time o. Returns (timeline, output length)."""
    parts = ([(cold[0], cold[1], True)] if cold else []) + [(a, b, False) for a, b in segments]
    out, pos = [], 0.0
    for a, b, is_cold in parts:
        out.append({"a": a, "b": b, "o": round(pos, 3), "cold": is_cold})
        pos += b - a
    return out, round(pos, 3)


def _map_word(w: dict, seg: dict) -> dict | None:
    if not seg["a"] <= w["s"] < seg["b"] - 0.04:
        return None
    e = min(max(w["e"], w["s"] + 0.08), seg["b"])
    return {**w, "s": round(seg["o"] + w["s"] - seg["a"], 3), "e": round(seg["o"] + e - seg["a"], 3)}


def _sources(words: list[dict], timeline: list[dict]):
    """Per timeline piece: the words to place there (snapped out of removed pauses for the main clip)."""
    snapped = snap_words(words, [(t["a"], t["b"]) for t in timeline if not t["cold"]])
    return [(seg, words if seg["cold"] else snapped) for seg in timeline]


def map_words(words: list[dict], timeline: list[dict]) -> list[dict]:
    """Words onto the output timeline (cold-open words appear twice: at the start and in place)."""
    return [m for seg, src in _sources(words, timeline) for w in src if (m := _map_word(w, seg))]


def map_lines(lines: list[list[dict]], timeline: list[dict], texts: list[str] | None = None):
    """Caption lines (hand-edited or translated) onto the output timeline. Returns (lines, texts)."""
    flat = [dict(w, _line=li) for li, line in enumerate(lines) for w in line]
    new_lines, new_texts = [], [] if texts is not None else None
    for seg, src in _sources(flat, timeline):
        groups: dict[int, list[dict]] = {}
        for w in src:
            if (m := _map_word(w, seg)):
                groups.setdefault(m.pop("_line"), []).append(m)
        for li in sorted(groups):
            new_lines.append(groups[li])
            if new_texts is not None:
                new_texts.append(texts[li])
    return new_lines, new_texts


def zoom_plan(timeline: list[dict], words_out: list[dict], every: float = 4.5) -> tuple[int, list[float]]:
    """(start state, toggle times): zoom flips at every cut and about every `every` seconds of speech."""
    toggles = [seg["o"] for seg in timeline[1:]]
    for seg in timeline:
        length = seg["b"] - seg["a"]
        last = seg["o"]
        for w in words_out:  # flip on a word start inside long stretches
            if seg["o"] + 1.5 < w["s"] < seg["o"] + length - 1.5 and w["s"] - last >= every:
                toggles.append(w["s"])
                last = w["s"]
    start = 1 if timeline and timeline[0]["cold"] else 0  # the cold open is punched in
    return start, sorted({round(t, 3) for t in toggles if t > 0.05})


def zoom_expr(level: float, start: int, toggles: list[float]) -> str:
    """FFmpeg expression: 1 or `level`, flipping at each toggle time."""
    flips = "+".join(f"gte(t,{t:.3f})" for t in toggles) or "0"
    return f"(1+{level - 1:.3f}*mod({start}+{flips},2))"


# --------------------------------------------------------------------------- AI: cold open + key words

_SYSTEM = ("You are a top short-form video editor for Instagram Reels and YouTube Shorts. "
           "You know what makes viewers stop scrolling. Reply with JSON only.")


def pick_extras(words: list[dict], clip_len: float, sentences: list[dict] | None = None) -> dict:
    """{"cold": [s, e] | None, "keys": [word start times], "by": provider}. AI first, rules as fallback."""
    if not words:
        return {"cold": None, "keys": [], "by": "none"}
    if llm.available():
        listing = " ".join(f"{i}:{w['w']}" for i, w in enumerate(words))
        prompt = (
            f"Words of a {clip_len:.0f}-second clip, each as index:word.\n{listing}\n\n"
            "1) cold_open: the single most gripping phrase (about 1.5-4 seconds, 4-12 words) to play FIRST as a "
            "teaser before the clip starts: a shocking line, a punchline tease, a big claim or a question. It must "
            f"come from after the first {max(3, int(clip_len * 0.2))} seconds and make sense on its own. Give the "
            "first and last word index, or null if nothing is strong enough.\n"
            "2) keywords: 3-10 indexes of the words that carry the punch (numbers, money, names, emotional or "
            "surprising words). Never filler words.\n"
            'Return {"cold_open": {"from": int, "to": int} or null, "keywords": [int, ...]}'
        )
        try:
            reply, provider = llm.ask_json(_SYSTEM, prompt, max_tokens=2048, temperature=0.3)
            extras = _from_reply(reply, words, clip_len)
            if extras is not None:
                return {**extras, "by": provider}
        except llm.LLMError as exc:
            log.warning("AI cold-open / key words failed (%s); using rules", exc)
    return {**_rule_extras(words, clip_len, sentences or []), "by": "rules"}


def _from_reply(reply, words: list[dict], clip_len: float) -> dict | None:
    if not isinstance(reply, dict):
        return None
    n = len(words)
    keys = sorted({round(words[i]["s"], 2) for i in reply.get("keywords") or []
                   if isinstance(i, int) and 0 <= i < n})[:12]
    cold = None
    co = reply.get("cold_open")
    if isinstance(co, dict):
        try:
            i, j = int(co.get("from")), int(co.get("to"))
        except (TypeError, ValueError):
            i = j = -1
        if 0 <= i <= j < n:
            cold = _cold_span(words, i, j, clip_len)
    return {"cold": cold, "keys": keys}


def _cold_span(words: list[dict], i: int, j: int, clip_len: float) -> list[float] | None:
    while j > i and words[j]["e"] - words[i]["s"] > 4.5:  # keep teasers short
        j -= 1
    s, e = max(0.0, words[i]["s"] - 0.08), min(clip_len, words[j]["e"] + 0.15)
    if e - s < 1.0 or s < min(3.0, clip_len * 0.15):
        return None  # too short to land, or it's the clip's own opening anyway
    return [round(s, 3), round(e, 3)]


def _rule_extras(words: list[dict], clip_len: float, sentences: list[dict]) -> dict:
    def strong(t: str) -> bool:
        low = re.sub(r"[^\wऀ-ॿ₹%$]", "", t.lower())
        return bool(_NUM.search(t)) or low in _STRONG
    keys = sorted({round(w["s"], 2) for w in words if strong(w["w"])})[:10]
    best, best_score = None, 0
    for s in sentences:  # clip-relative sentences
        dur = s["e"] - s["s"]
        if not (1.2 <= dur <= 4.5) or s["s"] < max(3.0, clip_len * 0.2) or s["e"] > clip_len:
            continue
        text = s["text"]
        score = 2 * text.count("?") + 2 * text.count("!") + sum(strong(t) for t in text.split())
        if score > best_score:
            best, best_score = [round(max(0.0, s["s"] - 0.08), 3), round(min(clip_len, s["e"] + 0.15), 3)], score
    return {"cold": best, "keys": keys}


def mark_keywords(words: list[dict], keys: list[float]) -> list[dict]:
    """Flag caption words (any script: matched by time) that the AI picked as key words."""
    if not keys:
        return words
    return [{**w, "k": True} if any(abs(w["s"] - k) < 0.06 for k in keys) else w for w in words]
