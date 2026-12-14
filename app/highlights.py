"""Choose the best short-form moments.

An AI provider (Gemini / OpenAI-compatible) reads the numbered transcript and proposes clips.
A fast heuristic scorer (hooks, payoffs, pacing, scene changes) always runs too: it fills gaps,
and it is the whole picker when no AI key is set, so Flamingo works fully offline.
"""
from __future__ import annotations

import bisect
import json
import logging
import re
import uuid

from app import llm

log = logging.getLogger("flamingo")


HOOK_CUES = {
    # English
    "secret", "never", "always", "stop", "mistake", "mistakes", "why", "how", "what", "nobody", "everyone",
    "truth", "actually", "biggest", "best", "worst", "money", "crazy", "insane", "shocking", "imagine",
    "story", "problem", "you", "your", "here's", "listen", "wait", "warning", "important", "trick", "hack",
    # Hinglish (Roman)
    "kya", "kyun", "kyon", "kaise", "kabhi", "sabse", "galti", "raaz", "sach", "paisa", "paise", "suno",
    "dekho", "socho", "aap", "tum", "bhai", "yaar", "zaroor", "jaroor", "matlab", "asli", "pata",
    # Hindi (Devanagari)
    "क्या", "क्यों", "कैसे", "कभी", "सबसे", "गलती", "ग़लती", "राज़", "राज", "सच", "पैसा", "पैसे", "सुनो",
    "देखो", "सोचो", "आप", "तुम", "भाई", "यार", "ज़रूर", "जरूर", "मतलब", "असली", "पता",
}
PAYOFF_CUES = {
    "so", "that's", "thats", "because", "finally", "result", "lesson", "remember", "basically", "therefore",
    "isliye", "toh", "to", "matlab", "aakhir", "akhir", "samjhe", "bas",
    "इसलिए", "तो", "मतलब", "आख़िर", "आखिर", "समझे", "बस",
}
WEAK_STARTS = {"and", "but", "or", "so", "because", "aur", "lekin", "par", "ya", "kyunki", "और", "लेकिन", "पर", "या", "क्योंकि"}

_TOKEN_RE = re.compile(r"[\wऀ-ॿ']+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


# --------------------------------------------------------------------------- heuristic

def _tok(s: dict) -> list[str]:
    if "_tok" not in s:
        s["_tok"] = _tokens(s["text"])
    return s["_tok"]


def _focus_terms(focus: str) -> set[str]:
    """Words from the user's "look for" text, used to nudge the offline scorer."""
    stop = {"the", "and", "for", "with", "about", "moments", "moment", "clips", "clip", "best", "some", "that"}
    return {t for t in _tokens(focus) if len(t) >= 3 and t not in stop}


def _score_window(sents: list[dict], scenes: list[float], target: float, focus: set[str] | None = None) -> float:
    first, last = sents[0], sents[-1]
    dur = last["e"] - first["s"]
    all_tokens = [t for s in sents for t in _tok(s)]
    if not all_tokens or dur <= 0:
        return 0.0
    first_tokens = _tok(first)

    hook = min(1.0, 0.35 * sum(t in HOOK_CUES for t in first_tokens[:14])
               + (0.4 if first["text"].rstrip().endswith("?") else 0.0)
               + (0.2 if any(ch.isdigit() for ch in first["text"]) else 0.0))
    payoff = min(1.0, 0.5 * sum(t in PAYOFF_CUES for t in _tok(last)[:8])
                 + (0.3 if last["text"].rstrip().endswith((".", "!", "।")) else 0.0))
    wps = len(all_tokens) / dur
    pacing = max(0.0, 1.0 - abs(wps - 2.7) / 2.0)
    density = min(1.0, sum(t in HOOK_CUES for t in all_tokens) / max(8.0, len(all_tokens) / 6))
    emotion = min(1.0, sum(s["text"].count("!") + s["text"].count("?") for s in sents) * 0.15)
    fit = max(0.0, 1.0 - abs(dur - target) / target)
    lo_i, hi_i = bisect.bisect_right(scenes, first["s"]), bisect.bisect_left(scenes, last["e"])
    cuts = max(0, hi_i - lo_i)
    visual = min(1.0, cuts / max(1.0, dur / 8.0))
    weak = 0.25 if first_tokens and first_tokens[0] in WEAK_STARTS else 0.0
    topic = min(1.0, sum(t in focus for t in all_tokens) / 2.0) if focus else 0.0

    score = (0.27 * hook + 0.14 * payoff + 0.18 * pacing + 0.13 * density + 0.08 * emotion
             + 0.12 * fit + 0.08 * visual + 0.25 * topic - weak)
    return round(max(0.0, min(1.0, score)) * 100, 1)


def heuristic_candidates(sentences: list[dict], scenes: list[float], lo: float, hi: float,
                         focus: str = "") -> list[dict]:
    target = (lo + hi) / 2
    terms = _focus_terms(focus)
    cands = []
    for i in range(len(sentences)):
        for j in range(i, len(sentences)):
            dur = sentences[j]["e"] - sentences[i]["s"]
            if dur > hi:
                break
            if dur >= lo:
                cands.append({"s0": i, "s1": j, "score": _score_window(sentences[i:j + 1], scenes, target, terms)})
    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands


# --------------------------------------------------------------------------- AI picker

_SYSTEM = (
    "You are an expert short-form video editor (YouTube Shorts, Instagram Reels). You pick moments from a long "
    "video transcript that will perform well as standalone vertical clips: a strong hook in the first seconds, "
    "one clear idea, emotional or surprising or useful content, and a satisfying ending. Clips must make sense "
    "without the rest of the video. The transcript may be English, Hindi (Devanagari) or Hinglish."
)


def _script_instruction(language: str, script: str) -> str:
    follow_speech = script in ("auto", "original", "", None)
    if script == "english" or language not in ("hi", "hinglish"):  # English speech keeps English titles
        return "Write title and hook in English."
    if script == "roman" or (follow_speech and language == "hinglish"):
        return "Write title and hook in Roman-script Hinglish (e.g. 'Paise bachane ka asli tareeka')."
    return "Write title and hook in Hindi (Devanagari script)."


def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def ai_candidates(sentences: list[dict], lo: float, hi: float, max_clips: int, language: str, script: str,
                  focus: str = "") -> list[dict]:
    lines = [f"[{s['i']}] {_fmt(s['s'])} {s['text']}" for s in sentences]
    # Chunk very long transcripts so smaller (OpenAI-compatible / local) models cope.
    first = (llm.available() or ["openai"])[0]
    limit = {"gemini": 300_000, "groq": 14_000}.get(first, 40_000)
    chunks: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if size + len(line) > limit and chunks[-1]:
            chunks.append([])
            size = 0
        chunks[-1].append(line)
        size += len(line) + 1
    per_chunk = max(3, -(-max_clips * 2 // len(chunks)))
    out: list[dict] = []
    for chunk in chunks:
        prompt = (
            "Transcript sentences, numbered, with start times:\n" + "\n".join(chunk) + "\n\n"
            f"Pick up to {per_chunk} of the best clips. Each clip is a continuous range of sentences "
            f"from start_sentence to end_sentence (inclusive) lasting {int(lo)}-{int(hi)} seconds. "
            "Start on a hook that stops the scroll, not mid-thought. End right on the payoff or punchline, with no "
            "trailing chatter, so the clip loops well on Reels. Clips must not overlap. "
            + (f"The creator especially wants: {focus}. Strongly prefer clips that match this. " if focus else "") +
            f"{_script_instruction(language, script)} The hook is a punchy 3-8 word on-screen text that creates curiosity (a question or bold claim).\n"
            'Return JSON: {"clips": [{"start_sentence": int, "end_sentence": int, "title": str, "hook": str, '
            '"score": int (0-100 virality), "reason": str (short, English)}]} sorted best first.'
        )
        reply, provider = llm.ask_json(_SYSTEM, prompt, temperature=0.4)
        items = reply.get("clips", []) if isinstance(reply, dict) else reply if isinstance(reply, list) else []
        for it in items:
            try:
                s0, s1 = int(it["start_sentence"]), int(it["end_sentence"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (0 <= s0 < len(sentences) and 0 <= s1 < len(sentences)):
                continue
            if s1 < s0:
                s0, s1 = s1, s0
            out.append({"s0": s0, "s1": s1, "score": float(it.get("score") or 70), "title": str(it.get("title") or "")[:120],
                        "hook": str(it.get("hook") or "")[:80], "reason": str(it.get("reason") or "")[:240],
                        "source": provider})
    return out


# --------------------------------------------------------------------------- assemble

def _fit_range(s0: int, s1: int, sentences: list[dict], lo: float, hi: float) -> tuple[int, int]:
    while sentences[s1]["e"] - sentences[s0]["s"] < lo and s1 + 1 < len(sentences) \
            and sentences[s1 + 1]["e"] - sentences[s0]["s"] <= hi:
        s1 += 1
    while sentences[s1]["e"] - sentences[s0]["s"] > hi and s1 > s0:
        s1 -= 1
    return s0, s1


def pick_clips(sentences: list[dict], scenes: list[float], duration: float, *, min_len: float = 30,
               max_len: float = 60, max_clips: int = 6, language: str = "en", script: str = "auto",
               focus: str = "", progress=lambda p, m: None) -> tuple[list[dict], str]:
    """Return (clips, method). Each clip: id, start, end, s0, s1, title, hook, score, reason, source, text."""
    if not sentences:
        return [], "none"
    lo, hi = float(min_len), float(max_len)
    method = "heuristic"
    picked: list[dict] = []

    if llm.available():
        progress(10, "AI is reading the transcript and picking highlights...")
        try:
            for c in ai_candidates(sentences, lo, hi, max_clips, language, script, focus):
                c["s0"], c["s1"] = _fit_range(c["s0"], c["s1"], sentences, lo * 0.85, hi + 1.0)  # respect the user's limits
                picked.append(c)
            method = picked[0]["source"] if picked else method
        except llm.LLMError as exc:
            log.warning("AI highlight picking failed, using heuristic only: %s", exc)
            progress(10, "AI picker unavailable; using the built-in scorer")

    progress(60, "Scoring candidates...")
    heur = heuristic_candidates(sentences, scenes, lo, hi, focus)
    if not heur and not picked:
        # video shorter than the minimum clip length: offer the whole thing
        heur = [{"s0": 0, "s1": len(sentences) - 1, "score": 50.0}]
    for h in heur:
        h.setdefault("source", "auto")
    pool = sorted(picked, key=lambda c: c["score"], reverse=True) + heur

    chosen: list[dict] = []
    for c in pool:
        if len(chosen) >= max_clips:
            break
        a, b = sentences[c["s0"]]["s"], sentences[c["s1"]]["e"]
        if any(not (c["s1"] < x["s0"] or c["s0"] > x["s1"]) for x in chosen):  # shares a sentence
            continue
        if any(not (b <= x["_a"] + 0.5 or a >= x["_b"] - 0.5) for x in chosen):
            continue
        c = dict(c, _a=a, _b=b)
        chosen.append(c)

    clips = []
    for c in sorted(chosen, key=lambda x: x["score"], reverse=True):
        s0, s1 = c["s0"], c["s1"]
        start = max(0.0, sentences[s0]["s"] - 0.15)
        prev_end = sentences[s0 - 1]["e"] if s0 > 0 else 0.0
        start = max(start, prev_end)
        end = sentences[s1]["e"] + 0.35
        if s1 + 1 < len(sentences):
            # stop before the next sentence's lead-in padding, so neighbouring clips never overlap
            end = min(end, max(sentences[s1]["e"], sentences[s1 + 1]["s"] - 0.15))
        if duration:
            end = min(end, duration)
        text = " ".join(s["text"] for s in sentences[s0:s1 + 1])
        title = c.get("title") or _auto_title(text)
        clips.append({
            "id": uuid.uuid4().hex[:8], "start": round(start, 2), "end": round(end, 2),
            "s0": s0, "s1": s1, "title": title, "hook": c.get("hook") or "",
            "score": round(float(c["score"])), "reason": c.get("reason") or "Strong hook and pacing (built-in scorer)",
            "source": c.get("source", "auto"), "text": text,
        })
    return clips, method


def _auto_title(text: str) -> str:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    t = " ".join(words[:7]).strip(" ,.;:-।")
    return (t[:1].upper() + t[1:] + "…") if t else "Highlight"


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
