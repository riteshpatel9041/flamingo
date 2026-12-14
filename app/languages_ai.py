"""AI-assisted caption conversion: Devanagari -> Roman Hinglish, and -> English translation.

Word timings are kept by asking the model for exactly one output token per input token.
Falls back to the rule-based transliterator when no AI provider works.
"""
from __future__ import annotations

import json
import logging

from app import llm
from app.language import has_devanagari, join_words, transliterate_devanagari

log = logging.getLogger("flamingo")

_BATCH = 60  # small batches: a reply with the wrong word count only costs a short retry
_MIN_SPLIT = 8

_TRANSLIT_SYSTEM = (
    "You convert Hindi written in Devanagari into natural Roman-script Hinglish as Indian creators type it "
    "on social media (e.g. 'aaj hum baat karenge', 'kya aap jaante ho', 'nahi', 'accha', 'mein', 'chahiye'). "
    "Words that are really English (often written phonetically in Devanagari, like 'प्रोडक्टिविटी' or "
    "'पर्सनालिटी') must be written in normal English spelling ('productivity', 'personality'). "
    "Keep numbers and punctuation. Input is a JSON array of tokens; output a JSON object "
    '{"tokens": [...]} with EXACTLY the same number of tokens, one output token per input token, same order. '
    "Never merge or split tokens."
)


def to_roman(words: list[dict]) -> list[dict]:
    """Return a copy of `words` in Roman script (Hinglish). Non-Devanagari words are kept."""
    return roman_words(words)[0]


def roman_words(words: list[dict]) -> tuple[list[dict], bool]:
    """Like to_roman, and also says whether any word fell back to the rough letter-by-letter rules."""
    out = [dict(w) for w in words]
    if not any(has_devanagari(w["w"]) for w in out):
        return out, False
    state = {"ai": bool(llm.available()), "rough": False}
    for b in range(0, len(out), _BATCH):
        batch = out[b:b + _BATCH]
        converted = _convert([w["w"] for w in batch], state)
        for w, new in zip(batch, converted):
            text = (new or "").strip()
            if not text and has_devanagari(w["w"]):
                state["rough"] = True
            w["w"] = text if text else transliterate_devanagari(w["w"])
    return out, state["rough"]


def _convert(tokens: list[str], state: dict) -> list[str | None]:
    """AI conversion of one batch; a reply with the wrong count is retried in halves. None = use the rules."""
    if not state["ai"] or not any(has_devanagari(t) for t in tokens):
        return [None if has_devanagari(t) else t for t in tokens]
    try:
        reply, _ = llm.ask_json(_TRANSLIT_SYSTEM, _json(tokens), temperature=0.1)
    except llm.LLMError as exc:
        log.warning("AI transliteration failed (%s); using rules", exc)
        state["ai"] = False
        return [None] * len(tokens)
    cand = reply.get("tokens") if isinstance(reply, dict) else reply
    if isinstance(cand, list) and len(cand) == len(tokens) and all(isinstance(c, str) for c in cand):
        return [c if c.strip() and not has_devanagari(c) else None for c in cand]
    log.warning("Transliteration reply had %s tokens for %s inputs; retrying in halves",
                len(cand) if isinstance(cand, list) else "?", len(tokens))
    if len(tokens) < _MIN_SPLIT * 2:
        return [None] * len(tokens)
    half = len(tokens) // 2
    return _convert(tokens[:half], state) + _convert(tokens[half:], state)


_TRANSLATE_SYSTEM = (
    "Translate short spoken caption lines (Hindi, Hinglish or English) into natural, casual English for "
    "social-media captions. Keep them short. Input: JSON array of lines. Output: JSON object "
    '{"lines": [...]} with EXACTLY the same number of lines in the same order.'
)


def translate_lines(lines: list[list[dict]]) -> list[str] | None:
    """Translate caption lines to English. Returns None when no AI is available."""
    if not llm.available():
        return None
    texts = [join_words(line) for line in lines]
    result: list[str] = []
    for b in range(0, len(texts), 80):
        chunk = texts[b:b + 80]
        try:
            reply, _ = llm.ask_json(_TRANSLATE_SYSTEM, _json(chunk), temperature=0.2)
        except llm.LLMError as exc:
            log.warning("Translation failed: %s", exc)
            return None
        cand = reply.get("lines") if isinstance(reply, dict) else reply
        if not isinstance(cand, list) or len(cand) != len(chunk):
            return None
        result.extend(str(c) for c in cand)
    return result


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def roman_texts(texts: list[str]) -> list[str]:
    """Titles / hooks to Roman Hinglish in one AI call (rule-based fallback). Non-Hindi text is kept."""
    words, owner = [], []
    for i, t in enumerate(texts):
        for w in (t or "").split():
            words.append({"w": w, "s": 0.0, "e": 0.0})
            owner.append(i)
    if not any(has_devanagari(w["w"]) for w in words):
        return list(texts)
    out: list[list[str]] = [[] for _ in texts]
    for i, w in zip(owner, to_roman(words)):
        out[i].append(w["w"])
    return [" ".join(parts) for parts in out]
