"""AI-assisted caption conversion: Devanagari or Urdu script -> Roman Hinglish, and -> English translation.

Word timings are kept by asking the model for exactly one output token per input token.
Falls back to the rule-based transliterator when no AI provider works.
"""
from __future__ import annotations

import json
import logging
from typing import Callable

from app import llm
from app.language import has_hindi_script, has_urdu, join_words, transliterate_devanagari, urdu_to_devanagari

log = logging.getLogger("flamingo")

_BATCH = 60  # small batches: a reply with the wrong word count only costs a short retry
_MIN_SPLIT = 8

_TRANSLIT_SYSTEM = (
    "You convert spoken Hindi written in Devanagari or Urdu script into natural Roman-script Hinglish as Indian creators type it "
    "on social media (e.g. 'aaj hum baat karenge', 'kya aap jaante ho', 'nahi', 'accha', 'mein', 'chahiye'). "
    "Words that are really English (often written phonetically, like 'प्रोडक्टिविटी' or "
    "'पर्सनालिटी') must be written in normal English spelling ('productivity', 'personality'). "
    "Keep numbers and punctuation. Input is a JSON array of tokens; output a JSON object "
    '{"tokens": [...]} with EXACTLY the same number of tokens, one output token per input token, same order. '
    "Never merge or split tokens."
)


_DEVANAGARI_SYSTEM = (
    "The input is spoken Hindi; some words were written in Urdu script by mistake. Rewrite those words in "
    "normal Hindi spelling in Devanagari. Keep every other token, numbers and punctuation unchanged. "
    "Input is a JSON array of tokens; output a JSON object "
    '{"tokens": [...]} with EXACTLY the same number of tokens, one output token per input token, same order. '
    "Never translate, merge or split tokens."
)


def to_roman(words: list[dict]) -> list[dict]:
    """Return a copy of `words` in Roman script (Hinglish). Words already in Roman script are kept."""
    return roman_words(words)[0]


def roman_words(words: list[dict]) -> tuple[list[dict], bool]:
    """Like to_roman, and also says whether any word fell back to the rough letter-by-letter rules."""
    return _convert_words(words, _TRANSLIT_SYSTEM, has_hindi_script, transliterate_devanagari)


def devanagari_words(words: list[dict]) -> tuple[list[dict], bool]:
    """Words that Whisper wrote in Urdu letters, in Devanagari. Everything else is kept."""
    return _convert_words(words, _DEVANAGARI_SYSTEM, has_urdu, urdu_to_devanagari)


def _convert_words(words: list[dict], system: str, needs: Callable[[str], bool],
                   rules: Callable[[str], str]) -> tuple[list[dict], bool]:
    """Convert the words that `needs` picks out, by AI or else by `rules`; True when any used the rules."""
    out = [dict(w) for w in words]
    if not any(needs(w["w"]) for w in out):
        return out, False
    state = {"ai": bool(llm.available()), "system": system, "needs": needs}
    rough = False
    for b in range(0, len(out), _BATCH):
        batch = out[b:b + _BATCH]
        converted = _convert([w["w"] for w in batch], state)
        for w, new in zip(batch, converted):
            text = (new or "").strip()
            if not text and needs(w["w"]):
                rough = True
            w["w"] = text if text else rules(w["w"])
    return out, rough


def _convert(tokens: list[str], state: dict) -> list[str | None]:
    """AI conversion of one batch; a reply with the wrong count is retried in halves. None = use the rules."""
    needs = state["needs"]
    if not state["ai"] or not any(needs(t) for t in tokens):
        return [None if needs(t) else t for t in tokens]
    try:
        reply, _ = llm.ask_json(state["system"], _json(tokens), temperature=0.1)
    except llm.LLMError as exc:
        log.warning("AI transliteration failed (%s); using rules", exc)
        state["ai"] = False
        return [None] * len(tokens)
    cand = reply.get("tokens") if isinstance(reply, dict) else reply
    if isinstance(cand, list) and len(cand) == len(tokens) and all(isinstance(c, str) for c in cand):
        return [c if c.strip() and not needs(c) else None for c in cand]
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


_CHECK_SYSTEM = (
    "You proofread captions made by speech recognition from casual Hindi, Hinglish or English talk. The recogniser "
    "writes down what words SOUND like, so mistakes are sound-alikes: 'pro fees' for 'coffees', 'aluminum bad' for "
    "'Allahabad', 'mobile seekha' for 'mobile se kha'. First read the whole conversation to understand it. Then list every "
    "word that is not a real word, or that makes no sense where it stands, and what was most likely said (use the "
    "topic, places and names). Leave alone: correct words, informal spelling, slang, grammar, repeated words and "
    "names. Keep the captions' script. "
    'Return {"fixes": [{"line": int, "wrong": str, "right": str}]}: `wrong` is copied exactly from that line; '
    "`right` is an empty string when you cannot tell. Return an empty list if everything makes sense."
)


def check_captions(texts: list[str], about: str = "") -> list[dict]:
    """Words in caption lines that look misheard: [{"line", "wrong", "right"}]. Raises LLMError without a working AI."""
    listing = "\n".join(f"{i}: {t}" for i, t in enumerate(texts))
    reply, _ = llm.ask_json(_CHECK_SYSTEM, f"Video: {about}\n\nThe conversation:\n{' '.join(texts)}\n\n"
                            f"The same, by caption line:\n{listing}", max_tokens=3000, temperature=0.1)
    out, seen = [], set()
    for fix in (reply.get("fixes") if isinstance(reply, dict) else None) or []:
        try:
            line, wrong, right = int(fix["line"]), str(fix["wrong"]).strip(), str(fix.get("right") or "").strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= line < len(texts) or not wrong or wrong not in texts[line] or (line, wrong) in seen:
            continue  # the AI misquoted a line: nothing to point at
        if right.lower() == wrong.lower() or len(right) > 60:
            continue
        seen.add((line, wrong))
        out.append({"line": line, "wrong": wrong, "right": right})
    return out


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def roman_texts(texts: list[str]) -> list[str]:
    """Titles / hooks to Roman Hinglish in one AI call (rule-based fallback). Non-Hindi text is kept."""
    words, owner = [], []
    for i, t in enumerate(texts):
        for w in (t or "").split():
            words.append({"w": w, "s": 0.0, "e": 0.0})
            owner.append(i)
    if not any(has_hindi_script(w["w"]) for w in words):
        return list(texts)
    out: list[list[str]] = [[] for _ in texts]
    for i, w in zip(owner, to_roman(words)):
        out[i].append(w["w"])
    return [" ".join(parts) for parts in out]
