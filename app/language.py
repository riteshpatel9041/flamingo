"""Text helpers for English, Hindi (Devanagari) and Hinglish (Roman-script Hindi).

Word records everywhere in Flamingo look like: {"w": "text", "s": start_sec, "e": end_sec}.
"""
from __future__ import annotations

import re
import unicodedata

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
SENTENCE_END = (".", "?", "!", "।", "॥", "…")


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))


def devanagari_ratio(words: list[dict]) -> float:
    if not words:
        return 0.0
    return sum(1 for w in words if has_devanagari(w["w"])) / len(words)


# --------------------------------------------------------------------------- punctuation

def merge_punctuation(words: list[dict], segments: list[dict]) -> list[dict]:
    """Cloud Whisper word lists carry no punctuation; the segment text does.

    When a segment's whitespace tokens line up 1:1 with its words, take the punctuated tokens.
    Otherwise mark the segment's last word as a sentence end so splitting still works.
    """
    if not segments or not words:
        return words
    out = [dict(w) for w in words]
    wi = 0
    for seg in segments:
        s_end = seg.get("e", seg.get("end", 0.0))
        idx = []
        while wi < len(out) and out[wi]["s"] < s_end - 0.01:
            idx.append(wi)
            wi += 1
        if not idx:
            continue
        tokens = (seg.get("text") or "").split()
        if len(tokens) == len(idx):
            for i, tok in zip(idx, tokens):
                if _strip_punct(tok).lower() == _strip_punct(out[i]["w"]).lower() or not _strip_punct(out[i]["w"]):
                    out[i]["w"] = tok
        last = out[idx[-1]]
        if not last["w"].endswith(SENTENCE_END) and (seg.get("text") or "").rstrip().endswith(SENTENCE_END):
            last["w"] += (seg.get("text") or "").rstrip()[-1]
    return out


def _strip_punct(t: str) -> str:
    return "".join(ch for ch in t if not unicodedata.category(ch).startswith("P"))


# --------------------------------------------------------------------------- sentences

def build_sentences(words: list[dict], *, max_len: float = 20.0, pause: float = 0.9) -> list[dict]:
    """Group words into sentences using punctuation, long pauses and a length cap."""
    sentences: list[dict] = []
    start = 0
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        dur = w["e"] - words[start]["s"]
        end_here = (
            nxt is None
            or w["w"].rstrip("\"'”’)").endswith(SENTENCE_END)
            or (nxt["s"] - w["e"] >= pause)
            or dur >= max_len
        )
        if end_here:
            chunk = words[start:i + 1]
            sentences.append({
                "i": len(sentences), "w0": start, "w1": i + 1,
                "s": round(chunk[0]["s"], 2), "e": round(chunk[-1]["e"], 2),
                "text": join_words(chunk),
            })
            start = i + 1
    return sentences


def join_words(words: list[dict]) -> str:
    return " ".join(w["w"].strip() for w in words if w["w"].strip())


# --------------------------------------------------------------------------- caption lines

def group_caption_lines(words: list[dict], *, max_words: int = 4, max_chars: int = 20,
                        gap: float = 0.6) -> list[list[dict]]:
    """Short lines (2-4 words) read best on vertical video."""
    lines: list[list[dict]] = []
    cur: list[dict] = []
    for i, w in enumerate(words):
        if cur:
            text_len = len(join_words(cur + [w]))
            if (len(cur) >= max_words or text_len > max_chars or w["s"] - cur[-1]["e"] > gap):
                lines.append(cur)
                cur = []
        cur.append(w)
        if w["w"].rstrip("\"'”’)").endswith(SENTENCE_END + (",",)) and len(cur) >= 2:
            lines.append(cur)
            cur = []
    if cur:
        # avoid a lonely last word
        if len(cur) == 1 and lines and len(lines[-1]) < max_words:
            lines[-1].extend(cur)
        else:
            lines.append(cur)
    return lines


# --------------------------------------------------------------------------- transliteration fallback
# Used only when no AI provider is available. AI transliteration (Gemini / OpenAI-compatible)
# is preferred because it restores English words to English spelling.

_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
    "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
    "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
}
_NUKTA_BASE = {"क": "क़", "ख": "ख़", "ग": "ग़", "ज": "ज़", "ड": "ड़", "ढ": "ढ़", "फ": "फ़", "य": "य़"}
_VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e",
           "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e"}
_MATRAS = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai",
           "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e"}
_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}
_VIRAMA, _NUKTA, _ANUSVARA, _CANDRA, _VISARGA = "्", "़", "ं", "ँ", "ः"


def _translit_word(word: str) -> str:
    chars = list(unicodedata.normalize("NFC", word))
    # fold consonant + nukta pairs
    folded: list[str] = []
    for ch in chars:
        if ch == _NUKTA and folded and folded[-1] in _NUKTA_BASE:
            folded[-1] = _NUKTA_BASE[folded[-1]]
        elif ch != _NUKTA:
            folded.append(ch)
    # syllables: (consonant_roman | None, vowel_roman, explicit_vowel?)
    units: list[list] = []  # [kind, roman, inherent_a]
    i = 0
    while i < len(folded):
        ch = folded[i]
        if ch in _CONS:
            nxt = folded[i + 1] if i + 1 < len(folded) else ""
            if nxt == _VIRAMA:
                units.append(["c", _CONS[ch], False])
                i += 2
                continue
            if nxt in _MATRAS:
                units.append(["c", _CONS[ch] + _MATRAS[nxt], False])
                i += 2
                continue
            units.append(["c", _CONS[ch], True])  # inherent schwa, decided later
        elif ch in _VOWELS:
            units.append(["v", _VOWELS[ch], False])
        elif ch in (_ANUSVARA, _CANDRA):
            units.append(["n", "n", False])
        elif ch == _VISARGA:
            units.append(["v", "h", False])
        elif ch in _DIGITS:
            units.append(["v", _DIGITS[ch], False])
        elif ch in _MATRAS:  # stray matra
            units.append(["v", _MATRAS[ch], False])
        else:
            units.append(["v", ch, False])
        i += 1
    # schwa deletion: drop final inherent 'a'; drop medial 'a' in V C(a) C V patterns
    n = len(units)
    keep = [u[2] for u in units]
    cons_idx = [k for k, u in enumerate(units) if u[0] == "c"]
    if cons_idx and units[cons_idx[-1]][2] and cons_idx[-1] == n - 1 and n > 1:
        keep[cons_idx[-1]] = False
    for k in range(1, n - 1):
        if units[k][0] == "c" and units[k][2]:
            prev_vocalic = units[k - 1][0] != "c" or keep[k - 1] or not units[k - 1][2] and units[k - 1][1][-1] in "aeiou"
            nxt = units[k + 1]
            next_has_vowel = nxt[0] == "c" and (not nxt[2] or keep[k + 1])
            if prev_vocalic and next_has_vowel and k >= 1 and k != cons_idx[0]:
                keep[k] = False
    out = []
    for k, (kind, roman, _) in enumerate(units):
        if kind == "n":
            nxt = units[k + 1][1] if k + 1 < n else ""
            out.append("m" if nxt[:1] in ("p", "b", "m") else "n")
            continue
        out.append(roman + ("a" if kind == "c" and keep[k] else ""))
    text = "".join(out)
    # Hinglish spelling habits at word end
    if text.endswith("aa") and len(text) > 2:
        text = text[:-1]
    if text.endswith("ee") and len(text) > 2:
        text = text[:-2] + "i"
    if text.endswith("een"):
        text = text[:-3] + "in"
    return text


def transliterate_devanagari(text: str) -> str:
    """Rule-based Devanagari -> Roman Hinglish (approximate). Non-Devanagari text passes through."""
    if not has_devanagari(text):
        return text
    parts = re.split(r"([ऀ-ॿ]+)", text)
    out = []
    for p in parts:
        if has_devanagari(p):
            out.append(_translit_word(p.replace("।", ".").replace("॥", ".")))
        else:
            out.append(p)
    result = "".join(out).replace("।", ".").replace("॥", ".")
    return result
