"""Text helpers for English, Hindi (Devanagari) and Hinglish (Roman-script Hindi).

Word records everywhere in Flamingo look like: {"w": "text", "s": start_sec, "e": end_sec}.
"""
from __future__ import annotations

import re
import unicodedata

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
URDU_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
SENTENCE_END = (".", "?", "!", "।", "॥", "…", "۔", "؟")


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))


def has_urdu(text: str) -> bool:
    """Whisper sometimes writes spoken Hindi in Urdu letters, even partway through a video."""
    return bool(URDU_RE.search(text or ""))


def has_hindi_script(text: str) -> bool:
    """Hindi speech written in Devanagari or Urdu letters (anything that needs converting to Hinglish)."""
    return has_devanagari(text) or has_urdu(text)


def devanagari_ratio(words: list[dict]) -> float:
    if not words:
        return 0.0
    return sum(1 for w in words if has_devanagari(w["w"])) / len(words)


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def clean_text(text: str) -> str:
    """On-screen text without emoji (the subtitle renderer draws them as broken outlines)."""
    return re.sub(r"\s+", " ", _EMOJI.sub("", text)).strip()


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

# Hindi and Hinglish sentences end on the verb; without full stops in the transcript this is the best written clue.
VERB_END = set("""है हैं था थी थे हूँ हूं हो गया गयी गई गए गये होगा होगी होंगे चाहिए रहा रही रहे दिया दी लिया ली किया की करो करें
दो लो जाए जाओ देखो सुनो सकते सकता सकती hai hain tha thi the hoon hun ho gaya gayi gaye hoga hogi chahiye raha rahi rahe diya liya
kiya karo karein dekho suno sakte sakta sakti""".split())


def build_sentences(words: list[dict], *, max_len: float = 14.0, pause: float = 0.45,
                    pauses: list[float] | None = None, reactions: list[float] | None = None) -> list[dict]:
    """Split the words into complete thoughts: at punctuation, at real pauses, and after a closing verb.

    `pauses` / `reactions`: seconds of silence / of laughter or other loud sound after each word, measured from the
    audio (see listen.py). Without them the gaps between word times are used."""
    n = len(words)
    if not n:
        return []
    if pauses is None:
        pauses = [max(0.0, words[i + 1]["s"] - w["e"]) if i + 1 < n else 9.0 for i, w in enumerate(words)]
    reactions = reactions or [0.0] * n

    def bare(i: int) -> str:
        return "".join(ch for ch in words[i]["w"] if ch.isalnum() or unicodedata.category(ch).startswith("M")).lower()

    def full_stop(i: int) -> bool:
        return words[i]["w"].rstrip("\"'”’)").endswith(SENTENCE_END)

    def strength(i: int) -> float:  # how good a place this is to stop
        return pauses[i] + 0.8 * reactions[i] + (0.35 if bare(i) in VERB_END else 0.0) + (2.0 if full_stop(i) else 0.0)
    ends = [i for i in range(n) if i == n - 1 or full_stop(i) or pauses[i] >= pause or reactions[i]
            or (pauses[i] >= 0.22 and bare(i) in VERB_END)]
    # a word or two between hesitations isn't a thought: join it to the side with the shorter pause
    spans, a = [], 0
    for e in ends:
        spans.append([a, e])
        a = e + 1
    k = 0
    while len(spans) > 1 and k < len(spans):
        a, e = spans[k]
        if e - a >= 2 or words[e]["e"] - words[a]["s"] >= 1.6 or full_stop(e):
            k += 1
            continue
        before = strength(spans[k - 1][1]) if k else 99.0
        after = strength(e) if k + 1 < len(spans) else 99.0
        if min(before, after) >= 1.2:  # stands alone between long silences
            k += 1
        elif before <= after:
            spans[k - 1][1] = e
            del spans[k]
        else:
            spans[k + 1][0] = a
            del spans[k]
    out: list[tuple[int, int]] = []

    def divide(a: int, e: int) -> None:  # nobody stopped for long: use the best place there is
        if words[e]["e"] - words[a]["s"] <= max_len or e - a < 5:
            out.append((a, e))
            return
        mid = (words[a]["s"] + words[e]["e"]) / 2
        half = (words[e]["e"] - words[a]["s"]) / 2
        inner = [i for i in range(a + 2, e - 2)] or [(a + e) // 2]
        best = max(inner, key=lambda i: strength(i) - 0.5 * abs(words[i]["e"] - mid) / half)
        divide(a, best)
        divide(best + 1, e)
    for a, e in spans:
        divide(a, e)
    return [{"i": i, "w0": a, "w1": e + 1, "s": round(words[a]["s"], 2), "e": round(words[e]["e"], 2),
             "text": join_words(words[a:e + 1]), "pause": round(min(pauses[e], 9.0), 2), "react": reactions[e]}
            for i, (a, e) in enumerate(out)]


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


# Urdu letters -> Devanagari. Urdu leaves out most short vowels, so common words are listed whole.
_URDU_WORDS = {
    "ہے": "है", "ہیں": "हैं", "ہو": "हो", "ہوں": "हूँ", "میں": "में", "کے": "के", "سے": "से", "نے": "ने", "کو": "को",
    "تو": "तो", "اور": "और", "یہ": "ये", "وہ": "वो", "کہ": "कि", "نہ": "ना", "نہیں": "नहीं", "کیا": "क्या", "کیوں": "क्यों",
    "کون": "कौन", "کیسے": "कैसे", "کیسی": "कैसी", "کیسا": "कैसा", "میرا": "मेरा", "میرے": "मेरे", "میری": "मेरी",
    "تیرا": "तेरा", "تیرے": "तेरे", "تیری": "तेरी", "ایک": "एक", "اس": "उस", "ان": "उन", "ہم": "हम", "تم": "तुम", "بہت": "बहुत",
    "کچھ": "कुछ", "پھر": "फिर", "دو": "दो", "بھی": "भी", "ہی": "ही", "جو": "जो", "لئے": "लिए", "لیے": "लिए", "گیا": "गया", "ہوا": "हुआ",
}
_URDU_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ۃ": "ہ", "أ": "ا", "إ": "ا", "۔": "।",
                            "؟": "?", "،": ",", "؛": ";", "ـ": ""})
_URDU_CONS = {
    "ب": "ब", "پ": "प", "ت": "त", "ٹ": "ट", "ث": "स", "ج": "ज", "چ": "च", "ح": "ह", "خ": "ख़", "د": "द", "ڈ": "ड",
    "ذ": "ज़", "ر": "र", "ڑ": "ड़", "ز": "ज़", "ژ": "ज़", "س": "स", "ش": "श", "ص": "स", "ض": "ज़", "ط": "त", "ظ": "ज़",
    "غ": "ग़", "ف": "फ़", "ق": "क़", "ک": "क", "گ": "ग", "ل": "ल", "م": "म", "ن": "न", "ہ": "ह",
}
_ASPIRATED = {"ब": "भ", "प": "फ", "त": "थ", "ट": "ठ", "ज": "झ", "च": "छ", "द": "ध", "ड": "ढ", "ड़": "ढ़", "क": "ख", "ग": "घ"}
# letter: (at the start of a word or after a vowel, after a consonant)
_URDU_VOWELS = {"ا": ("अ", "ा"), "آ": ("आ", "ा"), "ی": ("ई", "ी"), "ے": ("ए", "े"), "و": ("ओ", "ो"), "ؤ": ("ओ", "ो")}


def _urdu_word(word: str) -> str:
    if word in _URDU_WORDS:
        return _URDU_WORDS[word]
    out: list[str] = []
    after_consonant = False
    for i, ch in enumerate(word):
        nxt = word[i + 1] if i + 1 < len(word) else ""
        if ch == "ھ":  # makes the letter before it breathy: ب + ھ = भ
            if out:
                out[-1] = _ASPIRATED.get(out[-1], out[-1])
        elif ch in _URDU_CONS:
            out.append(_URDU_CONS[ch])
            after_consonant = True
        elif ch in "یو" and nxt and (nxt in "اآےی" or i == 0):  # y / v before another vowel
            out.append("य" if ch == "ی" else "व")
            after_consonant = True
        elif ch in _URDU_VOWELS:
            out.append(_URDU_VOWELS[ch][after_consonant])
            after_consonant = False
        elif ch == "ں":
            out.append("ं")
        elif ch == "ع":
            if not out:
                out.append("अ")
        elif ch in _URDU_DIGITS:
            out.append(_URDU_DIGITS[ch])
        elif ch == "ئ":  # starts a new vowel: گئی = गई
            after_consonant = False
        # the optional vowel marks add nothing here
    return "".join(out)


_URDU_DIGITS = {chr(base + i): str(i) for base in (0x0660, 0x06F0) for i in range(10)}


def urdu_to_devanagari(text: str) -> str:
    """Rule-based Urdu letters -> Devanagari (approximate). Text without Urdu letters passes through."""
    if not has_urdu(text):
        return text
    text = unicodedata.normalize("NFKC", text).translate(_URDU_FOLD)
    return re.sub(r"[\u0600-\u06ff\u0750-\u077f]+", lambda m: _urdu_word(m.group()), text)


def transliterate_devanagari(text: str) -> str:
    """Rule-based Devanagari (or Urdu script) -> Roman Hinglish, approximate. Other text passes through."""
    text = urdu_to_devanagari(text)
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
