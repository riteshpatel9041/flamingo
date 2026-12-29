"""Choose the best short-form moments in what is said.

1. An AI reads the numbered transcript, with pauses and crowd reactions marked, and proposes clips.
2. An "editor" pass looks at each proposal word by word, sets the exact first and last word, and rates it.
3. A last check offers the AI only places where a sentence can really end, and it chooses among those.
4. The cut points are moved into the silence next to those words and away from flash frames.
Without an AI key a fast built-in scorer (hooks, payoffs, pacing, reactions, scene changes) does the picking, so
Flamingo works fully offline.
"""
from __future__ import annotations

import bisect
import logging
import re
import uuid

from app import listen, llm
from app.language import VERB_END, has_hindi_script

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
    laugh = min(1.0, (last.get("react", 0.0) + 0.4 * sum(s.get("react", 0.0) for s in sents[1:-1])) / 2.5)
    topic = min(1.0, sum(t in focus for t in all_tokens) / 2.0) if focus else 0.0

    score = (0.27 * hook + 0.14 * payoff + 0.18 * pacing + 0.13 * density + 0.08 * emotion
             + 0.12 * fit + 0.08 * visual + 0.10 * laugh + 0.25 * topic - weak)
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


_PART = 11_000   # characters of transcript per question


def _after(s: dict) -> str:
    """What the transcript can't show: a crowd reaction or a long silence after this line."""
    if s.get("react", 0) >= 0.7:
        return f" (loud reaction or sound, {min(s['react'], 9.0):.0f}s)"
    return " (silence)" if s.get("pause", 0) >= 1.2 else ""


def ai_candidates(sentences: list[dict], lo: float, hi: float, max_clips: int, language: str, script: str,
                  focus: str = "", progress=lambda p, m: None) -> list[dict]:
    lines = [f"[{s['i']}] {_fmt(s['s'])} {s['text']}{_after(s)}" for s in sentences]
    # Part by part: free tiers and small models accept it, and no stretch of a long video is skimmed over.
    # The editor pass rates all picks the same way afterwards.
    chunks: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if size + len(line) > _PART and chunks[-1]:
            chunks.append([])
            size = 0
        chunks[-1].append(line)
        size += len(line) + 1
    per_chunk = max(3, -(-max_clips * 2 // len(chunks)))
    at_least = min(per_chunk, max(1, round(max_clips * 1.4 / len(chunks))))
    out: list[dict] = []
    for n, chunk in enumerate(chunks):
        if len(chunks) > 1:
            progress(100 * n / len(chunks), f"AI is reading the transcript (part {n + 1} of {len(chunks)})...")
        prompt = (
            "Transcript lines, numbered, with start times. Speech recognition made some mistakes. Notes in brackets "
            "come from the sound: a loud reaction after a line often means people laughed or cheered.\n" + "\n".join(chunk) + "\n\n"
            f"Pick the best {at_least} to {per_chunk} clips, spread over this part. Each clip is a continuous range of sentences "
            f"from start_sentence to end_sentence (inclusive) lasting {int(lo)}-{int(hi)} seconds. "
            "Someone who never saw the video must understand the clip: include the question or set-up the payoff needs. "
            "Start on a line that stops the scroll, never mid-thought. End right on the payoff or punchline and the "
            "reaction to it, with no trailing chatter, so the clip loops well on Reels. Clips must not overlap. Skip "
            "greetings, sponsor messages, 'like and subscribe', and moments that only work with the rest of the video. "
            "Fewer strong clips are better than weak ones. "
            + (f"The creator especially wants: {focus}. Strongly prefer clips that match this. " if focus else "") +
            f"{_script_instruction(language, script)} The hook is a punchy 3-8 word on-screen text that creates curiosity (a question or bold claim).\n"
            'Return JSON: {"clips": [{"start_sentence": int, "end_sentence": int, "title": str, "hook": str, '
            '"score": int (0-100 virality), "reason": str (short, English)}]} sorted best first.'
        )
        try:
            reply, provider = llm.ask_json(_SYSTEM, prompt, temperature=0.4, patience=90 if len(chunks) > 1 else 0)
        except llm.LLMError as exc:
            if not out:
                if n + 1 < len(chunks):
                    continue
                raise
            log.warning("Part %d of %d of the transcript was skipped: %s", n + 1, len(chunks), exc)
            continue
        for it in llm.rows(reply, "clips"):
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


# --------------------------------------------------------------------------- editor pass

_EDITOR = (
    "You are the final editor of vertical short clips. You get rough clips with every word numbered, plus some words "
    "before and after, and you set the exact cut. Reply with JSON only."
)
_ROOM = 14.0       # seconds of context shown on both sides of a rough clip
_EDITOR_CHARS = 11_000


def _numbered(words: list[dict], a: int, b: int, pauses: list[float], reactions: list[float]) -> str:
    out = []
    for i in range(a, b + 1):
        out.append(f"{i}:{words[i]['w']}")
        if reactions[i]:
            out.append(f"(reaction {reactions[i]:.0f}s)")
        elif pauses[i] >= 0.3:
            out.append("|")
    return " ".join(out)


def refine(cands: list[dict], words: list[dict], pauses: list[float], reactions: list[float], lo: float, hi: float,
           progress=lambda p, m: None) -> None:
    """Set `w0` / `w1` (first and last word) and the ratings of each candidate, in place. A clip the AI doesn't
    answer for, or answers badly, keeps its rough cut."""
    jobs = []
    for n, c in enumerate(cands):
        a, b = c["w0"], c["w1"]
        while a > 0 and words[c["w0"]]["s"] - words[a - 1]["s"] <= _ROOM:
            a -= 1
        while b + 1 < len(words) and words[b + 1]["e"] - words[c["w1"]]["e"] <= _ROOM:
            b += 1
        text = (f"CLIP {n}: rough cut is words {c['w0']}-{c['w1']}, "
                f"{listen.word_end(words[c['w1']]) - words[c['w0']]['s']:.0f} s. Idea: {c.get('title') or '-'}\n"
                f"{_numbered(words, a, b, pauses, reactions)}")
        jobs.append((n, a, b, text))
    batches: list[list] = [[]]
    for job in jobs:
        if batches[-1] and sum(len(j[3]) for j in batches[-1]) + len(job[3]) > _EDITOR_CHARS:
            batches.append([])
        batches[-1].append(job)
    queue = [b for b in batches if b]
    asked_again: set[int] = set()
    done = 0
    while queue:
        batch = queue.pop(0)
        progress(min(95, 100 * done / len(batches)), "Setting the exact start and end of each clip...")
        prompt = (
            "\n\n".join(j[3] for j in batch) + f"\n\nThese are {len(batch)} clips; answer for every one of them.\n"
            "'|' marks a real pause, '(reaction)' laughter, applause or other loud sound. For each clip choose:\n"
            "- first_word: where a complete sentence starts that hooks a stranger. Drop greetings, filler and the tail "
            "of an earlier sentence. Include the question or set-up if the ending needs it.\n"
            "- last_word: the last word of the payoff. The sentence must be finished; never stop halfway through one. "
            "Drop what comes after the payoff.\n"
            f"The result must last {int(lo)}-{int(hi)} seconds; people say about {_pace(words):.1f} words per second "
            "here. Prefer cutting next to a '|' or a reaction.\n"
            "Also copy the first 4 and the last 4 words of your choice, exactly as written.\n"
            "Then rate the result honestly from 0 to 10: hook (would a stranger stop scrolling?), payoff (does the end "
            "deliver?), clear (does it make sense alone?), feeling (funny, surprising, moving or useful?).\n"
            'Return {"clips": [{"clip": int, "first_word": int, "starts": str, "last_word": int, "ends": str, "hook": int, "payoff": int, '
            '"clear": int, "feeling": int}]}'
        )
        try:
            reply, _ = llm.ask_json(_EDITOR, prompt, max_tokens=4000, temperature=0.2, patience=70)
        except llm.LLMError as exc:
            log.warning("Editor pass failed, keeping the rough cuts: %s", exc)
            return
        log.debug("Editor reply: %s", reply)
        done += 1
        rows = {n: (a, b) for n, a, b, _ in batch}
        for it in llm.rows(reply, "clips"):
            try:
                n, first, last = int(re.sub(r"\D", "", str(it["clip"]))), int(it["first_word"]), int(it["last_word"])
                a, b = rows[n]
            except (KeyError, TypeError, ValueError):
                continue
            first = _find_quote(words, first, str(it.get("starts") or ""), a, b)
            last = _find_quote(words, last, str(it.get("ends") or ""), a, b, end=True)
            first, last = _settle(words, pauses, reactions, first, last, a, b)
            ratings = {}
            for key in ("hook", "payoff", "clear", "feeling"):
                try:
                    ratings[key] = max(0, min(10, round(float(it[key]))))
                except (KeyError, TypeError, ValueError):
                    pass
            if len(ratings) == 4:
                cands[n]["ratings"] = ratings
                cands[n]["score"] = round(10 * (0.35 * ratings["hook"] + 0.25 * ratings["payoff"]
                                                + 0.2 * ratings["clear"] + 0.2 * ratings["feeling"]))
            if a <= first < last <= b and lo * 0.9 <= listen.word_end(words[last]) - words[first]["s"] <= hi + 3:
                cands[n]["w0"], cands[n]["w1"] = first, last
        left = [j for j in batch if "ratings" not in cands[j[0]] and j[0] not in asked_again]
        if left:  # some models stop after the first clip: ask once more about the others
            asked_again.update(j[0] for j in left)
            queue.append(left)


_REACH = 12.0     # look this many seconds to both sides of a cut for a better one


def _stops(words: list[dict], pauses: list[float], reactions: list[float], i: int) -> bool:
    """Could a sentence end after word `i`? A pause alone is not enough in Hindi: in noisy videos short ones turn up in
    the middle of phrases, while a finished sentence nearly always ends on its verb."""
    word = _bare(words[i]["w"])
    follows = words[i + 1]["w"] if i + 1 < len(words) else ""
    if reactions[i] > 0:
        return True
    if words[i]["w"].rstrip().endswith((".", "!", "?", "।")):
        return not re.match(r"[a-z]", follows)            # "Pooping. is like ...": a slip of the recogniser
    after = _bare(follows)
    if word in _DANGLING or word in _CONTINUES or after in _CONTINUES or after in _THEN:
        return False
    if any(has_hindi_script(w["w"]) for w in words[max(0, i - 6):i + 7]):
        if after in _FINISHED or words[i]["w"].endswith(","):  # "aa rahi | hai"
            return False
        if any(_bare(w["w"]) in _OPENS for w in words[max(0, i - 4):i]):  # "jo moisture hai | (woh ...)"
            return False
        return word in _FINISHED or pauses[i] >= 0.9
    return pauses[i] >= 0.25


def _choices(words: list[dict], pauses: list[float], reactions: list[float], at: int, end: bool, most: int = 8) -> list[int]:
    """Places near word `at` where a clip could start (or, with `end`, stop), in order. `at` itself is one of them if
    a sentence can begin or end there, or if there is nothing better around."""
    t, near = words[at]["s"], []
    for i in range(max(0, at - 60), min(len(words), at + 61)):
        if abs(words[i]["s"] - t) <= _REACH and (
                _stops(words, pauses, reactions, i) if end else i == 0 or _stops(words, pauses, reactions, i - 1)):
            near.append(i)
    if end:  # a question wants its answer (or the laugh it gets)
        near = [i for i in near if reactions[i] or not words[i]["w"].endswith("?")] or near
    return sorted(sorted(near, key=lambda i: abs(words[i]["s"] - t))[:most]) or [at]


def check_cuts(cands: list[dict], words: list[dict], pauses: list[float], reactions: list[float], lo: float,
               hi: float) -> None:
    """A last look at every start and end, in place. The AI only chooses from places where the speaker really
    stops: it does that far better than it counts words."""
    def text(a: int, b: int) -> str:
        return " ".join(w["w"] for w in words[max(0, a):max(0, b)])

    def length(a: int, b: int) -> float:
        return listen.word_end(words[b]) - words[a]["s"]
    options, batches = {}, [[]]
    for n, c in enumerate(cands):
        a, b = c["w0"], c["w1"]
        starts = [i for i in _choices(words, pauses, reactions, a, False) if i < b]
        ends = [i for i in _choices(words, pauses, reactions, b, True, 10) if i > a]
        options[n] = (starts, ends)
        block = (
            f"CLIP {n}: {c.get('title') or '-'}\n"
            + "\n".join(f"  S{k}: (before: {text(i - 7, i)}) >>> {text(i, i + 13)}" for k, i in enumerate(starts)) + "\n"
            + "\n".join(f"  E{k}: {text(max(a, i - 15), i + 1)} <<< (after: {text(i + 1, i + 26)})" for k, i in enumerate(ends)))
        if batches[-1] and sum(map(len, batches[-1])) + len(block) > _EDITOR_CHARS:
            batches.append([])
        batches[-1].append(block)
    rows: list[dict] = []
    for blocks in filter(None, batches):
        try:
            reply, _ = llm.ask_json(_EDITOR, _cut_question(blocks, lo, hi), max_tokens=4000, temperature=0.1, patience=70)
            rows += llm.rows(reply, "clips")
        except llm.LLMError as exc:
            log.warning("The last check was skipped for %d clips: %s", len(blocks), exc)
    for it in rows:
        try:
            n, s, e = (int(re.sub(r"\D", "", str(it[k]))) for k in ("clip", "start", "end"))
            first, last = options[n][0][s], options[n][1][e]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        c = cands[n]
        for a, b in ((first, last), (c["w0"], last), (first, c["w1"])):  # both, or what still fits the length
            if a < b and lo * 0.9 <= length(a, b) <= hi + 3:
                c["w0"], c["w1"] = a, b
                break


def _cut_question(blocks: list[str], lo: float, hi: float) -> str:
    return (
        "\n\n".join(blocks) + "\n\nFor each clip choose one start (S) and one end (E). '>>>' is where the clip would "
        "start, '<<<' where it would stop; the words in brackets are left out.\n"
        "- start: the first words begin a new sentence and make sense to someone who heard nothing before.\n"
        "- end: read the last sentence before '<<<' and the words after it. The point, answer or joke has landed, and "
        "what follows is something new. Never end on a sentence that opens a new point which is only explained "
        "afterwards: the next item of a list (\"third, ...\"), an example (\"for example, suppose ...\"), a question, or "
        "a new problem (\"but the difficulty is ...\"). Then end before that sentence, or after its explanation.\n"
        f"A clip lasts {int(lo)}-{int(hi)} seconds.\n"
        'Return {"clips": [{"clip": int, "start": int, "last_sentence": str (in English: what it says), "next": str '
        '(in English: what the words after it are about), "end": int}]} with the S and E numbers, for all clips.')


# Words that carry on the sentence before them, and "then" after an "if" or "when"
_CONTINUES = set("""कि की के का को से में ने पर तक वाला वाले वाली ki ke ka ko se mein ne tak wala wale wali that which who
کہ کی کے کا کو سے میں نے پر تک والا والے والی""".split())
_THEN = set("तो ना क्योंकि to toh na kyunki because تو نا کیونکہ".split())
# These open a clause that needs a second half: "what ...", "when ...", "if ..."
_OPENS = set("जो जब अगर जैसे jo jab agar jaise جو جب اگر جیسے".split())
# Verbs a Hindi sentence ends on. "हो" and "दो" (also "two") are too often in the middle of one.
_FINISHED = (VERB_END - {"हो", "दो", "ho"}) | set("ہے ہیں تھا تھی تھے ہوں گیا گئی گئے گا گی دیا دی لیا لی رہا رہی رہے چاہیے".split())
# Words that promise more: a clip must not end on them.
_DANGLING = set("""तो और या कि लेकिन पर मगर क्योंकि जो जब अगर मतलब थर्ड फोर्थ फर्स्ट सेकंड दूसरा तीसरा चौथा फिर प्लस इस उस एक
to toh aur ya ki lekin par magar kyunki jo jab agar matlab phir is us plus and but or so because then if that which the a an
first second third fourth
اور یا لیکن مگر کیونکہ جو جب اگر مطلب پھر اس ایک""".split())


def _settle(words: list[dict], pauses: list[float], reactions: list[float], first: int, last: int, a: int, b: int):
    """Small corrections the AI can't hear: off by a word or three from where the speaker really paused, or an
    ending on "and then...". """
    def stop(i: int) -> bool:
        return _stops(words, pauses, reactions, i)
    first, last = max(a, min(b, first)), max(a, min(b, last))
    if first > a and not stop(first - 1):
        near = [i for i in range(max(a + 1, first - 3), min(b, first + 3) + 1) if stop(i - 1) and i < last]
        first = min(near, key=lambda i: abs(i - first), default=first)
    if not stop(last):
        near = [i for i in range(max(first + 1, last - 3), min(b, last + 3) + 1)
                if stop(i)]
        last = min(near, key=lambda i: abs(i - last), default=last)
    while last - first > 5 and _bare(words[last]["w"]) in _DANGLING:
        last -= 1
    return first, last


def _find_quote(words: list[dict], at: int, quote: str, a: int, b: int, end: bool = False) -> int:
    """Models quote text reliably but miscount numbers: when the two disagree, go to the nearest place that has
    the quoted words. Returns the index of the first (or, with `end`, last) quoted word."""
    want = [t for q in re.sub(r"\d+:|[|]|\(.*?\)", " ", quote).split() if (t := _bare(q))][:4]
    if len(want) < 2:
        return at
    k = len(want)
    best, best_key = at, (0, 0)
    for i in range(a, b - k + 2):
        same = sum(_bare(words[i + j]["w"]) == want[j] for j in range(k))
        place = i + k - 1 if end else i
        if same >= max(2, k - 1) and (same, -abs(place - at)) > best_key:
            best, best_key = place, (same, -abs(place - at))
    return best


def _bare(t: str) -> str:
    return "".join(_TOKEN_RE.findall(t.lower()))


def _pace(words: list[dict]) -> float:
    talk = sum(max(0.05, listen.word_end(w) - w["s"]) for w in words)
    return max(1.0, min(4.5, len(words) / max(1.0, talk)))


# --------------------------------------------------------------------------- assemble

def _fit_range(s0: int, s1: int, sentences: list[dict], lo: float, hi: float) -> tuple[int, int]:
    """Bring a range inside the length limits. Too long: drop lines from the start, the ending is the payoff."""
    def length(a: int, b: int) -> float:
        return sentences[b]["e"] - sentences[a]["s"]
    while length(s0, s1) > hi and s1 > s0:
        s0 += 1
    while length(s0, s1) < lo:
        if s0 > 0 and length(s0 - 1, s1) <= hi and sentences[s0]["s"] - sentences[s0 - 1]["e"] < 2.0:
            s0 -= 1
        elif s1 + 1 < len(sentences) and length(s0, s1 + 1) <= hi:
            s1 += 1
        else:
            break
    return s0, s1


def cut_times(w0: int, w1: int, words: list[dict], reactions: list[float], quiet: list[tuple[float, float]],
              scenes: list[float], duration: float) -> tuple[float, float, float]:
    """(start, end, end of speech or reaction): cuts inside the silence around the chosen words, keeping up to 2 s
    of laughter after the last one, and never a split second of the neighbouring shot."""
    first, last = words[w0], words[w1]
    speech = listen.word_end(last)
    before = listen.word_end(words[w0 - 1]) if w0 else 0.0
    after = words[w1 + 1]["s"] if w1 + 1 < len(words) else (duration or speech + 2)
    start = listen.snap_start(first["s"], quiet, floor=min(before, first["s"]))
    if reactions[w1]:
        speech = keep = min(after, speech + min(2.0, reactions[w1]))
        end = keep
    else:
        end = listen.snap_end(speech, quiet, max(after - 0.05, speech))
        keep = min(end, speech)
    i = bisect.bisect_right(scenes, start)
    if i < len(scenes) and scenes[i] - start <= 0.4 and scenes[i] <= first["s"] + 0.05:
        start = scenes[i]
    i = bisect.bisect_left(scenes, end) - 1
    if i >= 0 and 0 < end - scenes[i] <= 0.4 and scenes[i] >= speech - 0.05:
        end = scenes[i] - 0.03
    if duration:
        end = min(end, duration)
    return round(start, 2), round(max(end, start + 1.0), 2), round(keep, 2)


def pick_clips(sentences: list[dict], scenes: list[float], duration: float, *, min_len: float = 30,
               max_len: float = 60, max_clips: int = 6, language: str = "en", script: str = "auto",
               focus: str = "", words: list[dict] | None = None, pauses: list[float] | None = None,
               reactions: list[float] | None = None, quiet: list[tuple[float, float]] | None = None,
               progress=lambda p, m: None) -> tuple[list[dict], str]:
    """Return (clips, method). Each clip: id, start, end, title, hook, score, ratings, reason, source, text.
    `words`, `pauses`, `reactions`, `quiet` come from the transcript and listen.py; without them clips are cut at
    the sentence times."""
    if not sentences:
        return [], "none"
    lo, hi = float(min_len), float(max_len)
    method = "heuristic"
    picked: list[dict] = []

    if llm.available():
        progress(10, "AI is reading the transcript and picking highlights...")
        try:
            for c in ai_candidates(sentences, lo, hi, max_clips, language, script, focus,
                                   lambda p, m: progress(10 + p * 0.35, m)):
                c["s0"], c["s1"] = _fit_range(c["s0"], c["s1"], sentences, lo * 0.85, hi + 1.0)  # respect the user's limits
                picked.append(c)
            method = picked[0]["source"] if picked else method
        except llm.LLMError as exc:
            log.warning("AI highlight picking failed, using heuristic only: %s", exc)
            progress(10, "AI picker unavailable; using the built-in scorer")

    if words is None:  # no word list: every sentence counts as one word
        words = [{"w": s["text"], "s": s["s"], "e": s["e"]} for s in sentences]
        spans = [(i, i) for i in range(len(sentences))]
        ends = [s["e"] for s in sentences]
    else:
        spans, ends = [(s["w0"], s["w1"] - 1) for s in sentences], None
    n = len(words)
    pauses, reactions, quiet = pauses or [0.0] * n, reactions or [0.0] * n, quiet or []
    for c in picked:
        c["w0"], c["w1"] = spans[c["s0"]][0], spans[c["s1"]][1]
    picked = _without_overlaps(sorted(picked, key=lambda c: c["score"], reverse=True), max_clips + 2)
    if picked and ends is None:
        refine(picked, words, pauses, reactions, lo, hi, lambda p, m: progress(45 + p * 0.4, m))
        picked.sort(key=lambda c: c["score"], reverse=True)
    chosen = _without_overlaps(picked, max_clips)
    if chosen and ends is None:
        progress(86, "Checking every start and end...")
        check_cuts(chosen, words, pauses, reactions, lo, hi)
        chosen = _without_overlaps(chosen, max_clips)

    if len(chosen) < max(1, max_clips // 2):  # no AI, or it found very little: the built-in scorer helps out
        progress(88, "Scoring candidates...")
        heur = heuristic_candidates(sentences, scenes, lo, hi, focus)
        if not heur and not chosen:
            # video shorter than the minimum clip length: offer the whole thing
            heur = [{"s0": 0, "s1": len(sentences) - 1, "score": 50.0}]
        for h in heur:
            h.update(source="auto", w0=spans[h["s0"]][0], w1=spans[h["s1"]][1])
        chosen = _without_overlaps(chosen + heur, max_clips if not chosen else max(1, max_clips // 2))

    clips = []
    for c in sorted(chosen, key=lambda x: x["score"], reverse=True):
        if ends is None:
            start, end, keep = cut_times(c["w0"], c["w1"], words, reactions, quiet, scenes, duration)
        else:
            start = max(0.0, words[c["w0"]]["s"] - 0.15, words[c["w0"] - 1]["e"] if c["w0"] else 0.0)
            nxt = words[c["w1"] + 1]["s"] - 0.15 if c["w1"] + 1 < n else 1e9
            keep = words[c["w1"]]["e"]
            end = min(keep + 0.35, max(keep, nxt), duration or 1e9)
        text = " ".join(w["w"] for w in words[c["w0"]:c["w1"] + 1])
        clips.append({
            "id": uuid.uuid4().hex[:8], "start": round(start, 2), "end": round(end, 2), "keep_until": round(keep, 2),
            "title": c.get("title") or _auto_title(text), "hook": c.get("hook") or "",
            "score": round(float(c["score"])), "ratings": c.get("ratings"),
            "reason": c.get("reason") or "Strong hook and pacing (built-in scorer)",
            "source": c.get("source", "auto"), "text": text,
        })
    return clips, method


def _without_overlaps(cands: list[dict], limit: int) -> list[dict]:
    """The first `limit` candidates that don't share words with an earlier (better) one."""
    out: list[dict] = []
    for c in cands:
        if len(out) >= limit:
            break
        if all(c["w1"] < x["w0"] or c["w0"] > x["w1"] for x in out):
            out.append(c)
    return out


def _auto_title(text: str) -> str:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    t = " ".join(words[:7]).strip(" ,.;:-।")
    return (t[:1].upper() + t[1:] + "…") if t else "Highlight"
