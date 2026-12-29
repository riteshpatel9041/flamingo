"""Listen to a whole video once: where it goes quiet, and where something loud happens without words.

Speech-to-text gives words, but not where a speaker really stops (Hindi transcripts often carry no full stops at all)
or where a crowd laughs. Clips are cut in the quiet places, and the AI is told about the reactions."""
from __future__ import annotations

import bisect
import logging
import subprocess

import numpy as np

from app.config import FFMPEG
from app.media import _NO_WINDOW, input_args, stop_process

log = logging.getLogger("flamingo")

STEP = 0.02            # one loudness reading per 20 ms
_BLOCK, _AROUND = 1500, 1500   # thresholds are set per 30 s, looking 30 s to both sides
MIN_QUIET = 0.16       # shorter dips are just consonants
LONGEST_WORD = 0.9     # a "word" lasting longer has swallowed the pause (or laugh) after it


def loudness(src: str, headers: dict | None = None) -> np.ndarray:
    """dB per 20 ms for the whole file, read as a stream so long videos stay light on memory."""
    cmd = [FFMPEG, "-v", "error", *input_args(src, headers), "-i", src, "-vn", "-sn", "-ac", "1", "-ar", "16000",
           "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    n, parts = int(16000 * STEP), []
    try:
        while buf := proc.stdout.read(n * 2 * 3000):
            x = np.frombuffer(buf[:len(buf) // 2 * 2], np.int16).astype(np.float32) / 32768.0
            x = x[: len(x) // n * n].reshape(-1, n)
            parts.append(20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-6))
    finally:
        proc.stdout.close()
        stop_process(proc)
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def quiet_places(db: np.ndarray, min_len: float = MIN_QUIET) -> list[tuple[float, float]]:
    """(start, end) of every quiet stretch. What counts as quiet follows the sound around it."""
    quiet = np.zeros(len(db), bool)
    for a in range(0, len(db), _BLOCK):
        near = db[max(0, a - _AROUND): a + _BLOCK + _AROUND]
        floor, speech = np.percentile(near, 8), np.percentile(near, 80)
        if speech - floor >= 6:  # steady noise or music has no real pauses
            quiet[a:a + _BLOCK] = db[a:a + _BLOCK] < floor + 0.35 * (speech - floor)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]])))
    return [(round(float(a) * STEP, 2), round(float(b) * STEP, 2)) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * STEP >= min_len]


def word_end(w: dict) -> float:
    return min(w["e"], w["s"] + LONGEST_WORD)


def gaps_after(words: list[dict], db: np.ndarray, quiet: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """For every word: seconds of silence right after it, and seconds of loud sound without words (laughter,
    applause, a machine)."""
    pauses, reactions = [], []
    starts = [q[0] for q in quiet]
    total = len(db) * STEP
    for i, w in enumerate(words):
        a = word_end(w)
        b = words[i + 1]["s"] if i + 1 < len(words) else max(a, total)
        lo, hi = w["s"] + 0.4 * (a - w["s"]), max(a, b) + 0.12
        k = max(0, bisect.bisect_left(starts, lo - 1.0) - 1)
        pause = 0.0
        while k < len(quiet) and quiet[k][0] < hi:
            pause = max(pause, min(quiet[k][1], hi) - max(quiet[k][0], lo))
            k += 1
        pauses.append(round(max(0.0, pause), 2))
        loud = 0.0
        if b - a >= 0.8 and len(db):
            part = db[int(a / STEP): int(b / STEP)]
            near = db[max(0, int((a - 30) / STEP)): int((b + 30) / STEP)]
            if len(part) and len(near):
                floor, speech = np.percentile(near, 8), np.percentile(near, 80)
                loud = float((part > floor + 0.6 * (speech - floor)).sum()) * STEP
        reactions.append(round(loud, 1) if loud >= 0.7 else 0.0)
    return pauses, reactions


def snap_start(t: float, quiet: list[tuple[float, float]], floor: float = 0.0) -> float:
    """Begin just before the voice starts. `floor`: never earlier than this (the end of the word before)."""
    for a, b in _near(quiet, t):
        if a <= t + 0.05 and t - 0.45 <= b <= t + 0.3:
            return round(max(0.0, a, b - 0.12), 2)
    return round(max(0.0, floor, t - 0.12), 2)


def snap_end(t: float, quiet: list[tuple[float, float]], ceiling: float) -> float:
    """Stop where the voice stops, with a little air. `ceiling`: never later than this (the next word)."""
    for a, b in _near(quiet, t):
        if t - 0.5 <= a <= t + 0.45:  # the voice stopped at `a`, so anything after it is safe
            return round(min(b, a + 0.35, max(a + 0.08, ceiling)), 2)
    return round(max(t, min(ceiling, t + 0.3)), 2)


def _near(quiet: list[tuple[float, float]], t: float) -> list[tuple[float, float]]:
    i = bisect.bisect_left(quiet, (t, 0.0))
    around = quiet[max(0, i - 3): i + 3]
    return sorted(around, key=lambda q: min(abs(q[0] - t), abs(q[1] - t)))
