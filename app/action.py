"""Clips from videos without speech: machines at work, sport, nature, cooking.

Nothing is said, so the picture and the sound decide. The video is watched once at thumbnail size, split into shots,
and every shot gets a score: does something happen, is it steady and clear, is there sound with it? If the project
allows it, an AI also looks at one still per shot, which finds the good shots far more reliably than numbers do.
A clip is then a short reel of the best shots from one stretch of the video, strongest shot first."""
from __future__ import annotations

import logging
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from app import llm

from app.config import FFMPEG
from app.listen import STEP
from app.media import _NO_WINDOW, input_args, small_decoders, stop_process

log = logging.getLogger("flamingo")

FPS, W, H = 5, 64, 36
SHEET = 30             # stills per picture sent to the AI
PIECE = (3.5, 8.5)     # seconds one shot stays on screen
EDGE = 0.25            # keep off the cuts of the original (fades, half frames)


def watch(src: str, duration: float, headers: dict | None = None, progress=lambda p: None) -> np.ndarray:
    """Every frame at 5 per second and 64x36, as one array (a 1-hour video needs about 125 MB)."""
    frame = W * H * 3
    for hw, shrink in small_decoders(src, W * 4, H * 4):
        cmd = [FFMPEG, "-v", "error", *hw, *input_args(src, headers), "-i", src, "-an", "-sn",
               "-vf", f"fps={FPS},{shrink}scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
        parts, got = [], 0
        try:
            while buf := proc.stdout.read(frame * 100):
                part = np.frombuffer(buf[:len(buf) // frame * frame], np.uint8).reshape(-1, H, W, 3)
                parts.append(part)
                got += len(part)
                progress(min(99.0, 100 * got / FPS / max(1.0, duration)))
        finally:
            proc.stdout.close()
            stop_process(proc)
        if got:
            return np.concatenate(parts)
    return np.zeros((0, H, W, 3), np.uint8)


def look(frames: np.ndarray) -> dict:
    """Per frame: movement, camera shake, detail, colour, and where the shots change."""
    grey = frames.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    n = len(grey)
    move = np.zeros(n, np.float32)
    if n > 1:
        a, b = grey[1:], grey[:-1]
        move[1:] = np.abs((a - a.mean((1, 2), keepdims=True)) - (b - b.mean((1, 2), keepdims=True))).mean((1, 2))
    # colour layout of the frame in a 4x4x4 histogram: a cut changes it, a moving machine hardly does
    q = (frames >> 6).astype(np.int32)
    code = (q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]).reshape(n, -1)
    hist = np.stack([(code == k).mean(1) for k in range(64)], 1) if n else np.zeros((0, 64))
    turn = np.zeros(n)
    if n > 1:
        turn[1:] = np.sqrt(np.maximum(0.0, 1 - np.sqrt(hist[1:] * hist[:-1]).sum(1)))
    cuts = []
    for i in range(1, n):
        usual = np.median(move[max(0, i - 4): i + 5])
        if move[i] > max(9.0, 2.6 * usual) and turn[i] > 0.2 and (not cuts or i - cuts[-1] >= 3):
            cuts.append(i)
    detail = np.abs(np.diff(grey, axis=2)).mean((1, 2)) if n else np.zeros(0)
    top = frames.max(3).astype(np.float32) if n else np.zeros((0, H, W))
    colour = ((top - frames.min(3)) / np.maximum(top, 1)).mean((1, 2)) if n else np.zeros(0)
    return {"move": move, "cuts": cuts, "detail": detail, "colour": colour, "light": grey.mean((1, 2)), "hist": hist}


def _rank(values: np.ndarray) -> np.ndarray:
    """0..1 by position among the others, so every video is judged by its own standard."""
    if len(values) < 2:
        return np.full(len(values), 0.5)
    return np.argsort(np.argsort(values)) / (len(values) - 1)


def pieces(seen: dict, db: np.ndarray, duration: float) -> list[dict]:
    """Candidate shots {a, b, score, hist}: for every shot of the original, its best few seconds."""
    n = len(seen["move"])
    edges = [0, *seen["cuts"], n]
    cand = []
    for i, j in zip(edges, edges[1:]):
        a, b = i / FPS + EDGE, min(duration or 1e9, j / FPS) - EDGE
        if b - a < PIECE[0] - 1.0:
            continue
        count = max(1, round((b - a) / 14.0))  # a long shot can be used more than once, spread out
        for k in range(count):
            lo, hi = a + (b - a) * k / count, a + (b - a) * (k + 1) / count
            length = min(PIECE[1], hi - lo)
            best = None
            for t in np.arange(lo, hi - length + 0.01, 0.6):
                s = slice(int(t * FPS), max(int(t * FPS) + 1, int((t + length) * FPS)))
                v = float(np.median(seen["move"][s][1:] if s.stop - s.start > 1 else seen["move"][s]))
                if best is None or v > best[0]:
                    best = (v, t)
            t = best[1]
            cand.append({"a": round(float(t), 2), "b": round(float(t + length), 2), "shot": (round(a, 2), round(b, 2))})
    if not cand:
        return []

    def per(key, how=np.median):
        return np.array([how(seen[key][int(c["a"] * FPS): max(int(c["a"] * FPS) + 1, int(c["b"] * FPS))]) for c in cand])
    move, detail, colour, light = per("move"), per("detail"), per("colour"), per("light")
    jerk = per("move", lambda x: float(np.percentile(x, 95) - np.median(x)))
    loud = np.array([float(db[int(c["a"] / STEP): int(c["b"] / STEP)].mean()) if int(c["a"] / STEP) < len(db) else -90.0
                     for c in cand])
    score = (0.34 * _rank(move) + 0.16 * _rank(loud) + 0.2 * _rank(detail) + 0.12 * _rank(colour) - 0.12 * _rank(jerk) + 0.1)
    for c, s, m, d, li in zip(cand, score, move, detail, light):
        if m < 0.35 or d < 2.0 or li < 14:  # a still picture, a title card, darkness
            s -= 0.6
        if duration > 60 and (c["b"] < min(8.0, 0.04 * duration) or c["a"] > duration - min(12.0, 0.06 * duration)):
            s -= 0.35  # intros and "please subscribe" endings
        c["score"] = round(float(s), 3)
        c["hist"] = seen["hist"][int(c["a"] * FPS): max(int(c["a"] * FPS) + 1, int(c["b"] * FPS))].mean(0)
    return cand


_EYES = "You choose shots for vertical reels made for people who love the subject of the video. Reply with JSON only."


def ask_ai(cand: list[dict], src: str, headers: dict | None, title: str, focus: str = "",
           progress=lambda p: None) -> str:
    """Let an AI look at one still per shot; sets `score` and `sees` in place. Returns who answered ("" = nobody)."""
    if not cand or not any(p in ("gemini", "groq") for p in llm.available()):
        return ""
    with ThreadPoolExecutor(4) as pool:
        stills = list(pool.map(lambda c: _still(src, (c["a"] + c["b"]) / 2, headers), cand))
    by = ""
    for k in range(0, len(cand), SHEET):
        progress(100 * k / len(cand))
        part = cand[k:k + SHEET]
        prompt = (f"Numbered stills from the video \"{title[:120]}\", one per shot. "
                  + (f"The creator wants: {focus}. " if focus else "") +
                  "Rate every shot 0-10. 10 = the main subject (for example a machine) is completely in view, clearly "
                  "at work, sharp and impressive. Low = parts of it cut off, far too close or far away, people just "
                  "talking, a title card, a logo, a map, nothing happening, dark or blurred. Also say in 3-8 plain "
                  "English words what is seen.\n"
                  'Return {"shots": [{"n": int, "score": int, "sees": str}]} for all of them.')
        try:
            reply, by = llm.ask_about_picture(_EYES, prompt, _sheet(stills[k:k + SHEET]))
        except llm.LLMError as exc:
            log.warning("The AI couldn't look at the shots, using motion and sound: %s", exc)
            return ""  # never mix two kinds of scores
        seen = {}
        for r in llm.rows(reply, "shots"):
            try:
                seen[int(r["n"])] = (max(0.0, min(10.0, float(r["score"]))), str(r.get("sees") or "")[:80])
            except (KeyError, TypeError, ValueError):
                continue
        if len(seen) < len(part) * 0.6:
            log.warning("The AI rated only %d of %d shots, using motion and sound", len(seen), len(part))
            return ""
        for n, c in enumerate(part):
            c["ai"], c["sees"] = seen.get(n, (4.0, ""))
    for c in cand:
        c["score"] = round(0.85 * c["ai"] / 10 + 0.15 * max(0.0, c["score"]) - (0.35 if c["ai"] < 4 else 0), 3)
    return by


def _still(src: str, at: float, headers: dict | None) -> np.ndarray:
    blank = np.zeros((180, 320, 3), np.uint8)
    cmd = [FFMPEG, "-v", "error", *input_args(src, headers), "-ss", f"{at:.2f}", "-i", src, "-frames:v", "1", "-an", "-vf",
           "scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=40, creationflags=_NO_WINDOW).stdout
    except subprocess.TimeoutExpired:
        return blank
    return np.frombuffer(out, np.uint8).reshape(180, 320, 3).copy() if len(out) == blank.size else blank


def _sheet(stills: list[np.ndarray]) -> bytes:
    import cv2
    tiles = []
    for n, f in enumerate(stills):
        cv2.rectangle(f, (0, 0), (46, 26), (0, 0, 0), -1)
        cv2.putText(f, str(n), (4, 20), 0, 0.65, (0, 255, 255), 2)
        tiles.append(f)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
    return cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def _alike(x: dict, y: dict) -> float:
    return float(np.sqrt(x["hist"] * y["hist"]).sum())


def pick_reels(cand: list[dict], *, min_len: float, max_len: float, max_clips: int, duration: float) -> list[dict]:
    """Group the best shots into clips. Each clip comes from its own stretch of the video, so it shows one job from
    start to finish; its strongest shot opens it and the rest follow in order."""
    good = [c for c in cand if c["score"] > 0.15]
    if not good:
        return []
    target = min(max_len, max(min_len, (min_len + max_len) / 2))
    have = sum(c["b"] - c["a"] for c in good)
    clips_n = max(1, min(max_clips, int(have * 0.8 // target)))
    ordered = sorted(good, key=lambda c: c["a"])
    out = []
    share = have / clips_n
    groups: list[list[dict]] = [[]]
    used = 0.0
    for c in ordered:
        if used >= share * len(groups) and len(groups) < clips_n:
            groups.append([])
        groups[-1].append(c)
        used += c["b"] - c["a"]
    for group in groups:
        chosen: list[dict] = []
        length = 0.0
        pool = sorted(group, key=lambda c: c["score"], reverse=True)
        while pool and length < target - 1.5:
            # the next best shot, but one that looks different from what is already in the clip
            best = max(pool, key=lambda c: c["score"] - 0.25 * max((_alike(c, x) for x in chosen), default=0.0))
            pool.remove(best)
            room = max_len - length
            if room < 2.5:
                break
            cut = min(best["b"] - best["a"], room)
            chosen.append({**best, "b": round(best["a"] + cut, 2)})
            length += cut
        if length < min(min_len, have) * 0.7:
            continue
        opener = max(chosen, key=lambda c: c["score"])
        mean = sum(c["score"] * (c["b"] - c["a"]) for c in chosen) / length
        parts = _whole_shots(chosen, opener, target, max_len)
        length = sum(c["b"] - c["a"] for c in parts)
        out.append({"parts": [[c["a"], c["b"]] for c in parts], "length": round(length, 2),
                    "sees": [c["sees"] for c in parts if c.get("sees")],
                    "score": int(max(1, min(99, round(100 * (mean if "ai" in opener else 0.25 + 0.9 * mean)))))})
    return sorted(out, key=lambda c: c["score"], reverse=True)


def _whole_shots(chosen: list[dict], opener: dict, target: float, max_len: float) -> list[dict]:
    """The chosen shots in playing order: the opener, then the rest as they come in the video. Jumping around inside
    one long take of the original only looks like a fault, so pieces of the same take are played through instead."""
    if len({c.get("shot") for c in chosen}) == 1 and opener.get("shot") and len(chosen) > 1:
        lo, hi = opener["shot"]                          # one single take: its best stretch, uncut
        length = min(hi - lo, max(target, sum(c["b"] - c["a"] for c in chosen)), max_len)

        def worth(t: float) -> float:
            return sum(c["score"] * max(0.0, min(c["b"], t + length) - max(c["a"], t)) for c in chosen)
        best = max(np.arange(lo, hi - length + 0.01, 0.5), key=worth)
        seen = [c["sees"] for c in chosen if c.get("sees")]
        return [{**opener, "a": round(float(best), 2), "b": round(float(best + length), 2), "sees": "; ".join(dict.fromkeys(seen))}]
    rest = sorted((c for c in chosen if c is not opener), key=lambda c: c["a"])
    out, room = [dict(opener)], max_len - sum(c["b"] - c["a"] for c in chosen)
    for c in rest:
        last, gap = out[-1], c["a"] - out[-1]["b"]
        if c.get("shot") and c["shot"] == last.get("shot") and 0 <= gap <= min(2.0, room):
            last["b"], room = c["b"], room - gap
        else:
            out.append(dict(c))
    return out


def as_clips(reels: list[dict], title: str, by: str = "") -> list[dict]:
    clips = []
    for n, r in enumerate(reels, 1):
        clips.append({"id": uuid.uuid4().hex[:8], "start": min(p[0] for p in r["parts"]), "end": max(p[1] for p in r["parts"]),
                      "parts": r["parts"], "title": f"{title[:60]} {n}" if len(reels) > 1 else title[:70], "hook": "",
                      "score": r["score"], "ratings": None, "source": by or "action",
                      "text": "", "sees": "; ".join(dict.fromkeys(r["sees"])),
                      "reason": "The best shots from one part of the video, strongest first"})
    return clips


def name_clips(clips: list[dict], title: str, how: str) -> None:
    """Titles and top lines from what the shots show (in place); keeps the video's title when no AI answers.
    `how`: the language instruction."""
    if not llm.available() or not any(c["sees"] for c in clips):
        return
    listing = "\n".join(f"CLIP {n}: {c['sees']}" for n, c in enumerate(clips))
    prompt = (f"Video: {title}\nNothing is said in these clips. What the shots show:\n{listing}\n\n"
              "For each clip write a title (under 60 characters) and a hook: the line shown on screen, at most 7 words, "
              "that makes people want to watch the machine or scene. Different wording for every clip. Only state what "
              f"the video title and the shots tell you: no invented brands, numbers or claims. {how} "
              'Return {"clips": [{"clip": int, "title": str, "hook": str}]}')
    try:
        reply, _ = llm.ask_json("You write titles for short videos that show rather than tell. Reply with JSON only.",
                                prompt, max_tokens=3000, temperature=0.6, patience=65)
    except llm.LLMError as exc:
        log.warning("No AI titles for these clips: %s", exc)
        return
    for it in llm.rows(reply, "clips"):
        try:
            c = clips[int(it["clip"])]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        c["title"] = str(it.get("title") or "").strip()[:120] or c["title"]
        c["hook"] = str(it.get("hook") or "").strip()[:80]


def is_wordless(words: list[dict], duration: float) -> bool:
    """Speech recognition hears "words" in engine noise too: a few, or the same ones over and over."""
    if not words or duration <= 0:
        return True
    different = len({w["w"].strip(" .,!?।").lower() for w in words})
    return len(words) / duration < 0.4 or (len(words) > 40 and different / len(words) < 0.12)
