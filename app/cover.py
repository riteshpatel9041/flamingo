"""Designed Reel covers: the best face moment of the clip, punched in, with a short bold title.

* frames are scored on face size, sharpness, how centred the face is, a smile/open-mouth hint from the
  face landmarks, and whether they fall in the clip's cold-open (most gripping) line
* the title is 2-4 curiosity words from the AI (one word coloured), kept inside the middle 3:4 area that
  Instagram's profile grid shows
"""
from __future__ import annotations

import logging
import math
import re
import subprocess
from pathlib import Path

from app import llm, textfit
from app.config import FFMPEG
from app.language import has_devanagari
from app.media import input_args, sample_frames
from app.options import ass_colour
from app.reframe import _detector

log = logging.getLogger("flamingo")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ZOOM = 1.3          # punch-in on the face compared with a full-height 9:16 crop
FACE_AT = 0.56      # face centre this far down the cover (the title sits above it)


# --------------------------------------------------------------------------- best frames

def face_score(f, w: int, h: int, sharpness: float) -> float:
    """How good a YuNet face (x, y, w, h, 5 landmarks, confidence) is for a cover; 0 = unusable.
    Wants: a real, front-facing, fully visible, big, sharp face; a smile or open mouth is a bonus."""
    x, y, fw, fh, conf = (float(v) for v in (f[0], f[1], f[2], f[3], f[14]))
    (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = [(float(f[4 + 2 * i]), float(f[5 + 2 * i]))
                                                                 for i in range(5)]
    if conf < 0.7 or fw < w * 0.04:
        return 0.0
    eye_d = math.dist((rex, rey), (lex, ley))
    if eye_d < fw * 0.25:                      # profile, or not a face at all (hands, knitted hats)
        return 0.0
    mid = (rex + lex) / 2
    yaw = abs(nx - mid) / eye_d                # 0 = looking at the camera
    eyes_y, mouth_y = (rey + ley) / 2, (rmy + lmy) / 2
    if not (eyes_y < ny < mouth_y) or yaw > 0.45:
        return 0.0
    edge = 0.45 if x < w * 0.01 or x + fw > w * 0.99 or y < 0 or y + fh > h * 0.99 else 1.0  # cut off
    if (y + fh / 2) / h < 0.2:                 # head at the very top: would sit under the cover title
        edge *= 0.6
    centred = 1 - abs((x + fw / 2) / w - 0.5)
    mouth = math.dist((rmx, rmy), (lmx, lmy)) / eye_d       # wider when smiling / laughing
    size = math.sqrt(min(fw * fh / (w * h), 0.12))           # beyond this, bigger doesn't help
    return round(conf ** 4 * size * math.log1p(sharpness) * edge * (0.6 + 0.4 * centred)
                 * (1.15 - 0.5 * yaw) * (1 + max(0.0, min(0.4, mouth - 0.85))), 4)


def candidates(src: str, start: float, dur: float, src_w: int, src_h: int, headers: dict | None = None,
               prefer: tuple[float, float] | None = None, limit: int = 8) -> list[dict]:
    """Best cover moments first: [{"t" (clip-relative), "cx", "cy", "fw", "fh" (source pixels), "score"}]."""
    import cv2
    found: list[dict] = []
    det = None
    for t, frame in sample_frames(src, start, dur, fps=2.0, height=360, src_w=src_w, src_h=src_h, headers=headers):
        h, w = frame.shape[:2]
        if det is None:
            det = _detector(w, h)
            if det is None:
                return []
        _, faces = det.detect(frame)
        if faces is None or len(faces) == 0:
            continue
        f = max(faces, key=lambda f: face_score(f, w, h, 1.0))
        x, y, fw, fh = (float(v) for v in f[:4])
        x0, y0 = max(0, int(x)), max(0, int(y))
        roi = cv2.cvtColor(frame[y0:int(y + fh), x0:int(x + fw)], cv2.COLOR_BGR2GRAY)
        if roi.size < 100:
            continue
        score = face_score(f, w, h, float(cv2.Laplacian(roi, cv2.CV_64F).var()))
        if score <= 0:
            continue
        if prefer and prefer[0] <= t <= prefer[1]:
            score *= 1.25
        k = src_w / w
        found.append({"t": round(t, 2), "cx": (x + fw / 2) * k, "cy": (y + fh / 2) * k, "fw": fw * k, "fh": fh * k,
                      "score": round(score, 4)})
    best: list[dict] = []
    for c in sorted(found, key=lambda c: c["score"], reverse=True):
        if all(abs(c["t"] - b["t"]) >= 1.5 for b in best):  # spread the choices out
            best.append(c)
        if len(best) >= limit:
            break
    return best


def face_crop(c: dict, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """9:16 crop (w, h, x, y) around a face, punched in, with room for the title above it."""
    ch = min(src_h, src_w * 16 / 9) / ZOOM
    ch = max(ch, c["fh"] * 2.6)  # never crop tighter than a head-and-shoulders shot
    cw = ch * 9 / 16
    if cw > src_w or ch > src_h:
        scale = min(src_w / cw, src_h / ch)
        cw, ch = cw * scale, ch * scale
    x = min(max(0.0, c["cx"] - cw / 2), src_w - cw)
    y = min(max(0.0, c["cy"] - FACE_AT * ch), src_h - ch)
    even = lambda v: int(v) // 2 * 2  # noqa: E731
    return even(cw), even(ch), even(x), even(y)


# --------------------------------------------------------------------------- title

def cover_title(title: str, hook: str, text: str, language: str, script: str) -> dict:
    """{"text": 2-4 words, "emphasis": the word to colour}. AI first, the clip title as fallback."""
    if llm.available():
        from app.highlights import _script_instruction  # same language rules as titles and hooks
        prompt = (f"Reel title: {title}\nHook line: {hook}\nWhat is said: {text[:1500]}\n\n"
                  "Write the text for this Reel's cover thumbnail: 2-4 words, big and bold, that make people tap "
                  "(a bold claim, a shock or a question; no emoji). Do not just repeat the hook. "
                  f"{_script_instruction(language, script).replace('title and hook', 'it')} "
                  'Also give the one word to colour. Return {"text": str, "emphasis": str}')
        try:
            reply, _ = llm.ask_json("You design viral thumbnails. Reply with JSON only.", prompt, max_tokens=512,
                                    temperature=0.7)
            words = clean_text(str(reply.get("text", ""))).split() if isinstance(reply, dict) else []
            if 1 <= len(words) <= 6:
                return {"text": " ".join(words), "emphasis": str(reply.get("emphasis") or "").strip()}
        except llm.LLMError as exc:
            log.warning("AI cover title failed (%s); using the clip title", exc)
    words = (title or hook or "Watch this").split()[:4]
    return {"text": " ".join(words), "emphasis": max(words, key=len) if words else ""}


def ideas(title: str, hook: str, text: str, language: str, script: str) -> dict:
    """Three hook lines and three cover titles (`*word*` marks the coloured word) for the user to pick from."""
    from app.highlights import _script_instruction
    prompt = (f"Reel title: {title}\nCurrent hook: {hook}\nWhat is said: {text[:1500]}\n\n"
              "Give 3 options of each, every option a different angle (a question, a bold claim, a surprising fact):\n"
              "- hooks: the text shown at the top of the Reel, 3-8 words, makes people keep watching.\n"
              "- covers: the cover thumbnail text, 2-4 big bold words that make people tap. Put *asterisks* around "
              "the one word to colour.\nNo emoji. Do not repeat the current hook. "
              f"{_script_instruction(language, script).replace('title and hook', 'them')} "
              'Return {"hooks": [str, str, str], "covers": [str, str, str]}')
    reply, _ = llm.ask_json("You write viral short-video hooks and thumbnails. Reply with JSON only.", prompt,
                            max_tokens=700, temperature=0.9)
    reply = reply if isinstance(reply, dict) else {}

    def pick(key: str, lo: int, hi: int, limit: int) -> list[str]:
        out: list[str] = []
        for item in reply.get(key) or []:
            t = clean_text(str(item))[:limit]
            n = len(t.replace("*", " ").split())
            if lo <= n <= hi and t.lower() not in (o.lower() for o in out) and t.lower() != hook.lower().strip():
                out.append(t)
        return out[:3]
    covers = [c if "*" in c else _mark(c) for c in pick("covers", 1, 6, 60)]
    return {"hooks": pick("hooks", 2, 12, 80), "covers": covers}


def _mark(text: str, emphasis: str = "") -> str:
    """`*word*` around the word to colour (the given one, else the longest)."""
    words = text.split()
    if not words:
        return text
    target = next((w for w in words if emphasis and _bare(w) == _bare(emphasis)), max(words, key=len))
    return " ".join(f"*{w}*" if w is target else w for w in words)


def _emphasis(text: str, emphasis: str) -> tuple[str, str]:
    """`*word*` in the user's text picks the coloured word; otherwise the given one (or the longest)."""
    m = re.search(r"\*([^*]+)\*", text)
    if m:
        return text.replace("*", ""), m.group(1).strip()
    words = text.split()
    if emphasis and any(_bare(w) == _bare(emphasis) for w in words):
        return text, emphasis
    return text, max(words, key=len) if words else ""


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def clean_text(text: str) -> str:
    """Cover text without emoji (the subtitle renderer draws them as broken outlines)."""
    return re.sub(r"\s+", " ", _EMOJI.sub("", text)).strip()


def _bare(w: str) -> str:
    return re.sub(r"[^\wऀ-ॿ]", "", w.lower())


def _wrap(words: list[str], limit: int) -> list[list[str]]:
    lines: list[list[str]] = [[]]
    for w in words:
        if lines[-1] and len(" ".join(lines[-1] + [w])) > limit:
            lines.append([])
        lines[-1].append(w)
    return lines


_JOINED = re.compile(r"(?<=[a-z])(?=[A-Z])")


def _split_joined(text: str) -> str:
    """The AI sometimes glues a title together ("RainyHomeSecret"): give long ones their spaces back."""
    return " ".join(_JOINED.sub(" ", w) if len(w.strip("*")) >= 10 else w for w in text.split())


def title_ass(text: str, emphasis: str, colour: str, out: Path) -> Path:
    """The cover title as an ASS overlay (1080x1920 layout, inside the 3:4 grid-safe area)."""
    text, emphasis = _emphasis(_split_joined(clean_text(text)), emphasis)
    coloured = {_bare(w) for w in emphasis.split()} - {""}
    deva = has_devanagari(text)
    words = text.split() if deva else text.upper().split()
    size = 150 if len(text) <= 14 else 128 if len(text) <= 24 else 108
    lines = _wrap(words, 11 if size >= 150 else 14)
    font = "Noto Sans Devanagari" if deva else "Arial Black"
    widest = max((textfit.width(" ".join(ln), font, size) for ln in lines), default=0) * 1.1  # coloured words are 110%
    size = int(size * textfit.fit_scale(widest, textfit.FRAME_W - 2 * (60 + 12)))  # margins and outline
    hi = ass_colour(colour)

    def fmt(w: str) -> str:
        w = w.replace("{", "(").replace("}", ")")
        if _bare(w) in coloured:
            return f"{{\\c{hi}&\\fscx110\\fscy110}}{w}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
        return w

    body = "\\N".join(" ".join(fmt(w) for w in line) for line in lines)
    out.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        f"Style: T,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,12,6,8,60,60,300,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,0:00:00.00,0:01:00.00,T,,0,0,0,,{body}\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------- image

def make_cover(*, video_src: str, headers: dict | None, at: float, face: dict | None, src_w: int, src_h: int,
               plan: dict, clip_t: float, out_w: int, out_h: int, title: str, emphasis: str, colour: str,
               workdir: Path, out_path: Path) -> Path | None:
    """Render the cover JPG. `at`: absolute source time; `clip_t`: the same moment relative to the clip."""
    from app.render import ensure_fonts, layout_chain
    ensure_fonts(workdir)
    ass = title_ass(title, emphasis, colour, workdir / "cover.ass") if title.strip() else None
    look = "eq=contrast=1.08:saturation=1.25:brightness=0.01,unsharp=5:5:0.5,vignette=PI/6"
    text = f",ass={ass.name}:fontsdir=fonts" if ass else ""
    text += ",scale=out_range=pc,format=yuvj420p"  # JPEG wants full-range colour
    if face:
        cw, ch, x, y = face_crop(face, src_w, src_h)
        graph = f"[0:v]crop={cw}:{ch}:{x}:{y},scale={out_w}:{out_h}:flags=lanczos,setsar=1,{look}{text}[c]"
    else:  # no face: the clip's own framing at that moment
        graph = layout_chain(plan, "0:v", "lay", out_w, out_h, shift=clip_t) + f";[lay]{look}{text}[c]"
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *input_args(video_src, headers),
           "-ss", f"{max(0.0, at):.3f}", "-i", video_src, "-filter_complex", graph, "-map", "[c]",
           "-frames:v", "1", "-q:v", "2", str(out_path)]
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, creationflags=_NO_WINDOW)
    if res.returncode != 0 or not out_path.is_file():
        log.warning("Cover image failed: %s", res.stderr.decode("utf-8", "replace")[-400:])
        return None
    return out_path


def embed_cover(video: Path, cover: Path) -> bool:
    """Store the cover inside the MP4 (phone galleries, WhatsApp and Windows show it as the thumbnail)."""
    tmp = video.with_name(video.stem + ".cover" + video.suffix)
    res = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-i", str(cover),
                          "-map", "0:v:0", "-map", "0:a?", "-map", "1", "-c", "copy", "-disposition:v:1", "attached_pic",
                          "-movflags", "+faststart", str(tmp)], capture_output=True, creationflags=_NO_WINDOW)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > video.stat().st_size * 0.9:
        tmp.replace(video)
        return True
    tmp.unlink(missing_ok=True)
    log.warning("Embedding the cover failed: %s", res.stderr.decode("utf-8", "replace")[-300:])
    return False

