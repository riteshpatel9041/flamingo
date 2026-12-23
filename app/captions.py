"""Burned-in captions as ASS subtitles (rendered by FFmpeg's libass).

Supports Latin (English / Roman Hinglish) and Devanagari (Hindi) with a font that has Hindi glyphs.
"""
from __future__ import annotations

from pathlib import Path

from app import textfit
from app.config import FONTS_DIR
from app.language import clean_text, group_caption_lines, has_devanagari, join_words
from app.options import ass_colour

STYLES = {
    # name: (highlight colour BGR hex, uppercase latin, border style, description)
    "karaoke": {"hi": "&H0000E5FF", "upper": True, "box": False, "label": "Bold, active word yellow"},
    "neon": {"hi": "&H0066FF33", "upper": True, "box": False, "label": "Bold, active word green"},
    "boxed": {"hi": None, "upper": False, "box": True, "label": "White text on dark box"},
    "clean": {"hi": None, "upper": False, "box": False, "label": "Simple white text"},
}

LATIN_FONT = "Arial Black"
DEVANAGARI_FONT = "Noto Sans Devanagari" if any(FONTS_DIR.glob("NotoSansDevanagari*")) else "Nirmala UI"


SIDE = 70                 # caption margin left and right, in pixels of the 1080-wide layout
HOOK_SIDE = 80            # the same for the top text's card
HOOK_PAD_X, HOOK_PAD_Y, HOOK_ROUND = 36, 20, 28   # space around the text in its card, corner radius
HOOK_LINES = 3            # shrink the top text rather than use more lines than this
HOOK_TOP = 230            # usual place of the top text, in pixels from the top (of 1920)
HOOK_LOOKS = {"light": ("&H00FFFFFF", "&H00141414"), "dark": ("&H00201C1C", "&H00FFFFFF")}  # card, text (BGR)
KEY, POP, KEY_POP = 112, 108, 118   # size (%) of a key word, the spoken word, a spoken key word
ONE_LINE = 0.75           # shrink a caption this far to keep it on one line; past that, let it wrap


def ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def line_limits(style: str = "karaoke", words_per_line: int | str = 0) -> tuple[int, int]:
    """(max words, max characters) per caption line."""
    n = int(words_per_line or 0)
    if n > 0:
        return n, max(10, n * 9)
    upper = STYLES.get(style, STYLES["karaoke"])["upper"]
    return (3, 18) if upper else (4, 22)


def hook_layout(hook: str) -> dict | None:
    """The top text split into even lines, with its size and the card around it (pixels, 1080x1920 layout)."""
    words = clean_text(_clean(hook)).split()
    if not words:
        return None
    font, size = (DEVANAGARI_FONT, 78) if has_devanagari(hook) else (LATIN_FONT, 64)
    room = textfit.FRAME_W - 2 * (HOOK_SIDE + HOOK_PAD_X)
    size = int(size * textfit.fit_scale(max(textfit.width(w, font, size) for w in words), room))

    def wrap(limit: float) -> list[str]:
        lines = [words[0]]
        for w in words[1:]:
            if textfit.width(f"{lines[-1]} {w}", font, size) <= limit:
                lines[-1] += f" {w}"
            else:
                lines.append(w)
        return lines
    while len(wrap(room)) > HOOK_LINES and size > 34:
        size -= 2
    lines = wrap(room)
    for limit in range(int(room), 200, -20):  # the narrowest wrap with as few lines: "even" lines, no lonely word
        tighter = wrap(limit)
        if len(tighter) > len(lines) or max(textfit.width(x, font, size) for x in tighter) > room:
            break
        lines = tighter
    return {"lines": lines, "font": font, "size": size,
            "w": int(max(textfit.width(x, font, size) for x in lines)) + 2 * HOOK_PAD_X,
            "h": len(lines) * size + 2 * HOOK_PAD_Y}


def hook_place(height: int, face_rows: list[float] | None, captions_top: float | None, where: str = "auto") -> int:
    """Where the top text's card starts (pixels from the top). `face_rows`: how often a face covers each slice of
    the picture's height. Auto keeps the usual place unless faces are often there and another place is clearer."""
    low = int(min(1130, captions_top if captions_top is not None else 1130) - height - 36)
    low = max(HOOK_TOP, low)
    if where != "auto" or not face_rows:
        return low if where == "low" else HOOK_TOP

    def covered(y: int) -> float:
        n = len(face_rows)
        a, b = int(y / 1920 * n), int((y + height - 1) / 1920 * n) + 1
        return max(face_rows[a:b] or [0.0])
    if covered(HOOK_TOP) <= 0.1:
        return HOOK_TOP
    # (place, how much we'd rather not use it): higher up is close to the app's own buttons
    return min(((HOOK_TOP, 0.0), (150, 0.05), (low, 0.1)), key=lambda p: covered(p[0]) + p[1])[0]


def _card(w: float, h: float, r: float) -> str:
    """Rounded rectangle as an ASS drawing."""
    k = r * 0.45
    pts = (f"m {r:.0f} 0 l {w - r:.0f} 0 b {w - k:.0f} 0 {w:.0f} {k:.0f} {w:.0f} {r:.0f} "
           f"l {w:.0f} {h - r:.0f} b {w:.0f} {h - k:.0f} {w - k:.0f} {h:.0f} {w - r:.0f} {h:.0f} "
           f"l {r:.0f} {h:.0f} b {k:.0f} {h:.0f} 0 {h - k:.0f} 0 {h - r:.0f} "
           f"l 0 {r:.0f} b 0 {k:.0f} {k:.0f} 0 {r:.0f} 0")
    return pts


def build_ass(words: list[dict], out_path: Path, *, clip_len: float, style: str = "karaoke",
              hook: str = "", hook_seconds: float = 3.0, line_texts: list[str] | None = None,
              lines: list[list[dict]] | None = None, size_pct: float = 100, pos_pct: float = 29,
              words_per_line: int | str = 0, uppercase: str = "auto", highlight: str | None = None,
              show_captions: bool = True, keyword_colour: str | None = None, hook_top: int = HOOK_TOP,
              hook_look: str = "light") -> Path:
    """`words` have clip-relative times. `line_texts` replaces line text (translations: no word highlight).

    The script is laid out for 1080x1920; libass scales it to the real output size."""
    cfg = STYLES.get(style, STYLES["karaoke"])
    devanagari = any(has_devanagari(w["w"]) for w in words) or any(has_devanagari(t) for t in line_texts or [])
    font = DEVANAGARI_FONT if devanagari else LATIN_FONT
    base = 94 if devanagari else 80          # Devanagari looks smaller at the same point size
    size = int(round(base * max(0.4, size_pct / 100)))
    if uppercase == "on":
        upper = not devanagari
    elif uppercase == "off":
        upper = False
    else:
        upper = cfg["upper"] and not devanagari  # mixed Hindi + CAPS English looks unbalanced
    hi_colour = cfg["hi"]
    if hi_colour and highlight:
        hi_colour = ass_colour(highlight)
    margin_v = int(round(1920 * max(0.0, min(0.9, pos_pct / 100))))
    if lines is None:
        mw, mc = line_limits(style, words_per_line)
        lines = group_caption_lines(words, max_words=mw, max_chars=mc)
    if not show_captions:
        lines, line_texts = [], None

    top = hook_layout(hook)
    card, ink = HOOK_LOOKS.get(hook_look, HOOK_LOOKS["light"])
    border_style, outline, shadow, back = (3, 18, 0, "&H99000000") if cfg["box"] else (1, 7, 3, "&H80000000")
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\nYCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        f"Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,{back},-1,0,0,0,100,100,0,0,"
        f"{border_style},{outline},{shadow},2,{SIDE},{SIDE},{margin_v},1\n"
        f"Style: Hook,{top['font'] if top else font},{top['size'] if top else 64},{ink},{ink},{ink},{ink},"
        "-1,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1\n"
        f"Style: Card,{font},20,{card},{card},&H00000000,&H78000000,0,0,0,0,100,100,0,0,1,0,3,7,0,0,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: list[str] = []
    edge = 2 * max(outline, shadow)

    def shrink(parts: list[tuple[str, int, int]]) -> str:
        """Override tag that makes a caption smaller when it would run off the frame ("" when it fits).
        `parts`: (text, usual size %, biggest size % while popped). Sized for the widest moment, so a line never
        changes size or wraps differently as its words pop."""
        parts = [(textfit.width(x, font, size), usual, pop) for text, usual, pop in parts for x in text.split()]
        if not parts:
            return ""
        room = textfit.FRAME_W - 2 * SIDE - edge
        line = sum(w * usual for w, usual, _ in parts) / 100 + textfit.width(" ", font, size) * (len(parts) - 1)
        line += max(w * (pop - usual) for w, usual, pop in parts) / 100
        scale = textfit.fit_scale(line, room)
        if scale < ONE_LINE:  # too much for one line: it wraps, so only the longest word has to fit
            scale = textfit.fit_scale(max(w * pop for w, _, pop in parts) / 100, room)
        return f"{{\\fs{int(size * scale)}}}" if scale < 1 else ""

    def fmt_word(text: str) -> str:
        text = _clean(text)
        return text.upper() if upper else text

    kw_colour = ass_colour(keyword_colour) if keyword_colour else None

    def plain(w: dict) -> str:
        """A word that isn't being spoken right now (key words keep their colour and pop)."""
        txt = fmt_word(w["w"])
        if kw_colour and w.get("k"):
            return f"{{\\c{kw_colour}&\\fscx{KEY}\\fscy{KEY}}}{txt}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
        return txt

    for li, line in enumerate(lines):
        if not line:
            continue
        nxt_start = lines[li + 1][0]["s"] if li + 1 < len(lines) and lines[li + 1] else clip_len
        line_end = min(nxt_start, line[-1]["e"] + 0.6, clip_len)
        line_start = max(0.0, line[0]["s"])
        if line_end - line_start < 0.05:
            continue
        if line_texts is not None:
            events.append(f"Dialogue: 0,{ass_time(line_start)},{ass_time(line_end)},Cap,,0,0,0,,"
                          f"{shrink([(fmt_word(line_texts[li]), 100, 100)])}{fmt_word(line_texts[li])}")
            continue
        keyed = [bool(kw_colour and w.get("k")) for w in line]
        fs = shrink([(fmt_word(w["w"]), KEY if k else 100, (KEY_POP if k else POP) if hi_colour else KEY if k else 100)
                     for w, k in zip(line, keyed)])
        if not hi_colour:
            events.append(f"Dialogue: 0,{ass_time(line_start)},{ass_time(line_end)},Cap,,0,0,0,,"
                          f"{fs}{' '.join(plain(w) for w in line)}")
            continue
        for wi, w in enumerate(line):
            a = line_start if wi == 0 else max(line_start, w["s"])
            b = line[wi + 1]["s"] if wi + 1 < len(line) else line_end
            if b - a < 0.02:
                continue
            parts = []
            for k, other in enumerate(line):
                if k == wi:
                    pop = KEY_POP if other.get("k") and kw_colour else POP
                    parts.append(f"{{\\c{hi_colour}&\\fscx{pop}\\fscy{pop}}}{fmt_word(other['w'])}"
                                 f"{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
                else:
                    parts.append(plain(other))
            events.append(f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Cap,,0,0,0,,{fs}{' '.join(parts)}")

    if top:
        stays = hook_seconds >= clip_len  # "whole clip": no fade-out at the end
        fade = f"\\fad(150,{0 if stays else 250})"
        span = f"{ass_time(0)},{ass_time(min(hook_seconds, clip_len))}"
        left = (textfit.FRAME_W - top["w"]) // 2
        events.append(f"Dialogue: 1,{span},Card,,0,0,0,,{{\\pos({left},{hook_top}){fade}\\p1}}"
                      f"{_card(top['w'], top['h'], HOOK_ROUND)}{{\\p0}}")
        for i, line in enumerate(top["lines"]):
            y = hook_top + HOOK_PAD_Y + i * top["size"]
            events.append(f"Dialogue: 2,{span},Hook,,0,0,0,,{{\\pos({textfit.FRAME_W // 2},{y}){fade}}}{line}")

    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_path


def lines_for_editing(words: list[dict], style: str = "karaoke", words_per_line: int | str = 0) -> list[dict]:
    mw, mc = line_limits(style, words_per_line)
    lines = group_caption_lines(words, max_words=mw, max_chars=mc)
    return [{"s": l[0]["s"], "e": l[-1]["e"], "text": join_words(l), "words": l} for l in lines if l]


def lines_from_edits(edited: list[dict]) -> list[list[dict]]:
    """Word lists per caption line. Unedited lines keep exact word timings; edited lines get timings
    spread across the line by character length."""
    out: list[list[dict]] = []
    for line in edited:
        tokens = (line.get("text") or "").split()
        if not tokens:
            continue
        orig = line.get("words") or []
        if orig and [w["w"] for w in orig] == tokens:
            out.append([dict(w) for w in orig])
            continue
        s, e = float(line["s"]), float(line["e"])
        total = sum(len(t) for t in tokens) or 1
        t, words = s, []
        for tok in tokens:
            d = (e - s) * len(tok) / total
            words.append({"w": tok, "s": round(t, 3), "e": round(t + d, 3)})
            t += d
        out.append(words)
    return out
