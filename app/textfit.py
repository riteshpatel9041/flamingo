"""How wide a piece of text will be on the video, so captions, top text and covers never run off the frame.

Reads letter widths straight from the font file (no extra package). libass, which draws the text, sizes a font by
its full line height (ascent + descent), so widths are scaled the same way here.
"""
from __future__ import annotations

import logging
import os
import struct
from functools import lru_cache
from pathlib import Path

from app.config import FONTS_DIR

log = logging.getLogger("flamingo")

FRAME_W = 1080          # every script is laid out for 1080x1920
MIN_SCALE = 0.3         # never shrink text below this share of its size
FALLBACK = 0.62         # average letter width (share of the font size) when the font file can't be read


def _font_file(font: str) -> Path | None:
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    choices = {"Arial Black": [windows / "ariblk.ttf"],
               "Noto Sans Devanagari": sorted(FONTS_DIR.glob("NotoSansDevanagari*.ttf"))}
    return next((p for p in choices.get(font, []) if p.is_file()), None)


@lru_cache(maxsize=4)
def _metrics(font: str) -> tuple[dict[int, int], int] | None:
    """({character code: advance width}, line height), in font units."""
    path = _font_file(font)
    if not path:
        return None
    try:
        data = path.read_bytes()
        tables = {}
        for i in range(struct.unpack_from(">H", data, 4)[0]):
            tag, _, offset, _ = struct.unpack_from(">4sLLL", data, 12 + i * 16)
            tables[tag] = offset
        win_ascent, win_descent = struct.unpack_from(">HH", data, tables[b"OS/2"] + 74)
        n_metrics = struct.unpack_from(">H", data, tables[b"hhea"] + 34)[0]
        cmap = tables[b"cmap"]
        subtable = None
        for i in range(struct.unpack_from(">H", data, cmap + 2)[0]):
            offset = struct.unpack_from(">HHL", data, cmap + 4 + i * 8)[2]
            if struct.unpack_from(">H", data, cmap + offset)[0] == 4:  # the common Unicode table
                subtable = cmap + offset
                break
        if subtable is None:
            return None
        seg = struct.unpack_from(">H", data, subtable + 6)[0] // 2
        ends, starts = subtable + 14, subtable + 16 + seg * 2
        deltas, ranges = starts + seg * 2, starts + seg * 4
        widths: dict[int, int] = {}
        for i in range(seg):
            first = struct.unpack_from(">H", data, starts + i * 2)[0]
            last = struct.unpack_from(">H", data, ends + i * 2)[0]
            delta = struct.unpack_from(">H", data, deltas + i * 2)[0]
            at = ranges + i * 2
            skip = struct.unpack_from(">H", data, at)[0]
            for code in range(first, min(last, 0xFFFE) + 1):
                glyph = code
                if skip:
                    glyph = struct.unpack_from(">H", data, at + skip + (code - first) * 2)[0]
                    if not glyph:
                        continue
                glyph = (glyph + delta) & 0xFFFF
                widths[code] = struct.unpack_from(">H", data, tables[b"hmtx"] + min(glyph, n_metrics - 1) * 4)[0]
        return widths, win_ascent + win_descent
    except (KeyError, struct.error, OSError) as exc:
        log.warning("Couldn't read letter widths from %s (%s); estimating", path.name, exc)
        return None


def width(text: str, font: str, size: float) -> float:
    """Width in pixels of `text` on one line of the 1080-wide layout."""
    metrics = _metrics(font)
    if not metrics or not metrics[1]:
        return len(text) * size * FALLBACK
    widths, height = metrics
    unknown = height * FALLBACK
    return sum(widths.get(ord(ch), unknown) for ch in text) * size / height


def fit_scale(needed: float, room: float) -> float:
    """How much to shrink something `needed` pixels wide so it fits in `room` (1.0 = leave it alone)."""
    return 1.0 if needed <= room else max(MIN_SCALE, room / needed)
