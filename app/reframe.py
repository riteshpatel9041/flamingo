"""9:16 framing. Finds faces with OpenCV's tiny YuNet model on small frames (360p), then builds a crop path
that stays on one person at a time (see app/tracking.py), eases gently when they move, and cuts to the next
person or shot. When no faces are found it uses a blurred-background layout."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from app import tracking as track
from app.config import YUNET_MODEL
from app.media import sample_frames

log = logging.getLogger("flamingo")

TARGET_ASPECT = 9 / 16
KEY_EVERY = 2.5        # seconds between camera keyframes inside one shot
DEADZONE = 0.06        # ignore face movement smaller than 6% of the frame width
# tracking feel: (seconds between camera keyframes, dead zone as a fraction of frame width)
TRACKING = {"smooth": (3.5, 0.09), "normal": (KEY_EVERY, DEADZONE), "fast": (1.5, 0.035)}


@lru_cache(maxsize=4)
def _detector(w: int, h: int):
    import cv2
    if not YUNET_MODEL.is_file():
        log.warning("Face model missing (%s); run setup.bat. Using center framing.", YUNET_MODEL)
        return None
    return cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (w, h), 0.6, 0.3, 50)


def text_line(frame) -> bool:
    """True when the lower half of a frame shows a line of burned-in text (a creator's own subtitles).

    Looks for a short band of rows full of sharp edge crossings with calm rows next to it: a line of
    letters. Fences, paving and foliage make tall or evenly busy bands and are ignored. Logos in a corner
    are outside the scanned middle 80% of the width or too short to count."""
    import cv2
    h0, w0 = frame.shape[:2]
    w = 640
    h = max(2, int(round(h0 * w / w0)))
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if (w0, h0) != (w, h) else frame
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = (cv2.morphologyEx(grey, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 90).astype(np.int8)
    x0, x1 = int(w * 0.1), int(w * 0.9)
    span = x1 - x0
    rows = np.convolve((np.diff(edges[:, x0:x1], axis=1) != 0).sum(axis=1).astype(float), np.ones(3) / 3, "same")
    hot = rows >= 0.09 * span
    y = int(h * 0.45)
    while y < h:
        if not hot[y]:
            y += 1
            continue
        y2 = y
        while y2 < h and hot[y2]:
            y2 += 1
        bh = y2 - y
        if 0.04 * h <= bh <= 0.15 * h:
            inside = rows[y:y2].mean()
            above = rows[max(0, y - bh):y].mean() if y > 0 else 0.0
            below = rows[y2:y2 + bh].mean() if y2 < h else 0.0
            if inside >= 0.12 * span and min(above, below) * 2.5 <= inside:
                return True
        y = y2
    return False


def has_own_subtitles(text_times: list[float], min_moments: int = 2, gap: float = 1.5) -> bool:
    """Text that stays readable (seen on two checks in a row) at two or more separate moments. A single sign,
    title card or T-shirt print that looks like text for an instant is not subtitles."""
    moments, last, steady = 0, None, False
    for t in sorted(text_times):
        if last is None or t - last > gap:
            steady = False
        elif not steady and t - last <= 0.6:
            moments, steady = moments + 1, True
        last = t
    return moments >= min_moments


def _watch(src: str, start: float, dur: float, src_w: int, src_h: int, headers: dict | None = None,
           text_times: list[float] | None = None) -> track.Watcher | None:
    """Every face in the clip plus its shot changes. Times with burned-in text go into `text_times` if given."""
    watcher, det = None, None
    for t, frame in sample_frames(src, start, dur, fps=track.FPS, height=360, src_w=src_w, src_h=src_h, headers=headers):
        h, w = frame.shape[:2]
        if watcher is None:
            det = _detector(w, h)
            watcher = track.Watcher(src_w / w)
        looked = watcher.add(t, frame, lambda f: det.detect(f)[1] if det is not None else None)
        if looked and text_times is not None and text_line(frame):
            text_times.append(t)
    return watcher


def plan(src: str, start: float, end: float, src_w: int, src_h: int, scene_cuts: list[float],
         mode: str = "auto", headers: dict | None = None, tracking: str = "normal",
         check_subtitles: bool = False) -> dict:
    """Return a framing plan for the renderer.

    {"layout": "crop"|"fit"|"vertical", "crop_w", "crop_h", "pieces": [(t0, t1, x0, x1), ...], "face_ratio",
     "face_rows": how often a face covers each twentieth of the picture's height}
    Times in `pieces` are relative to the clip start. With `check_subtitles` (auto mode), a video that shows
    its own burned-in subtitles gets the full frame (fit) so they are not cut off, and "own_subs": True.
    """
    dur = max(0.1, end - start)
    if src_w <= 0 or src_h <= 0:
        return {"layout": "fit", "face_ratio": 0.0}
    if src_w / src_h <= TARGET_ASPECT * 1.08:
        return {"layout": "vertical", "face_ratio": 0.0}
    if mode == "blur":
        return {"layout": "fit", "face_ratio": 0.0}

    crop_w = int(round(src_h * TARGET_ASPECT / 2)) * 2
    crop_h = src_h // 2 * 2
    max_x = src_w - crop_w
    center = max_x / 2

    if mode == "center":
        return {"layout": "crop", "crop_w": crop_w, "crop_h": crop_h, "pieces": [(0.0, dur, center, center)],
                "face_ratio": 0.0}

    text_times: list[float] | None = [] if check_subtitles and mode == "auto" else None
    seen = _watch(src, start, dur, src_w, src_h, headers, text_times)
    samples = seen.samples if seen else []
    ratio = sum(1 for _, faces in samples if faces) / len(samples) if samples else 0.0
    if text_times and has_own_subtitles(text_times):
        log.info("Burned-in subtitles seen at %s; using the full frame", [round(t, 1) for t in text_times[:8]])
        return {"layout": "fit", "face_ratio": round(ratio, 2), "own_subs": True}
    if mode == "auto" and ratio < 0.25:
        # screen recordings, b-roll, landscapes: show the whole frame over a blurred fill
        return {"layout": "fit", "face_ratio": round(ratio, 2)}

    key_every, deadzone = TRACKING.get(tracking, TRACKING["normal"])
    cuts = track.merge_cuts([c - start for c in scene_cuts], seen.cuts if seen else [], dur)
    pieces = _merge(track.follow(samples, cuts, dur, src_w, crop_w, key_every, deadzone))
    return {"layout": "crop", "crop_w": crop_w, "crop_h": crop_h, "pieces": pieces, "face_ratio": round(ratio, 2),
            "face_rows": track.face_rows(samples, pieces, crop_w, crop_h)}


def _merge(pieces: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for p in pieces:
        if out and out[-1][2] == out[-1][3] == p[2] == p[3] and abs(out[-1][1] - p[0]) < 1e-6:
            out[-1] = (out[-1][0], p[1], p[2], p[3])
        else:
            out.append(p)
    return out[:120]


def crop_x_expr(pieces: list[tuple[float, float, float, float]]) -> str:
    """FFmpeg expression for the crop x position over time `t` (piecewise linear)."""
    if not pieces:
        return "0"
    expr = f"{pieces[-1][3]:.1f}"
    for t0, t1, x0, x1 in reversed(pieces):
        if abs(x1 - x0) < 0.5 or t1 - t0 < 1e-3:
            seg = f"{x0:.1f}"
        else:
            seg = f"({x0:.1f}+({x1 - x0:.1f})*(t-{t0:.3f})/{t1 - t0:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return expr
