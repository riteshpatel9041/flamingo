"""9:16 framing. Finds faces with OpenCV's tiny YuNet model on small frames (2 fps, 360p),
then builds a crop path that holds still inside a shot, eases gently when the speaker moves,
and jumps only on real scene cuts. When no faces are found it uses a blurred-background layout."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from app.config import YUNET_MODEL
from app.media import sample_frames

log = logging.getLogger("flamingo")

TARGET_ASPECT = 9 / 16
SAMPLE_FPS = 2.0
KEY_EVERY = 2.5        # seconds between camera keyframes inside one shot
DEADZONE = 0.06        # ignore face movement smaller than 6% of the frame width
# tracking feel: (seconds between camera keyframes, dead zone as a fraction of frame width, smoothing)
TRACKING = {"smooth": (3.5, 0.09, 0.35), "normal": (KEY_EVERY, DEADZONE, 0.5), "fast": (1.5, 0.035, 0.7)}


@lru_cache(maxsize=4)
def _detector(w: int, h: int):
    import cv2
    if not YUNET_MODEL.is_file():
        log.warning("Face model missing (%s); run setup.bat. Using center framing.", YUNET_MODEL)
        return None
    return cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (w, h), 0.6, 0.3, 50)


def _detect_centers(src: str, start: float, dur: float, src_w: int, src_h: int,
                    headers: dict | None = None) -> list[tuple[float, float | None]]:
    """[(t, face_center_x_in_source_pixels | None)]"""
    out: list[tuple[float, float | None]] = []
    det = None
    for t, frame in sample_frames(src, start, dur, fps=SAMPLE_FPS, height=360, src_w=src_w, src_h=src_h, headers=headers):
        h, w = frame.shape[:2]
        if det is None:
            det = _detector(w, h)
            if det is None:
                return []
        _, faces = det.detect(frame)
        if faces is None or len(faces) == 0:
            out.append((t, None))
            continue
        # primary face: biggest and most confident
        best = max(faces, key=lambda f: f[2] * f[3] * f[14])
        cx = (best[0] + best[2] / 2) * (src_w / w)
        out.append((t, float(cx)))
    return out


def plan(src: str, start: float, end: float, src_w: int, src_h: int, scene_cuts: list[float],
         mode: str = "auto", headers: dict | None = None, tracking: str = "normal") -> dict:
    """Return a framing plan for the renderer.

    {"layout": "crop"|"fit"|"vertical", "crop_w", "crop_h", "pieces": [(t0, t1, x0, x1), ...], "face_ratio"}
    Times in `pieces` are relative to the clip start.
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

    samples = _detect_centers(src, start, dur, src_w, src_h, headers)
    found = [s for s in samples if s[1] is not None]
    ratio = len(found) / len(samples) if samples else 0.0
    if mode == "auto" and ratio < 0.25:
        # screen recordings, b-roll, landscapes: show the whole frame over a blurred fill
        return {"layout": "fit", "face_ratio": round(ratio, 2)}

    key_every, deadzone, alpha = TRACKING.get(tracking, TRACKING["normal"])
    cuts = [c - start for c in scene_cuts if start + 0.2 < c < end - 0.2]
    bounds = [0.0] + cuts + [dur]
    pieces: list[tuple[float, float, float, float]] = []
    last_x = center
    for a, b in zip(bounds[:-1], bounds[1:]):
        xs = [(t, x) for t, x in found if a <= t < b]
        if not xs:
            pieces.append((a, b, last_x, last_x))
            continue
        # smooth inside the shot
        sm, ema = [], xs[0][1]
        for t, x in xs:
            ema = alpha * x + (1 - alpha) * ema
            sm.append((t, ema))
        keys: list[tuple[float, float]] = []
        k = a
        while k < b - 1e-6:
            window = [x for t, x in sm if k <= t < min(b, k + key_every)] or [keys[-1][1] if keys else sm[0][1]]
            target = float(np.median(window)) - crop_w / 2
            target = max(0.0, min(max_x, target))
            if keys and abs(target - keys[-1][1]) < deadzone * src_w:
                target = keys[-1][1]
            keys.append((k, target))
            k += key_every
        # first key holds the shot's opening framing; ease between keys
        for (t0, x0), nxt in zip(keys, keys[1:] + [(b, keys[-1][1])]):
            t1, x1 = nxt
            pieces.append((t0, t1, x0, x1 if t1 < b else x0))
        last_x = keys[-1][1]
    return {"layout": "crop", "crop_w": crop_w, "crop_h": crop_h, "pieces": _merge(pieces), "face_ratio": round(ratio, 2)}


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
