"""Who to show in a 9:16 crop: follows every face in a shot, prefers the one that is talking, and decides where
the crop sits so faces are whole.

The camera holds one person at a time and *cuts* to the next one. (Averaging "the biggest face" of each moment
makes the crop drift into the empty space between two people.)
"""
from __future__ import annotations

import numpy as np

FPS = 30.0             # every frame is checked for a new shot, so the crop changes exactly on the cut...
MOTION_EVERY = 5       # ...mouth movement 6 times a second
DETECT_EVERY = 10      # ...and faces 3 times a second
STEP = DETECT_EVERY / FPS
MIN_HOLD = 1.6         # shortest time on one person before cutting to another (seconds)
SWITCH_COST = 0.7      # how much better another person must be (score x seconds) before cutting to them
FACE_ROOM = 0.35       # keep this share of a face's width free on each side of it
BODY = 0.3             # weight of hand and shoulder movement next to mouth movement
CUT_JUMP = 24.0        # average brightness change between frames that means a new shot


def _patch(grey: np.ndarray, cx: float, cy: float, w: float, h: float) -> np.ndarray:
    H, W = grey.shape
    x0, x1 = int(max(0, cx - w / 2)), int(min(W, cx + w / 2 + 1))
    y0, y1 = int(max(0, cy - h / 2)), int(min(H, cy + h / 2 + 1))
    return grey[y0:y1, x0:x1].astype(np.float32)


def talking(before: np.ndarray, after: np.ndarray, face) -> float:
    """Signs of talking between two frames: the mouth moving more than the head itself, and hands and shoulders
    moving (a microphone often hides the mouth; bystanders stand still)."""
    x, y, w, h = (float(v) for v in face[:4])
    eyes = (float(face[4] + face[6]) / 2, float(face[5] + face[7]) / 2)
    mouth = (float(face[10] + face[12]) / 2, float(face[11] + face[13]) / 2)
    diffs = []
    for (cx, cy), pw, ph in ((mouth, 0.55 * w, 0.32 * h), (eyes, 0.75 * w, 0.28 * h)):
        a, b = _patch(before, cx, cy, pw, ph), _patch(after, cx, cy, pw, ph)
        if a.size < 12:
            return 0.0
        diffs.append(float(np.abs(a - b).mean()))
    contrast = float(_patch(before, x + w / 2, y + h / 2, w, h).std()) + 8.0
    a, b = (_patch(f, x + w / 2, y + 2.9 * h, 2.6 * w, 3.2 * h) for f in (before, after))
    body = float(np.abs(a - b).mean()) if a.size >= 12 else 0.0
    return (max(0.0, diffs[0] - 0.8 * diffs[1]) + BODY * body) / contrast


class Watcher:
    """Feed it every frame in order; collects faces (with a talking score) and shot changes."""

    def __init__(self, scale: float):
        self.scale = scale                         # source pixels per frame pixel
        self.samples: list[tuple[float, list[dict]]] = []
        self.cuts: list[float] = []
        self._small: np.ndarray | None = None
        self._grey: np.ndarray | None = None       # the last frame used for mouth movement
        self._faces: list = []
        self._n = 0                                # frames since faces were last looked for

    def add(self, t: float, frame: np.ndarray, detect) -> bool:
        """True when faces were looked for on this frame."""
        import cv2
        small = frame[::8, ::8].astype(np.int16)
        new_shot = self._small is not None and float(np.abs(small - self._small).mean()) > CUT_JUMP
        self._small = small
        if new_shot:
            if not self.cuts or t - self.cuts[-1] > 0.5:  # flashes and whip pans: one cut, not twenty
                self.cuts.append(max(0.0, t - 0.5 / FPS))  # frames are timed to the nearest 1/30 s
            self._n, self._grey = 0, None
        if self._n % MOTION_EVERY == 0:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._grey is not None:
                for face, rec in zip(self._faces, self.samples[-1][1]):
                    rec["talk"] = max(rec["talk"], talking(self._grey, grey, face))
            self._grey = grey
        looked = self._n % DETECT_EVERY == 0
        if looked:
            found = detect(frame)
            self._faces = [] if found is None else list(found)
            k = self.scale
            self.samples.append((t, [{"cx": float(f[0] + f[2] / 2) * k, "cy": float(f[1] + f[3] / 2) * k,
                                      "w": float(f[2]) * k, "h": float(f[3]) * k, "conf": float(f[14]), "talk": 0.0}
                                     for f in self._faces]))
        self._n += 1
        return looked


def merge_cuts(known: list[float], seen: list[float], dur: float) -> list[float]:
    """Cuts seen here (exact to the frame), plus the full scan's for any this pass missed (fades)."""
    out = [c for c in seen if 0.2 < c < dur - 0.2]
    out += [c - 0.015 for c in known if 0.2 < c < dur - 0.2 and all(abs(c - k) > 0.5 for k in out)]
    return sorted(out)


def _tracks(samples: list[tuple[float, list[dict]]]) -> list[dict]:
    """The same person over time inside one shot: {index of sample: face}."""
    tracks: list[dict] = []
    for i, (_, faces) in enumerate(samples):
        free = [tr for tr in tracks if i - tr["last"] <= 5]
        pairs = sorted(((abs(f["cx"] - tr["cx"]) + abs(f["cy"] - tr["cy"]), fi, ti) for fi, f in enumerate(faces)
                        for ti, tr in enumerate(free)), key=lambda p: p[0])
        used_f, used_t = set(), set()
        for d, fi, ti in pairs:
            f, tr = faces[fi], free[ti]
            if fi in used_f or ti in used_t or d > 1.1 * max(f["w"], tr["w"]):
                continue
            used_f.add(fi), used_t.add(ti)
            tr["at"][i] = f
            tr.update(last=i, cx=f["cx"], cy=f["cy"], w=f["w"])
        for fi, f in enumerate(faces):
            if fi not in used_f:
                tracks.append({"at": {i: f}, "last": i, "cx": f["cx"], "cy": f["cy"], "w": f["w"]})
    if not tracks:
        return []
    longest = max(len(t["at"]) for t in tracks)
    return [t for t in tracks if len(t["at"]) >= max(1, 0.2 * longest)]


def _choose(samples, tracks: list[dict]) -> list[int]:
    """Which person to show at each sample: big, clearly visible and talking wins; changing costs something."""
    n, m = len(samples), len(tracks)
    size = np.array([np.median([f["w"] for f in t["at"].values()]) for t in tracks])
    size = np.sqrt(size / size.max())
    seen = np.array([[1.0 if i in t["at"] else 0.0 for t in tracks] for i in range(n)])
    talk = np.array([[t["at"][i]["talk"] if i in t["at"] else 0.0 for t in tracks] for i in range(n)])
    width = max(1, int(round(1.2 / STEP)))
    kernel = np.ones(2 * width + 1)
    norm = np.convolve(np.ones(n), kernel, "same")
    talk = np.stack([np.convolve(talk[:, j], kernel, "same")[:n] / norm[:n] if n >= len(kernel)
                     else np.full(n, talk[:, j].mean()) for j in range(m)], axis=1)
    near = np.stack([np.convolve(seen[:, j], np.ones(3), "same")[:n] / 3 if n >= 3 else seen[:, j]
                     for j in range(m)], axis=1)
    talk = talk / (talk.max(axis=1, keepdims=True) + 0.02)  # relative to whoever moves their mouth most now
    score = size * near * (0.45 + 0.55 * talk) * STEP
    best = score[0].copy()
    came = np.zeros((n, m), int)
    for i in range(1, n):
        stay, jump = best, best.max() - SWITCH_COST
        came[i] = np.where(stay >= jump, np.arange(m), int(best.argmax()))
        best = np.maximum(stay, jump) + score[i]
    path = [int(best.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(came[i][path[-1]]))
    return path[::-1]


def _place(own: list[dict], others: list[dict], crop_w: float, max_x: float) -> float:
    """Crop position that keeps this person's face whole and near the middle, without slicing a neighbour's face."""
    left = min(f["cx"] - f["w"] * (0.5 + FACE_ROOM) for f in own)
    right = max(f["cx"] + f["w"] * (0.5 + FACE_ROOM) for f in own)
    middle = float(np.median([f["cx"] for f in own])) - crop_w / 2
    lo, hi = right - crop_w, left                 # any position in between shows the whole face
    if lo > hi:                                   # moves more than one crop can hold: centre on the usual place
        lo = hi = middle
    middle = min(max(middle, lo), hi)
    best, best_cost = middle, None
    for x in [middle, *np.linspace(lo, hi, 25)]:
        x = min(max(0.0, x), max_x)
        cut = 0.0
        for f in others:
            a, b = f["cx"] - f["w"] * 0.6, f["cx"] + f["w"] * 0.6
            inside = max(0.0, min(b, x + crop_w) - max(a, x)) / (b - a)
            if 0.02 < inside < 0.98:
                cut += min(1.0, f["w"] / own[0]["w"]) * (0.5 + min(inside, 1 - inside))
        cost = abs(x - middle) / crop_w + 0.45 * cut
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = x, cost
    return float(best)


def follow(samples: list[tuple[float, list[dict]]], cuts: list[float], dur: float, src_w: float, crop_w: float,
           key_every: float, deadzone: float) -> list[tuple[float, float, float, float]]:
    """Crop path [(t0, t1, x0, x1)]: still while a person stays put, eased when they walk, a hard cut between
    shots and between people."""
    max_x = src_w - crop_w
    centre = max_x / 2
    pieces: list[tuple[float, float, float, float]] = []
    bounds = [0.0, *cuts, dur]
    for a, b in zip(bounds, bounds[1:]):
        shot = [s for s in samples if a - 0.02 <= s[0] < b - 0.02]
        tracks = _tracks(shot)
        if not tracks:
            pieces.append((a, b, centre, centre))
            continue
        path = _choose(shot, tracks)
        turns: list[list[int]] = []               # [person, first sample, after the last]
        for i, who in enumerate(path):
            if turns and turns[-1][0] == who:
                turns[-1][2] = i + 1
            else:
                turns.append([who, i, i + 1])
        i = 0
        while len(turns) > 1 and i < len(turns):  # no flicker: give very short turns to a neighbour
            if (turns[i][2] - turns[i][1]) * STEP < MIN_HOLD:
                j = i - 1 if i else 1
                turns[j][1], turns[j][2] = min(turns[i][1], turns[j][1]), max(turns[i][2], turns[j][2])
                del turns[i]
                i = 0
            else:
                i += 1
        for n, (who, i0, i1) in enumerate(turns):
            t0 = a if n == 0 else shot[i0][0]
            t1 = b if n == len(turns) - 1 else shot[i1][0]
            pieces += _hold(shot, tracks, who, i0, i1, t0, t1, crop_w, max_x, key_every, deadzone * src_w)
    return pieces


def _hold(shot, tracks, who: int, i0: int, i1: int, t0: float, t1: float, crop_w: float, max_x: float,
          key_every: float, dead: float) -> list[tuple[float, float, float, float]]:
    at = tracks[who]["at"]
    others = [t["at"] for j, t in enumerate(tracks) if j != who]

    def position(a: float, b: float) -> float | None:
        idx = [i for i in range(i0, i1) if a <= shot[i][0] < b]
        own = [at[i] for i in idx if i in at]
        if not own:
            return None
        near = [o[i] for o in others for i in idx[len(idx) // 2:len(idx) // 2 + 1] if i in o]
        return _place(own, near, crop_w, max_x)

    whole = position(t0, t1)
    if whole is None:
        i = min(at, key=lambda k: abs(k - i0))
        whole = _place([at[i]], [], crop_w, max_x)
    xs = [at[i]["cx"] for i in range(i0, i1) if i in at]
    w = float(np.median([f["w"] for f in at.values()]))
    if not xs or max(xs) - min(xs) + w * (1 + 2 * FACE_ROOM) <= crop_w * 0.8:
        return [(t0, t1, whole, whole)]            # they stay put: so does the camera
    keys: list[tuple[float, float]] = []
    t = t0
    while t < t1 - 1e-6:
        x = position(t, min(t1, t + key_every))
        x = keys[-1][1] if x is None and keys else whole if x is None else x
        if keys and abs(x - keys[-1][1]) < dead:
            x = keys[-1][1]
        keys.append((t, x))
        t += key_every
    return [(k0, k1, x0, x1) for (k0, x0), (k1, x1) in zip(keys, keys[1:] + [(t1, keys[-1][1])])]


def crop_at(pieces: list[tuple[float, float, float, float]], t: float) -> float:
    for t0, t1, x0, x1 in pieces:
        if t < t1:
            return x0 + (x1 - x0) * max(0.0, t - t0) / max(1e-6, t1 - t0)
    return pieces[-1][3] if pieces else 0.0


ROWS = 20


def face_rows(samples: list[tuple[float, list[dict]]], pieces, crop_w: float, crop_h: float) -> list[float]:
    """For each of 20 rows of the finished 9:16 picture, how often (0-1) a face or hair is there.
    Text placement uses it to keep off faces."""
    rows = np.zeros(ROWS)
    if not samples:
        return []
    for t, faces in samples:
        x = crop_at(pieces, t)
        hit = np.zeros(ROWS, bool)
        for f in faces:
            if f["cx"] + f["w"] / 2 < x + 0.05 * crop_w or f["cx"] - f["w"] / 2 > x + 0.95 * crop_w:
                continue
            top, bottom = (f["cy"] - f["h"] * 0.8) / crop_h, (f["cy"] + f["h"] * 0.5) / crop_h
            hit[max(0, int(top * ROWS)):min(ROWS, int(np.ceil(bottom * ROWS)))] = True
        rows += hit
    return [round(float(v), 2) for v in rows / len(samples)]
