"""Hands exported clips to the Facebook Page folders that PostGenie watches: the video plus a caption file.

PostGenie does the posting (tokens, posting times, uploads), so Flamingo never touches Facebook itself."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


class SendError(ValueError):
    pass


def pages(root: str) -> list[str]:
    """The Page folders inside PostGenie's main folder."""
    if not root:
        return []
    try:
        return sorted((p.name for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(("_", "."))),
                      key=str.lower)
    except OSError:
        return []


def caption(post: dict | None, title: str) -> str:
    """What goes above the Page's own hashtags: the written post, or the clip title when there is none."""
    if not post:
        return title.strip()
    return "\n\n".join(p for p in (post.get("caption") or title.strip(), " ".join(post.get("hashtags") or [])) if p)


def send(video: Path, root: str, page: str, text: str) -> Path:
    """Copy `video` into the folder of `page` with its caption beside it. Returns the new file."""
    if not root:
        raise SendError("Choose the Facebook folder in ⚙ Settings first")
    if page not in pages(root):  # also keeps odd names from reaching other folders
        raise SendError("its Page folder was not found")
    target = Path(root) / page
    if not video.is_file():
        raise SendError("Export the clip first")
    out, n = target / video.name, 2
    while out.exists() or out.with_suffix(".txt").exists():
        out, n = target / f"{video.stem}_{n}{video.suffix}", n + 1
    note, part = out.with_suffix(".txt"), out.with_suffix(".part")
    try:
        # The caption goes first and the video appears under its real name only once it is complete,
        # so PostGenie can't pick up half a file or a video without its caption.
        note.write_text(text, encoding="utf-8")
        shutil.copyfile(video, part)
        os.replace(part, out)
    except OSError as exc:
        part.unlink(missing_ok=True)
        note.unlink(missing_ok=True)
        raise SendError(f"the clip could not be copied ({exc.strerror or exc})") from exc
    return out
