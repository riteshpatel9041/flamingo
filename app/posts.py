"""Ready-to-paste text for posting a clip: a YouTube Shorts title, a Reels caption and hashtags."""
from __future__ import annotations

import re

from app import llm

MAX_TITLE = 90       # YouTube allows 100
MAX_CAPTION = 600
MAX_TAGS = 8

_SYSTEM = ("You write posts for Instagram Reels and YouTube Shorts that sound like a real creator, not an advert. "
           "Reply with JSON only.")


def write_post(title: str, hook: str, text: str, language: str, script: str, video: str = "") -> dict:
    """{"youtube_title", "caption", "hashtags": [...]}. Raises LLMError when no AI answers usefully."""
    from app.highlights import _script_instruction  # same language rules as titles and hooks
    prompt = (f"Source video: {video}\nClip title: {title}\nHook on screen: {hook}\nWhat is said: {text[:2500]}\n\n"
              "Write:\n"
              "- youtube_title: under 70 characters, makes people curious, no hashtags, no clickbait that the clip "
              "doesn't deliver.\n"
              "- caption: 1-3 short lines for Instagram. The first line must work on its own; end with a question or "
              "a nudge to comment or share. At most 2 emoji. No hashtags here.\n"
              "- hashtags: 5-8, specific to this clip first, then one or two broad ones. No spaces.\n"
              "Only state what the clip itself says. Do not invent facts, names or numbers. "
              f"{_script_instruction(language, script).replace('title and hook', 'BOTH youtube_title and caption')} "
              "Keep to that language even though the clip title may be in another one. "
              'Return {"youtube_title": str, "caption": str, "hashtags": [str, ...]}')
    reply, _ = llm.ask_json(_SYSTEM, prompt, max_tokens=1500, temperature=0.7)
    reply = reply if isinstance(reply, dict) else {}
    post = {"youtube_title": _one_line(reply.get("youtube_title"))[:MAX_TITLE],
            "caption": _caption(reply.get("caption")), "hashtags": _tags(reply.get("hashtags"))}
    if not post["youtube_title"] or not post["caption"]:
        raise llm.LLMError("the reply had no usable post text")
    return post


def as_text(post: dict) -> str:
    """The post as a small text file to keep next to the exported video."""
    return (f"YOUTUBE TITLE\n{post['youtube_title']}\n\nCAPTION\n{post['caption']}\n\n"
            f"{' '.join(post['hashtags'])}\n")


def _one_line(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().strip('"')


def _caption(value) -> str:
    lines = [_one_line(ln) for ln in str(value or "").splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return re.sub(r"\s*#\w+", "", text)[:MAX_CAPTION].strip()


def _tags(value) -> list[str]:
    out: list[str] = []
    items = value if isinstance(value, list) else str(value or "").split()
    for item in items:
        tag = "#" + re.sub(r"[^\w\u0900-\u097f]", "", str(item))
        if len(tag) > 2 and tag.lower() not in (t.lower() for t in out):
            out.append(tag)
    return out[:MAX_TAGS]
