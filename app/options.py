"""Every per-project setting in one place: default, allowed values, UI label and group.

The web UI builds its settings panel from OPTION_SCHEMA (served by /api/options), and normalise()
cleans anything coming from the browser or an old project file, so every knob is adjustable
and always valid.

`stage` says when a setting takes effect:
  "analyse" -> used when finding clips (change it, then press Find clips again)
  "export"  -> used when rendering (change it, then Export again; no new search needed)
"""
from __future__ import annotations

import re

LANGUAGES = {"auto": "Auto-detect", "en": "English", "hi": "Hindi", "hinglish": "Hinglish"}
SCRIPTS = {"auto": "Auto (match speech)", "devanagari": "Hindi (Devanagari)", "roman": "Hinglish (Roman)",
           "english": "English translation"}
STYLE_LABELS = {"karaoke": "Bold, active word highlighted", "boxed": "White text on dark box",
                "clean": "Simple white text", "neon": "Bold, active word green (legacy)"}
MODES = {"auto": "Auto", "talk": "What is said", "action": "What is seen (machines, sport, no talking)"}
LAYOUTS = {"auto": "Auto (face track / blur)", "face": "Always face track", "center": "Center crop",
           "blur": "Full frame + blur"}

# Quick picks for clip length (seconds)
OWN_SUBS = {"fit_off": "Show the full frame, skip our captions", "fit": "Show the full frame, our captions below",
            "off": "Don't check"}
TOP_TEXT = {"off": "Off", "intro": "First few seconds", "always": "Whole clip (stays on screen)"}
TOP_POS = {"auto": "Auto (keeps off faces)", "top": "Always at the top", "low": "Lower, above the captions"}
LENGTH_PRESETS = {"short": (15, 35), "medium": (30, 60), "long": (55, 90), "extended": (90, 180)}

OPTION_SCHEMA: list[dict] = [
    # ---- finding clips
    {"key": "language", "group": "Find clips", "stage": "analyse", "type": "select", "label": "Spoken language",
     "options": LANGUAGES, "default": "auto"},
    {"key": "mode", "group": "Find clips", "stage": "analyse", "type": "select", "label": "Pick clips by",
     "options": MODES, "default": "auto"},
    {"key": "min_len", "group": "Find clips", "stage": "analyse", "type": "number", "label": "Shortest clip",
     "min": 5, "max": 175, "step": 1, "unit": "s", "default": 15},
    {"key": "max_len", "group": "Find clips", "stage": "analyse", "type": "number", "label": "Longest clip",
     "min": 10, "max": 180, "step": 1, "unit": "s", "default": 35},
    {"key": "max_clips", "group": "Find clips", "stage": "analyse", "type": "range", "label": "Max clips",
     "min": 1, "max": 30, "step": 1, "default": 6},
    {"key": "focus", "group": "Find clips", "stage": "analyse", "type": "text", "label": "Look for (optional)",
     "placeholder": "e.g. funny moments, money tips, travel fails", "max_len": 200, "default": ""},
    {"key": "ai_look", "group": "Find clips", "stage": "analyse", "type": "toggle",
     "label": "Videos without talking: let the AI look at still pictures (sent to Gemini or Groq)", "default": True},
    # ---- captions
    {"key": "captions", "group": "Captions", "stage": "export", "type": "toggle", "label": "Burn in captions",
     "default": True},
    {"key": "script", "group": "Captions", "stage": "export", "type": "select", "label": "Caption script",
     "options": SCRIPTS, "default": "roman"},  # Hinglish; English speech stays English
    {"key": "style", "group": "Captions", "stage": "export", "type": "select", "label": "Style",
     "options": {k: v for k, v in STYLE_LABELS.items() if k != "neon"}, "default": "karaoke"},
    {"key": "highlight", "group": "Captions", "stage": "export", "type": "color", "label": "Active word colour",
     "default": "#ffe500"},
    {"key": "caption_size", "group": "Captions", "stage": "export", "type": "range", "label": "Text size",
     "min": 60, "max": 160, "step": 5, "unit": "%", "default": 115},
    {"key": "caption_pos", "group": "Captions", "stage": "export", "type": "range", "label": "Height from bottom",
     "min": 5, "max": 80, "step": 1, "unit": "%", "default": 35},
    {"key": "words_per_line", "group": "Captions", "stage": "export", "type": "select", "label": "Words per line",
     "options": {"0": "Auto", "1": "1", "2": "2", "3": "3", "4": "4", "5": "5", "6": "6"}, "default": "2"},
    {"key": "uppercase", "group": "Captions", "stage": "export", "type": "select", "label": "Capital letters",
     "options": {"auto": "Auto (by style)", "on": "ALL CAPS", "off": "Normal"}, "default": "auto"},
    {"key": "keyword_pop", "group": "Captions", "stage": "export", "type": "toggle",
     "label": "Pop key words (AI picks the punchy ones)", "default": True},
    {"key": "keyword_colour", "group": "Captions", "stage": "export", "type": "color", "label": "Key word colour",
     "default": "#4dff88"},
    # ---- text at the top
    {"key": "top_text", "group": "Top text", "stage": "export", "type": "select", "label": "Text at the top",
     "options": TOP_TEXT, "default": "always"},
    {"key": "top_source", "group": "Top text", "stage": "export", "type": "select", "label": "What it says",
     "options": {"hook": "Hook line", "title": "Clip title"}, "default": "hook"},
    {"key": "top_pos", "group": "Top text", "stage": "export", "type": "select", "label": "Where it sits",
     "options": TOP_POS, "default": "auto"},
    {"key": "top_look", "group": "Top text", "stage": "export", "type": "select", "label": "Look",
     "options": {"light": "White card", "dark": "Dark card"}, "default": "light"},
    {"key": "hook_seconds", "group": "Top text", "stage": "export", "type": "range",
     "label": "Seconds on screen (first-seconds mode)", "min": 1, "max": 10, "step": 0.5, "unit": "s", "default": 3},
    # ---- Reels boost
    {"key": "trim_silence", "group": "Reels boost", "stage": "export", "type": "select", "label": "Cut dead air",
     "options": {"off": "Off", "natural": "Natural (pauses over 0.6 s)", "tight": "Tight (pauses over 0.35 s)"},
     "default": "natural"},
    {"key": "cold_open", "group": "Reels boost", "stage": "export", "type": "toggle",
     "label": "Cold open: start with the best line, then play the clip", "default": True},
    {"key": "tight_end", "group": "Reels boost", "stage": "export", "type": "toggle",
     "label": "End right after the last word (loops better)", "default": True},
    {"key": "punch_zoom", "group": "Reels boost", "stage": "export", "type": "select", "label": "Punch-in zooms",
     "options": {"off": "Off", "subtle": "Subtle (6%)", "strong": "Strong (12%)"}, "default": "subtle"},
    {"key": "progress_bar", "group": "Reels boost", "stage": "export", "type": "toggle",
     "label": "Progress bar at the top", "default": True},
    {"key": "cover", "group": "Reels boost", "stage": "export", "type": "select",
     "label": "Cover image (JPG saved next to each export)",
     "options": {"designed": "Designed: best face + bold title", "frame": "Plain frame from the clip", "off": "Off"},
     "default": "designed"},
    {"key": "cover_embed", "group": "Reels boost", "stage": "export", "type": "toggle",
     "label": "Embed the cover in the MP4 (gallery / WhatsApp thumbnail)", "default": True},
    {"key": "cover_intro", "group": "Reels boost", "stage": "export", "type": "toggle",
     "label": "Show the designed cover as the first frame (Shorts / Instagram frame picker)", "default": False},
    {"key": "post_text", "group": "Reels boost", "stage": "export", "type": "toggle",
     "label": "Write the post for me (YouTube title, caption and hashtags, needs an AI key)", "default": True},
    {"key": "music_file", "group": "Reels boost", "stage": "export", "type": "text", "max_len": 300,
     "label": "Background music (full path to an MP3/M4A you have the rights to)",
     "placeholder": "e.g. D:\\Music\\beat.mp3 (leave empty for none)", "default": ""},
    {"key": "music_volume", "group": "Reels boost", "stage": "export", "type": "range", "label": "Music volume",
     "min": 3, "max": 40, "step": 1, "unit": "%", "default": 12},
    # ---- framing
    {"key": "layout", "group": "Framing", "stage": "export", "type": "select", "label": "9:16 framing",
     "options": LAYOUTS, "default": "auto"},
    {"key": "own_subs", "group": "Framing", "stage": "export", "type": "select",
     "label": "Video has its own subtitles (Auto framing)",
     "options": OWN_SUBS, "default": "fit_off"},
    {"key": "tracking", "group": "Framing", "stage": "export", "type": "select", "label": "Face tracking",
     "options": {"smooth": "Smooth (calm camera)", "normal": "Normal", "fast": "Fast (follows quickly)"},
     "default": "normal"},
    # ---- output
    {"key": "resolution", "group": "Output", "stage": "export", "type": "select", "label": "Resolution",
     "options": {"1080": "1080×1920 (Full HD)", "720": "720×1280 (smaller, faster)"}, "default": "1080"},
    {"key": "quality", "group": "Output", "stage": "export", "type": "select", "label": "Quality",
     "options": {"high": "High (bigger files)", "balanced": "Balanced", "small": "Small files"},
     "default": "balanced"},
    {"key": "loudnorm", "group": "Output", "stage": "export", "type": "toggle",
     "label": "Even out loudness (-14 LUFS)", "default": True},
    {"key": "auto_export", "group": "Output", "stage": "export", "type": "toggle",
     "label": "Export every clip as soon as a new video is analysed", "default": False},
    # ---- posting
    {"key": "auto_facebook", "group": "Facebook", "stage": "export", "type": "toggle",
     "label": "Post automatically: send every exported clip to the Pages ticked below", "default": False},
    {"key": "facebook_pages", "group": "Facebook", "stage": "export", "type": "pages", "label": "Pages for this project",
     "default": ""},  # Page folder names joined with "|", which Windows never allows in a name
]

# One click in a project's Settings tab: the catchy Reels look (these are also the defaults for new projects).
REELS_KEYS = ("min_len", "max_len", "caption_size", "caption_pos", "words_per_line", "top_text", "keyword_pop",
              "trim_silence", "cold_open", "tight_end", "punch_zoom", "progress_bar", "cover", "cover_embed", "captions")

SCHEMA = {o["key"]: o for o in OPTION_SCHEMA}
DEFAULTS = {o["key"]: o["default"] for o in OPTION_SCHEMA}
ANALYSE_KEYS = {o["key"] for o in OPTION_SCHEMA if o["stage"] == "analyse"}
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def normalise(raw: dict | None) -> dict:
    """Return a complete, valid options dict (unknown keys dropped, bad values replaced by defaults)."""
    raw = dict(raw or {})
    # older projects stored a length preset instead of min/max seconds
    if "min_len" not in raw and raw.get("length") in LENGTH_PRESETS:
        raw["min_len"], raw["max_len"] = LENGTH_PRESETS[raw["length"]]
    if "top_text" not in raw and "hook" in raw:  # older projects had an on/off hook switch
        raw["top_text"] = "intro" if str(raw["hook"]).lower() in ("1", "true", "yes", "on") else "off"
    if isinstance(raw.get("cover"), bool) or str(raw.get("cover")).lower() in ("true", "false"):  # was on/off
        raw["cover"] = "designed" if str(raw["cover"]).lower() == "true" else "off"
    if raw.get("style") == "neon" and not _HEX.match(str(raw.get("highlight", ""))):
        raw["highlight"] = "#33ff66"
    out = {}
    for key, spec in SCHEMA.items():
        value = raw.get(key, spec["default"])
        kind = spec["type"]
        try:
            if kind == "select":
                value = str(value)
                allowed = STYLE_LABELS if key == "style" else spec["options"]
                if value not in allowed:
                    value = spec["default"]
            elif kind in ("number", "range"):
                value = float(value)
                value = max(spec["min"], min(spec["max"], value))
                if float(spec["step"]).is_integer():
                    value = int(round(value))
            elif kind == "toggle":
                value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            elif kind == "color":
                value = str(value) if _HEX.match(str(value)) else spec["default"]
            elif kind == "text":
                value = re.sub(r"\s+", " ", str(value)).strip()[: spec["max_len"]]
            elif kind == "pages":
                value = "|".join(dict.fromkeys(p.strip() for p in str(value or "").split("|") if p.strip()))
        except (TypeError, ValueError):
            value = spec["default"]
        out[key] = value
    if out["min_len"] > out["max_len"]:
        out["min_len"], out["max_len"] = out["max_len"], out["min_len"]
    if out["max_len"] - out["min_len"] < 5:  # leave the picker some room
        out["max_len"] = min(SCHEMA["max_len"]["max"], out["min_len"] + 5)
        out["min_len"] = out["max_len"] - 5
    return out


def changed_analysis(old: dict, new: dict) -> bool:
    return any(old.get(k) != new.get(k) for k in ANALYSE_KEYS)


def ass_colour(hex_rgb: str) -> str:
    """#RRGGBB -> ASS &H00BBGGRR"""
    h = hex_rgb.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()
