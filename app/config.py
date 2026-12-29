"""Paths, user settings and external tool discovery."""
from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.environ.get("FLAMINGO_STORAGE", BASE_DIR / "storage"))
PROJECTS_DIR = STORAGE_DIR / "projects"
CACHE_DIR = STORAGE_DIR / "cache"
EXPORTS_DIR = STORAGE_DIR / "exports"
MODELS_DIR = STORAGE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
YUNET_MODEL = ASSETS_DIR / "models" / "face_detection_yunet_2023mar.onnx"
WEB_DIR = BASE_DIR / "web"
SETTINGS_FILE = STORAGE_DIR / "settings.json"

for _d in (PROJECTS_DIR, CACHE_DIR, EXPORTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

HOST = os.environ.get("FLAMINGO_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLAMINGO_PORT", "8000"))

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".ts"}

DEFAULT_SETTINGS: dict = {
    # Cloud (free tiers). Keys are stored only in storage/settings.json on this PC.
    "groq_api_key": "",
    "groq_model": "whisper-large-v3",
    "gemini_api_key": "",
    "gemini_model": "gemini-flash-latest",
    "groq_llm_model": "openai/gpt-oss-120b",  # free backup AI on the same Groq key ("" = off)
    # Any OpenAI-compatible endpoint: OmniRoute, OpenRouter, Ollama, LM Studio...
    "openai_base_url": "",
    "openai_model": "",
    "openai_api_key": "",
    # Local fallback transcription
    "local_whisper_model": "large-v3-turbo",
    "local_whisper_device": "auto",   # auto | cuda | cpu
    # Rendering
    "use_nvenc": True,
    # PostGenie's main folder, with one folder per Facebook Page ("" = not used)
    "facebook_folder": "",
}

SECRET_KEYS = {"groq_api_key", "gemini_api_key", "openai_api_key"}

_lock = threading.Lock()


def load_settings() -> dict:
    data = dict(DEFAULT_SETTINGS)
    try:
        data.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    # Environment variables override the file (handy for scripts / CI).
    for key in DEFAULT_SETTINGS:
        env = os.environ.get(f"FLAMINGO_{key.upper()}")
        if env:
            data[key] = env if not isinstance(DEFAULT_SETTINGS[key], bool) else env.lower() in ("1", "true", "yes")
    # A stored value that can't be a key (e.g. a pasted link) counts as "not set", so the UI asks for it again.
    for key in SECRET_KEYS:
        if data.get(key):
            try:
                _check_key(key, data[key])
            except SettingsError:
                data[key] = ""
    return data


def save_settings(update: dict) -> dict:
    with _lock:
        current = load_settings()
        for key, value in update.items():
            if key not in DEFAULT_SETTINGS:
                continue
            if key in SECRET_KEYS and isinstance(value, str) and set(value) == {"•"}:
                continue  # masked placeholder sent back unchanged
            if isinstance(DEFAULT_SETTINGS[key], bool):
                value = bool(value)
            elif isinstance(value, str):
                value = value.strip().strip('"').strip()
                if key in SECRET_KEYS and value:
                    _check_key(key, value)
                if key == "facebook_folder" and value and value != current[key] and not (
                        Path(value).is_absolute() and Path(value).is_dir()):
                    raise SettingsError("The Facebook folder was not found. Paste its full path.")
            current[key] = value
        SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
        return current


class SettingsError(ValueError):
    pass


_KEY_NAMES = {"groq_api_key": "Groq", "gemini_api_key": "Gemini", "openai_api_key": "OpenAI-compatible"}


def _check_key(key: str, value: str) -> None:
    name = _KEY_NAMES.get(key, key)
    if value.lower().startswith(("http://", "https://", "www.")):
        raise SettingsError(f"The {name} API key box contains a web link, not a key. Copy the key itself.")
    if any(c.isspace() for c in value):
        raise SettingsError(f"The {name} API key contains spaces; paste only the key.")
    if key == "groq_api_key" and not value.startswith("gsk_"):
        raise SettingsError("Groq API keys start with 'gsk_'. Copy the key from console.groq.com/keys.")


def public_settings() -> dict:
    """Settings safe to send to the browser: secrets are masked."""
    data = load_settings()
    for key in SECRET_KEYS:
        data[key] = "•" * 8 if data.get(key) else ""
    return data


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidates = [
        Path("C:/ffmpeg/bin") / f"{name}.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "ffmpeg" / "bin" / f"{name}.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


FFMPEG = _find_binary("ffmpeg")
FFPROBE = _find_binary("ffprobe")
