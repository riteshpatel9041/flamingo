"""Speech-to-text with word timestamps.

Order: Groq cloud Whisper (free key, near-zero load on the PC) -> local faster-whisper fallback.
Results are cached per source + language so re-analysing a video costs nothing.
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
import wave
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Plain resumable HTTPS downloads for the Whisper model: the "xet" transfer path can stall on some networks.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from app import gpu  # noqa: F401  (registers CUDA DLL folders before CTranslate2 loads)
from app.jobs import JobCancelled
from app.config import CACHE_DIR, MODELS_DIR, load_settings
from app.language import devanagari_ratio, merge_punctuation
from app.media import extract_audio, probe

log = logging.getLogger("flamingo")

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
CHUNK_SEC = 20 * 60          # 20 min of 32 kbps mono MP3 is ~4.8 MB, well under Groq's upload limit
LANG_CODE = {"auto": None, "en": "en", "hi": "hi", "hinglish": "hi"}

Progress = Callable[[float, str], None]


class TranscriptionError(RuntimeError):
    pass


class NoSpeechError(TranscriptionError):
    pass


def cache_key(source_id: str, language: str, engine_hint: str) -> str:
    return hashlib.sha1(f"{source_id}|{language}|{engine_hint}".encode()).hexdigest()[:16]


def transcribe(audio_src: str, source_id: str, language: str, workdir: Path, progress: Progress) -> dict:
    """Return {"language", "engine", "words": [{w,s,e}], "segments": [{s,e,text}]}."""
    settings = load_settings()
    engine_hint = "groq" if settings.get("groq_api_key") else f"local-{settings['local_whisper_model']}"
    key = cache_key(source_id, language, engine_hint)
    cached = CACHE_DIR / f"transcript_{key}.json"
    if cached.is_file():
        progress(0, "Using cached transcript")
        return json.loads(cached.read_text(encoding="utf-8"))

    result = None
    if settings.get("groq_api_key"):
        try:
            result = _groq(audio_src, language, workdir, settings, progress)
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - any cloud problem: fall back to the local model
            log.warning("Groq transcription failed, falling back to local Whisper: %s", exc)
            progress(0, f"Cloud transcription failed ({exc}); using local Whisper")
    if result is None:
        result = _local(audio_src, language, workdir, settings, progress)

    # Whisper can split a multi-byte character across tokens, leaving U+FFFD; drop those artefacts.
    for w in result["words"]:
        w["w"] = w["w"].replace("�", "").strip()
    result["words"] = [w for w in result["words"] if w["w"]]
    for seg in result.get("segments", []):
        seg["text"] = seg["text"].replace("�", "")
    if not result["words"]:
        raise NoSpeechError("No speech was found in this video.")
    if language == "auto" and result.get("language") in (None, "", "hi", "hindi") and devanagari_ratio(result["words"]) > 0.2:
        result["language"] = "hi"
    cached.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- Groq

def _groq(audio_src: str, language: str, workdir: Path, settings: dict, progress: Progress) -> dict:
    info = probe(audio_src)
    total = info["duration"] or 1.0
    starts = [i * CHUNK_SEC for i in range(int(total // CHUNK_SEC) + 1) if i * CHUNK_SEC < total - 0.5] or [0.0]
    words: list[dict] = []
    segments: list[dict] = []
    detected = None
    for n, start in enumerate(starts):
        progress(100 * n / len(starts), f"Transcribing with Groq ({n + 1}/{len(starts)})...")
        part = extract_audio(audio_src, workdir / f"groq_part_{n}.mp3", start=start, duration=CHUNK_SEC)
        data = _groq_request(part, language, settings)
        part.unlink(missing_ok=True)
        detected = detected or data.get("language")
        seg_list = [{"s": round(s["start"] + start, 2), "e": round(s["end"] + start, 2), "text": s["text"].strip()}
                    for s in data.get("segments", []) or []]
        w_list = [{"w": w["word"].strip(), "s": round(w["start"] + start, 2), "e": round(w["end"] + start, 2)}
                  for w in data.get("words", []) or [] if w.get("word", "").strip()]
        words.extend(merge_punctuation(w_list, seg_list))
        segments.extend(seg_list)
    return {"language": _norm_lang(detected) or LANG_CODE.get(language) or "en",
            "engine": f"groq:{settings['groq_model']}", "words": words, "segments": segments}


def _groq_request(path: Path, language: str, settings: dict) -> dict:
    # httpx multipart: a dict, with a list for the repeated field
    data = {"model": settings["groq_model"], "response_format": "verbose_json", "temperature": "0",
            "timestamp_granularities[]": ["word", "segment"]}
    code = LANG_CODE.get(language)
    if code:
        data["language"] = code
    if language == "hinglish":
        data["prompt"] = "Hinglish conversation, Hindi mixed with English words."
    headers = {"Authorization": f"Bearer {settings['groq_api_key']}"}
    for attempt in range(4):
        try:
            with path.open("rb") as fh:
                r = httpx.post(GROQ_URL, headers=headers, data=data, files={"file": (path.name, fh, "audio/mpeg")},
                               timeout=300)
        except httpx.HTTPError as exc:
            if attempt == 3:
                raise TranscriptionError(f"network error: {exc}") from exc
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and attempt < 3:
            wait = float(r.headers.get("retry-after", "20") or 20)
            if wait > 120:
                raise TranscriptionError("Groq free-tier limit reached")
            time.sleep(wait + 1)
            continue
        if r.status_code in (401, 403):
            raise TranscriptionError("Groq API key was rejected")
        raise TranscriptionError(f"Groq error {r.status_code}: {r.text[:200]}")
    raise TranscriptionError("Groq kept rate-limiting")


def _norm_lang(lang: str | None) -> str | None:
    if not lang:
        return None
    lang = lang.lower()
    return {"english": "en", "hindi": "hi", "urdu": "hi"}.get(lang, lang[:2])


# --------------------------------------------------------------------------- local faster-whisper

def _local(audio_src: str, language: str, workdir: Path, settings: dict, progress: Progress) -> dict:
    from faster_whisper import WhisperModel  # imported lazily: only costs RAM when used

    model_name = settings.get("local_whisper_model") or "large-v3-turbo"
    want = settings.get("local_whisper_device", "auto")
    devices = []
    if want in ("auto", "cuda") and gpu.cuda_whisper_ok():
        devices.append(("cuda", "int8_float16"))
    if want != "cuda" or not devices:
        devices.append(("cpu", "int8"))

    wav = extract_audio(audio_src, workdir / "local_audio.wav", wav=True)
    # Load samples ourselves: faster-whisper's own decoder breaks with newer PyAV releases.
    with wave.open(str(wav), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    total = len(samples) / 16000 or 1.0
    last_exc: Exception | None = None
    try:
        for device, compute in devices:
            model = None
            try:
                progress(0, f"Loading local Whisper '{model_name}' on {device.upper()} (first run downloads it)...")
                model = WhisperModel(model_name, device=device, compute_type=compute, download_root=str(MODELS_DIR),
                                     cpu_threads=4)
                code = LANG_CODE.get(language)
                seg_iter, info = model.transcribe(
                    samples, language=code, word_timestamps=True, vad_filter=True, beam_size=3,
                    vad_parameters={"min_silence_duration_ms": 500},
                    initial_prompt="Hinglish conversation, Hindi mixed with English words." if language == "hinglish" else None,
                    condition_on_previous_text=False,
                )
                words: list[dict] = []
                segments: list[dict] = []
                for seg in seg_iter:
                    segments.append({"s": round(seg.start, 2), "e": round(seg.end, 2), "text": seg.text.strip()})
                    for w in seg.words or []:
                        if w.word.strip():
                            words.append({"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)})
                    progress(min(99.0, 100 * seg.end / total), f"Transcribing locally on {device.upper()}...")
                return {"language": _norm_lang(info.language) or code or "en",
                        "engine": f"local:{model_name}:{device}", "words": words, "segments": segments}
            except Exception as exc:  # CUDA DLL / OOM problems -> try the next device
                last_exc = exc
                log.warning("Local Whisper on %s failed: %s", device, exc)
            finally:
                del model
                gc.collect()
    finally:
        wav.unlink(missing_ok=True)
    raise TranscriptionError(f"Local transcription failed: {last_exc}")
