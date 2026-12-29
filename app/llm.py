"""Text AI providers, tried in order:
  1. Gemini (free AI Studio key); when the chosen model is busy or used up, its lighter sibling on the same key
  2. Groq chat models (free, reuses the Groq transcription key)
  3. any OpenAI-compatible endpoint (OmniRoute, OpenRouter, Ollama, LM Studio...)
Everything returns parsed JSON."""
from __future__ import annotations

import base64
import json
import logging
import re
import time

import httpx

from app.config import load_settings

log = logging.getLogger("flamingo")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Rough prompt-size ceilings (characters). Groq's free tier allows only a few thousand tokens per minute
# per model, so long transcripts are skipped there rather than sent and rejected.
PROMPT_LIMIT = {"gemini": 1_500_000, "groq": 16_000, "openai": 60_000}


class LLMError(RuntimeError):
    pass


class QuotaError(LLMError):
    """Free-tier quota used up: skip this provider for a while instead of asking it every time."""

    def __init__(self, message: str, wait: float):
        super().__init__(message)
        self.wait = wait


GEMINI_BACKUP = "gemini-flash-lite-latest"  # has its own free quota and is rarely overloaded
GROQ_EYES = "qwen/qwen3.8-27b"  # the Groq model that can look at pictures
HANG_REST = 300  # seconds to skip a provider that didn't answer in time

_resting: dict[str, float] = {}  # provider -> time it may be asked again


def _quota_error(r: httpx.Response) -> QuotaError | None:
    if r.status_code != 429:
        return None
    body = r.text
    if "PerDay" in body or "per day" in body.lower():
        return QuotaError("free daily quota used up (resets at midnight Pacific time); using the backup AI", 3600)
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', body)
    wait = float(m.group(1)) if m else float(r.headers.get("retry-after", 0) or 0)
    if wait > 30 or "quota" in body.lower():
        return QuotaError(f"free quota reached; resting it for {max(60, int(wait))} s", max(60.0, wait))
    return None


def available() -> list[str]:
    s = load_settings()
    out = []
    if s.get("gemini_api_key"):
        out.append("gemini")
    if s.get("groq_api_key") and s.get("groq_llm_model"):
        out.append("groq")
    if s.get("openai_base_url") and s.get("openai_model"):
        out.append("openai")
    return out


def ask_json(system: str, user: str, *, max_tokens: int = 8192, temperature: float = 0.3, patience: float = 0):
    """Try each configured provider in order; return (parsed_json, provider_name).
    `patience`: when every provider is only resting, wait up to this many seconds for one (background work)."""
    try:
        return _ask_once(system, user, max_tokens, temperature)
    except LLMError:
        size = len(system) + len(user)
        ready = min((_resting.get(p, 0) for p in available() if size <= PROMPT_LIMIT[p]), default=0)
        wait = ready - time.time()
        if not 0 < wait <= patience:
            raise
        log.info("AI limit reached; continuing in %.0f s", wait)
        time.sleep(wait + 1)
        return _ask_once(system, user, max_tokens, temperature)


def ask_about_picture(system: str, user: str, jpeg: bytes, *, max_tokens: int = 6000, temperature: float = 0.2):
    """Like ask_json, about one picture. Only Gemini and Groq are asked."""
    s, errors = load_settings(), []
    picture = base64.b64encode(jpeg).decode()
    for provider, resting in (("gemini", "gemini"), ("groq", GROQ_EYES)):
        if provider not in available() or _resting.get(resting, 0) > time.time():
            continue
        try:
            call = _gemini if provider == "gemini" else _groq_picture
            return parse_json(call(s, system, user, max_tokens, temperature, picture)), provider
        except QuotaError as exc:
            _resting[resting] = time.time() + exc.wait
            errors.append(f"{provider}: {exc}")
        except (LLMError, httpx.HTTPError, ValueError) as exc:
            errors.append(f"{provider}: {exc or 'no answer in time'}")
    raise LLMError("; ".join(errors) or "No AI that can look at pictures is ready")


def _ask_once(system: str, user: str, max_tokens: int, temperature: float):
    s = load_settings()
    errors = []
    for provider in available():
        if _resting.get(provider, 0) > time.time():
            errors.append(f"{provider}: resting after a quota error or no answer")
            continue
        if len(system) + len(user) > PROMPT_LIMIT[provider]:
            errors.append(f"{provider}: prompt too large for this provider")
            continue
        try:
            text = _CALL[provider](s, system, user, max_tokens, temperature)
            return parse_json(text), provider
        except QuotaError as exc:
            _resting[provider] = time.time() + exc.wait
            log.warning("%s: %s", provider, exc)
            errors.append(f"{provider}: {exc}")
        except httpx.TimeoutException:  # don't wait for it again on every caption batch
            _resting[provider] = time.time() + HANG_REST
            log.warning("%s did not answer in time; skipping it for %d s", provider, HANG_REST)
            errors.append(f"{provider}: no answer in time")
        except (LLMError, httpx.HTTPError, ValueError) as exc:
            log.warning("%s failed: %s", provider, exc)
            errors.append(f"{provider}: {exc}")
    raise LLMError("; ".join(errors) or "No AI provider configured")


def _post_with_retry(url: str, *, headers: dict, payload: dict, timeout: float = 180, tries: int = 3) -> dict:
    # Two quick retries, then give up so the next provider (e.g. Groq) can answer instead of waiting minutes.
    for attempt in range(tries):
        r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        quota = _quota_error(r)
        if quota:
            raise quota
        if r.status_code in (429, 500, 502, 503, 504) and attempt < tries - 1:
            wait = float(r.headers.get("retry-after", 0) or 0) or 4 * (attempt + 1)
            if wait > 30:
                break
            log.info("AI provider busy (HTTP %s); retrying in %.0f s", r.status_code, wait)
            time.sleep(wait)
            continue
        if r.status_code in (401, 403):
            raise LLMError("API key rejected")
        raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise LLMError("rate limited (free-tier quota reached?)")


def _gemini(s: dict, system: str, user: str, max_tokens: int, temperature: float, picture: str = "") -> str:
    main = s["gemini_model"]
    if main != GEMINI_BACKUP and _resting.get(main, 0) <= time.time():
        try:
            return _gemini_model(main, s, system, user, max_tokens, temperature, picture, tries=1)
        except QuotaError as exc:
            _resting[main] = time.time() + exc.wait
            log.warning("%s: %s", main, exc)
        except httpx.TimeoutException:
            _resting[main] = time.time() + HANG_REST
            log.warning("%s did not answer in time; using %s for %d s", main, GEMINI_BACKUP, HANG_REST)
        except LLMError as exc:
            if "key rejected" in str(exc):
                raise
            _resting[main] = time.time() + 180
            log.warning("%s is not available (%s); using %s", main, str(exc)[:80], GEMINI_BACKUP)
    return _gemini_model(GEMINI_BACKUP, s, system, user, max_tokens, temperature, picture, tries=3)


def _gemini_model(model: str, s: dict, system: str, user: str, max_tokens: int, temperature: float, picture: str,
                  tries: int) -> str:
    look = [{"inlineData": {"mimeType": "image/jpeg", "data": picture}}] if picture else []
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [*look, {"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens,
                             "responseMimeType": "application/json",
                             # light thinking: ~3x faster picks, same quality for this task
                             "thinkingConfig": ({"thinkingBudget": 1024} if "gemini-2" in model
                                                else {"thinkingLevel": "low"})},
    }
    data = _post_with_retry(GEMINI_URL.format(model=model),
                            headers={"x-goog-api-key": s["gemini_api_key"]}, payload=payload,
                            tries=tries,
                            timeout=75 if len(user) > 8000 else 45 if picture else 30)  # a busy Gemini can hang; let the backup answer instead
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    except (KeyError, IndexError) as exc:
        reason = data.get("promptFeedback", {}).get("blockReason") or data.get("candidates", [{}])[0].get("finishReason")
        raise LLMError(f"empty Gemini reply ({reason})") from exc


def _groq(s: dict, system: str, user: str, max_tokens: int, temperature: float) -> str:
    model = s["groq_llm_model"]
    payload = {"model": model, "temperature": temperature, "max_completion_tokens": min(max_tokens, 8192),
               "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": system + "\nReply with JSON only."},
                            {"role": "user", "content": user}]}
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"  # faster, and leaves the token budget for the answer
    data = _post_with_retry(GROQ_CHAT_URL, headers={"Authorization": f"Bearer {s['groq_api_key']}"},
                            payload=payload, timeout=120)
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise LLMError("empty Groq reply") from exc


def _groq_picture(s: dict, system: str, user: str, max_tokens: int, temperature: float, picture: str) -> str:
    payload = {"model": GROQ_EYES, "temperature": temperature, "max_completion_tokens": min(max_tokens, 6000),
               "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": system + "\nReply with JSON only."},
                            {"role": "user", "content": [
                                {"type": "text", "text": user},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}}]}]}
    data = _post_with_retry(GROQ_CHAT_URL, headers={"Authorization": f"Bearer {s['groq_api_key']}"},
                            payload=payload, timeout=60)
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise LLMError("empty Groq reply") from exc


def _openai(s: dict, system: str, user: str, max_tokens: int, temperature: float) -> str:
    base = s["openai_base_url"].rstrip("/")
    if not base.endswith("/v1") and "/v1/" not in base + "/":
        base += "/v1"
    headers = {"Content-Type": "application/json"}
    if s.get("openai_api_key"):
        headers["Authorization"] = f"Bearer {s['openai_api_key']}"
    payload = {"model": s["openai_model"], "temperature": temperature, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system + "\nReply with JSON only."},
                            {"role": "user", "content": user}]}
    data = _post_with_retry(f"{base}/chat/completions", headers=headers, payload=payload, timeout=300)
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise LLMError("empty reply") from exc


_CALL = {"gemini": _gemini, "groq": _groq, "openai": _openai}


def parse_json(text: str):
    """Parse JSON from a model reply, tolerating code fences and <think> blocks."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        a, b = text.find(open_c), text.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("reply was not valid JSON")


def rows(reply, key: str) -> list[dict]:
    """The list of answers in a reply. Models send {"key": [...]}, [{"key": [...]}] or just the list."""
    if isinstance(reply, list) and len(reply) == 1 and isinstance(reply[0], dict) and isinstance(reply[0].get(key), list):
        reply = reply[0]
    found = reply.get(key) if isinstance(reply, dict) else reply
    return [r for r in found if isinstance(r, dict)] if isinstance(found, list) else []


def test_connection() -> dict:
    """Small call used by the Settings page."""
    out = {}
    labels = {"gemini": "gemini", "groq": "groq AI", "openai": "openai"}
    for provider in ("gemini", "groq", "openai"):
        label = labels[provider]
        if provider not in available():
            out[label] = "not configured"
            continue
        s = load_settings()
        try:
            reply = parse_json(_CALL[provider](s, "You are a test.", 'Return {"ok": true} as JSON.', 1024, 0))
            out[label] = "ok" if isinstance(reply, dict) else "unexpected reply"
        except Exception as exc:  # noqa: BLE001
            out[label] = f"error: {exc}"
    return out
