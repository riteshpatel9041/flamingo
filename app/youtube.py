"""YouTube (and other yt-dlp supported sites) without downloading the whole video.

* Analysis downloads only the audio track (small) and scans a tiny 240p stream for scene cuts.
* Rendering reads just the needed seconds straight from the stream URLs with FFmpeg.

Only use videos you own or have permission to use.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

log = logging.getLogger("flamingo")

_URL_TTL = 3 * 3600  # signed stream URLs expire; refresh well before that
_url_cache: dict[tuple[str, str], tuple[float, dict]] = {}


class YouTubeError(RuntimeError):
    pass


def _js_runtimes() -> dict:
    """YouTube now needs a JavaScript runtime to solve its player challenges (otherwise: HTTP 403).
    yt-dlp enables Deno by default; also allow Node.js / Bun if they're installed."""
    found = {name: {"path": p} for name in ("deno", "node", "bun") if (p := shutil.which(name))}
    return found or {"deno": {}}


def _ydl(extra: dict | None = None):
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "noprogress": True,
            "js_runtimes": _js_runtimes()}
    opts.update(extra or {})
    return YoutubeDL(opts)


def info(url: str) -> dict:
    try:
        with _ydl() as ydl:
            data = ydl.extract_info(url, download=False)
    except Exception as exc:  # yt-dlp raises many types
        raise YouTubeError(_friendly(exc)) from exc
    if data.get("_type") == "playlist":
        raise YouTubeError("Playlists aren't supported; paste a single video link.")
    if data.get("is_live"):
        raise YouTubeError("Live streams aren't supported.")
    return {"id": data.get("id"), "title": data.get("title") or "YouTube video", "duration": float(data.get("duration") or 0),
            "width": int(data.get("width") or 0), "height": int(data.get("height") or 0),
            "uploader": data.get("uploader") or "", "webpage_url": data.get("webpage_url") or url,
            "thumbnail": data.get("thumbnail") or ""}


def download_audio(url: str, out_dir: Path, progress=lambda p, m: None) -> Path:
    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(100 * d.get("downloaded_bytes", 0) / total, "Fetching audio track only...")

    opts = {"format": "bestaudio[abr<=160]/bestaudio/best", "outtmpl": str(out_dir / "source_audio.%(ext)s"),
            "progress_hooks": [hook]}
    try:
        with _ydl(opts) as ydl:
            data = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(data))
    except Exception as exc:
        raise YouTubeError(_friendly(exc)) from exc
    if not path.is_file():
        found = sorted(out_dir.glob("source_audio.*"))
        if not found:
            raise YouTubeError("Audio download produced no file.")
        path = found[0]
    return path


def stream_urls(url: str, quality: str = "render") -> dict:
    """Direct media URLs: {"video": url, "audio": url|None, "width", "height"}.

    quality: "render" (best <=1080p), "sharp" (1440p, for pictures that are cropped and enlarged), "faces" (<=360p for face tracking) or "scan" (<=240p for scene cuts)."""
    key = (url, quality)
    hit = _url_cache.get(key)
    if hit and time.time() - hit[0] < _URL_TTL:
        return hit[1]
    # Prefer MP4/H.264 + M4A: their seek index sits at the start, so FFmpeg can jump straight to a clip
    # (YouTube's WebM streams make it read from the beginning), and the GPU decodes H.264 natively.
    normal = ("bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080][vcodec!*=av01]+ba"
              "/bv*[height<=1080]+ba/b[height<=1080]/b")
    fmt = {
        "render": normal,
        "sharp": f"bv*[height>1080][height<=1440][ext=mp4][protocol=https][dynamic_range=?SDR]+ba[ext=m4a]/{normal}",
        "faces": "bv*[height<=360][vcodec^=avc1]/bv*[height<=360][vcodec!*=av01]/bv*[height<=480]/wv*/b",
    }.get(quality, "bv*[height<=240][vcodec^=avc1]/bv*[height<=240]/wv*/b")
    try:
        with _ydl({"format": fmt}) as ydl:
            data = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise YouTubeError(_friendly(exc)) from exc
    req = data.get("requested_formats") or [data]
    video = next((f for f in req if f.get("vcodec") not in (None, "none")), req[0])
    audio = next((f for f in req if f.get("acodec") not in (None, "none") and f is not video), None)
    # FFmpeg reads these directly in 4 MB ranges (see media.input_args).
    res = {"video": video["url"], "audio": audio["url"] if audio else None,
           "width": int(video.get("width") or data.get("width") or 0),
           "height": int(video.get("height") or data.get("height") or 0),
           "headers": video.get("http_headers") or {}}
    for u in (res["video"], res["audio"]):
        if u:
            _warm(u, res["headers"])
    _url_cache[key] = (time.time(), res)
    return res


def _warm(url: str, headers: dict, tries: int = 12) -> None:
    """A fresh YouTube stream URL is often refused (403) for its first few requests, then served normally.
    Knock (1 byte at a time) until it answers, so FFmpeg's real requests go through first time."""
    import httpx
    for attempt in range(tries):
        try:
            with httpx.stream("GET", url, headers={**headers, "Range": "bytes=0-0"}, timeout=20) as r:
                if r.status_code < 400:
                    return
        except httpx.HTTPError:
            pass
        time.sleep(min(2.0, 0.3 * (attempt + 1)))
    log.warning("YouTube kept refusing a stream after %d tries; continuing anyway", tries)


def _friendly(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "sign in to confirm" in low or "bot" in low:
        return "YouTube asked for a sign-in check (bot protection). Try again later or use a downloaded file."
    if "private video" in low:
        return "This video is private."
    if "unsupported url" in low:
        return "That link isn't a supported video URL."
    if "age" in low and "restrict" in low:
        return "Age-restricted videos aren't supported."
    return msg.replace("ERROR: ", "")[:300]
