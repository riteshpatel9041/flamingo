"""FFmpeg / FFprobe helpers. Every heavy media step goes through FFmpeg, which keeps RAM low."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import FFMPEG, FFPROBE

log = logging.getLogger("flamingo")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class MediaError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    if not FFMPEG or not FFPROBE:
        raise MediaError("FFmpeg was not found. Install it (winget install Gyan.FFmpeg) and restart Flamingo.")


def run(cmd: list[str], *, cwd: str | Path | None = None, timeout: float | None = None,
        input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    log.debug("run: %s", " ".join(map(str, cmd)))
    return subprocess.run(cmd, cwd=cwd, input=input_bytes, capture_output=True, timeout=timeout,
                          creationflags=_NO_WINDOW)


def _err(res: subprocess.CompletedProcess) -> str:
    text = res.stderr.decode("utf-8", "replace").strip()
    return text[-1500:] if text else f"exit code {res.returncode}"


def probe(src: str) -> dict:
    """Duration, size, fps and whether there is audio. `src` may be a path or a URL."""
    require_ffmpeg()
    res = run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", src], timeout=60)
    if res.returncode != 0:
        raise MediaError(f"Could not read the video: {_err(res)}")
    data = json.loads(res.stdout.decode("utf-8", "replace") or "{}")
    info = {"duration": 0.0, "width": 0, "height": 0, "fps": 0.0, "has_audio": False, "has_video": False,
            "video_duration": 0.0}
    try:
        info["duration"] = float(data.get("format", {}).get("duration") or 0.0)
    except ValueError:
        pass
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and not info["has_video"]:
            if s.get("disposition", {}).get("attached_pic"):
                continue
            info["has_video"] = True
            try:  # the picture's own length (the file's length can come from a longer sound track)
                info["video_duration"] = float(s.get("duration") or 0.0)
            except ValueError:
                pass
            w, h = int(s.get("width") or 0), int(s.get("height") or 0)
            rot = 0
            for sd in s.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = abs(int(sd["rotation"]))
            if rot in (90, 270):
                w, h = h, w
            info["width"], info["height"] = w, h
            num, _, den = (s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1").partition("/")
            try:
                info["fps"] = round(float(num) / float(den or 1), 3) if float(den or 1) else 0.0
            except ValueError:
                info["fps"] = 0.0
            if not info["duration"]:
                try:
                    info["duration"] = float(s.get("duration") or 0.0)
                except ValueError:
                    pass
        elif s.get("codec_type") == "audio":
            info["has_audio"] = True
    info["duration"] = round(info["duration"], 3)
    return info


def is_hdr(src: str) -> bool:
    """HDR10 / Dolby Vision / HLG, as recorded by most newer phones. Web streams are always asked for without it."""
    if str(src).startswith(("http://", "https://")) or not _can_tonemap():
        return False
    res = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
               "-of", "csv=p=0", str(src)], timeout=60)
    return res.stdout.decode("utf-8", "replace").strip().strip(",") in ("smpte2084", "arib-std-b67")


@lru_cache(maxsize=1)
def _can_tonemap() -> bool:
    """Small FFmpeg builds come without zscale."""
    listing = run([FFMPEG, "-hide_banner", "-filters"], timeout=30).stdout
    return b" zscale " in listing and b" tonemap " in listing


def extract_audio(src: str, out_path: Path, *, bitrate: str = "32k", start: float | None = None,
                  duration: float | None = None, wav: bool = False) -> Path:
    """Small mono 16 kHz audio: MP3 for cloud upload (~240 KB/min) or WAV for local Whisper."""
    require_ffmpeg()
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000"]
    cmd += ["-c:a", "pcm_s16le"] if wav else ["-c:a", "libmp3lame", "-b:a", bitrate]
    cmd.append(str(out_path))
    res = run(cmd)
    if res.returncode != 0 or not out_path.is_file():
        raise MediaError(f"Audio extraction failed: {_err(res)}")
    return out_path


_PTS_RE = re.compile(r"pts_time:([0-9.]+)")


def headers_arg(headers: dict | None) -> list[str]:
    """FFmpeg input option carrying HTTP headers (YouTube stream URLs refuse requests without them)."""
    if not headers:
        return []
    return ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())]


@lru_cache(maxsize=1)
def _http_chunking() -> bool:
    """FFmpeg 8+ can fetch HTTP inputs in fixed-size ranges (-request_size)."""
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-h", "protocol=http"], capture_output=True, text=True,
                             errors="replace", timeout=20, creationflags=_NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "request_size" in out


def input_args(src: str, headers: dict | None = None) -> list[str]:
    """Options to put before `-i src`. For web streams: YouTube throttles open-ended requests to a crawl and
    FFmpeg would read from the very start to reach a timestamp, so ask for 4 MB ranges instead (like yt-dlp),
    allow seeking by new requests, and retry the occasional refused (403) request."""
    if not str(src).startswith(("http://", "https://")):
        return []
    args = headers_arg(headers)
    if _http_chunking():
        args += ["-request_size", str(4 << 20), "-initial_request_size", str(1 << 20), "-seekable", "1"]
    return args + ["-reconnect", "1", "-reconnect_on_http_error", "403,429,5xx", "-reconnect_delay_max", "8"]


def small_decoders(src: str, width: int, height: int = -2) -> list[tuple[list[str], str]]:
    """Ways to read a video at a small size, fastest first: (options before -i, start of the filter chain).
    On NVIDIA cards frames are shrunk on the card; copying full-size frames back is what takes the time."""
    ways = [(["-hwaccel", "auto"], ""), ([], "")]
    if not str(src).startswith(("http://", "https://")) and nvenc_available():
        ways.insert(0, (["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                        f"scale_cuda={width}:{height}:format=nv12,hwdownload,format=nv12,"))
    return ways


def detect_scenes(src: str, *, threshold: float = 0.32, duration: float = 0.0,
                  headers: dict | None = None) -> list[float]:
    """Return scene-cut timestamps (seconds). Decodes at tiny resolution with hardware decode if possible."""
    require_ffmpeg()
    vf = f"scale=192:-2,select='gt(scene,{threshold})',showinfo"
    base = [FFMPEG, "-hide_banner", "-nostats", "-loglevel", "info"]
    for hw, shrink in small_decoders(src, 192) + [([], "")]:  # last: a plain retry (YouTube can refuse a request once)
        res = run(base + hw + input_args(src, headers) + ["-i", src, "-an", "-sn", "-vf", shrink + vf, "-f", "null", "-"])
        if res.returncode == 0:
            text = res.stderr.decode("utf-8", "replace")
            cuts = sorted({round(float(m.group(1)), 2) for line in text.splitlines()
                           if "Parsed_showinfo" in line for m in [_PTS_RE.search(line)] if m})
            # Ignore cuts closer than 0.6 s to each other (flashes, fades)
            cleaned: list[float] = []
            for c in cuts:
                if c > 0.3 and (not cleaned or c - cleaned[-1] >= 0.6) and (not duration or c < duration - 0.3):
                    cleaned.append(c)
            return cleaned
    log.warning("Scene detection failed: %s", _err(res))
    return []


def sample_frames(src: str, start: float, duration: float, *, fps: float = 2.0, height: int = 360,
                  src_w: int, src_h: int, headers: dict | None = None):
    """Yield (time_offset, BGR frame) at low resolution, piped straight from FFmpeg (no temp files)."""
    require_ffmpeg()
    h = height if src_h > height else src_h
    w = max(2, int(round(src_w * h / src_h / 2)) * 2)
    h = max(2, h // 2 * 2)
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", *input_args(src, headers), "-ss", f"{max(0.0, start):.3f}", "-i", src,
           "-t", f"{duration:.3f}", "-an", "-sn", "-vf", f"fps={fps},scale={w}:{h}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    frame_bytes = w * h * 3
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield idx / fps, np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            idx += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def stop_process(proc: subprocess.Popen, leftover: Path | None = None) -> None:
    """Stop a program and anything it started, then delete its unfinished file.

    Some installs (Chocolatey, Scoop) put a small launcher in place of ffmpeg.exe: stopping only that would leave
    the real FFmpeg running."""
    if proc.poll() is None:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10,
                               creationflags=_NO_WINDOW)
            except (OSError, subprocess.TimeoutExpired):
                pass
        proc.kill()
        proc.wait()
    if leftover is None:
        return
    for _ in range(20):  # Windows can hold on to the file for a moment after the program is gone
        try:
            leftover.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.1)
    log.warning("Could not delete the unfinished file %s", leftover)


@lru_cache(maxsize=1)
def nvenc_available() -> bool:
    """Try a tiny real NVENC encode once; drivers/GPUs without NVENC fail fast."""
    if not FFMPEG:
        return False
    res = run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
               "-c:v", "h264_nvenc", "-f", "null", "-"], timeout=30)
    ok = res.returncode == 0
    log.info("NVENC available: %s", ok)
    return ok


def find_silences(src: str, start: float, duration: float, min_len: float = 0.25) -> list[tuple[float, float]]:
    """Quiet stretches (clip-relative seconds) in a local audio/video file. The threshold sits between the clip's
    own noise floor and speech level, so pauses are found in noisy street vlogs as well as quiet rooms."""
    require_ffmpeg()
    res = run([FFMPEG, "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{duration:.3f}", "-i", src,
               "-vn", "-sn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    x = np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0
    frame = 320  # 20 ms
    n = len(x) // frame
    if n < 10:
        return []
    db = 20 * np.log10(np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-6)
    floor, speech = np.percentile(db, 10), np.percentile(db, 80)
    if speech - floor < 6:  # no clear pauses (music, constant noise)
        return []
    quiet = db < floor + 0.35 * (speech - floor)
    out, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * 0.02 >= min_len:
                out.append((round(i * 0.02, 3), round(min(duration, j * 0.02), 3)))
            i = j
        else:
            i += 1
    return out
