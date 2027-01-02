"""Projects: one source video + its transcript, scene cuts and suggested clips, saved as JSON on disk.
Also holds the analyse / render pipelines that run as background jobs."""
from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from app import action, facebook, highlights, languages_ai, listen, options as optmod, posts, reels, reframe, youtube
from app.captions import HOOK_TOP, build_ass, hook_layout, hook_place, lines_for_editing, lines_from_edits
from app.config import EXPORTS_DIR, PROJECTS_DIR, VIDEO_EXTENSIONS, load_settings
from app.jobs import JobContext
from app.language import (build_sentences, group_caption_lines, has_hindi_script, has_urdu,
                          transliterate_devanagari, urdu_to_devanagari)
from app.media import MediaError, detect_scenes, find_silences, is_hdr, probe
from app.render import SIZES, render, save_cover
from app import cover as covers
from app.transcribe import NoSpeechError, transcribe

log = logging.getLogger("flamingo")
_lock = threading.RLock()
_send_lock = threading.Lock()



class ProjectError(ValueError):
    pass


# --------------------------------------------------------------------------- storage

def _dir(pid: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{10}", pid or ""):
        raise ProjectError("Invalid project id")
    return PROJECTS_DIR / pid


def load(pid: str) -> dict:
    path = _dir(pid) / "project.json"
    if not path.is_file():
        raise ProjectError("Project not found")
    return json.loads(path.read_text(encoding="utf-8"))


def save(project: dict) -> dict:
    with _lock:
        d = _dir(project["id"])
        d.mkdir(parents=True, exist_ok=True)
        project["updated"] = time.time()
        tmp = d / "project.json.tmp"
        tmp.write_text(json.dumps(project, ensure_ascii=False, indent=1), encoding="utf-8")
        for attempt in range(20):
            try:
                tmp.replace(d / "project.json")
                break
            except PermissionError:  # Windows: another program (antivirus, a reader) has it open for a moment
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))
    return project


def load_words(pid: str) -> list[dict]:
    path = _dir(pid) / "words.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _save_quiet(pid: str, quiet: list) -> None:
    (_dir(pid) / "quiet.json").write_text(json.dumps(quiet), encoding="utf-8")


def load_quiet(pid: str) -> list[tuple[float, float]]:
    """Where the video goes quiet ([] for projects analysed before this was measured)."""
    path = _dir(pid) / "quiet.json"
    return [tuple(q) for q in json.loads(path.read_text(encoding="utf-8"))] if path.is_file() else []


def list_projects() -> list[dict]:
    out = []
    for p in PROJECTS_DIR.glob("*/project.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({k: d.get(k) for k in ("id", "title", "status", "created", "updated", "error")}
                   | {"clips": len(d.get("clips", [])), "kind": d["source"]["kind"],
                      "duration": d["source"].get("duration", 0), "thumbnail": d["source"].get("thumbnail", ""),
                      "pages": (d.get("options") or {}).get("facebook_pages", "")})
    return sorted(out, key=lambda x: x.get("updated") or 0, reverse=True)


def delete(pid: str) -> None:
    shutil.rmtree(_dir(pid), ignore_errors=True)


def update_clip(pid: str, clip_id: str, changes: dict) -> dict:
    with _lock:
        project = load(pid)
        clip = _find_clip(project, clip_id)
        dur = project["source"].get("duration") or 1e9
        if "parts" in changes:
            _set_parts(clip, changes["parts"], dur)
        elif "start" in changes or "end" in changes:
            start = float(changes.get("start", clip["start"]))
            end = float(changes.get("end", clip["end"]))
            start, end = round(max(0.0, start), 2), round(min(dur, end), 2)
            if end - start < 1.0:
                raise ProjectError("A clip must be at least 1 second long")
            if end - start > 300:
                raise ProjectError("A clip can be at most 5 minutes long")
            if (start, end) != (clip["start"], clip["end"]) or clip.get("parts"):
                if end != clip["end"]:  # an ending set by hand is kept, also when it is after the last word
                    clip["keep_until"] = end
                _forget_cut(clip)
                clip.pop("parts", None)
                clip["start"], clip["end"] = start, end
                spoken = " ".join(w["w"] for w in clip_words(clip, load_words(pid)))
                clip["text"] = spoken or clip.get("text", "")
        for key in ("title", "hook"):
            if key in changes:
                clip[key] = str(changes[key])[:150]
        if "cover_text" in changes:
            clip["cover_text"] = re.sub(r"\s+", " ", str(changes["cover_text"])).strip()[:60]
        if "selected" in changes:
            clip["selected"] = bool(changes["selected"])
        save(project)
        return clip


def _forget_cut(clip: dict) -> None:
    """Everything that was worked out for the old start and end."""
    clip["captions"] = {}
    for key in ("plan_cache", "extras", "cover_cache", "preview"):
        clip.pop(key, None)


def _set_parts(clip: dict, parts, dur: float) -> None:
    """Shots of a wordless clip, in playing order (the user removed some, or moved one to the front)."""
    try:
        clean = [[round(max(0.0, float(a)), 2), round(min(dur, float(b)), 2)] for a, b in parts]
    except (TypeError, ValueError) as exc:
        raise ProjectError("These shots could not be read") from exc
    if not clip.get("parts") or not clean or len(clean) > 40 or any(b - a < 0.5 for a, b in clean):
        raise ProjectError("A clip needs at least one shot")
    _forget_cut(clip)
    clip.update(parts=clean, start=min(p[0] for p in clean), end=max(p[1] for p in clean))


def words_around(pid: str, clip_id: str, room: float = 30.0) -> list[dict]:
    """The words in and around a clip, to choose where it starts and ends. `from` / `to`: where to cut so that the
    clip starts / ends with this word, in the silence next to it."""
    project = load(pid)
    clip = _find_clip(project, clip_id)
    roman = resolve_script(project) == "roman"
    words, quiet, out = load_words(pid), load_quiet(pid), []
    for i, w in enumerate(words):
        if w["e"] < clip["start"] - room or w["s"] > clip["end"] + room:
            continue
        text = urdu_to_devanagari(w["w"]) if has_urdu(w["w"]) else w["w"]
        said = listen.word_end(w)
        before = listen.word_end(words[i - 1]) if i else 0.0
        after = words[i + 1]["s"] if i + 1 < len(words) else said + 1.0
        out.append({"w": transliterate_devanagari(text) if roman else text, "s": w["s"],
                    "from": listen.snap_start(w["s"], quiet, floor=min(before, w["s"])),
                    "to": listen.snap_end(said, quiet, max(after - 0.05, said)), "pause": after - said >= 0.35})
    return out


def about(clip: dict) -> str:
    """What the AI should know about a clip when it writes titles, covers and posts."""
    if clip.get("text") or not clip.get("sees"):
        return clip.get("text", "")
    return f"(Nothing is said in this clip. The picture shows: {clip['sees']})"


def _find_clip(project: dict, clip_id: str) -> dict:
    for c in project.get("clips", []):
        if c["id"] == clip_id:
            return c
    raise ProjectError("Clip not found")


# --------------------------------------------------------------------------- create

def create(source: str, options: dict) -> dict:
    source = (source or "").strip().strip('"')
    if not source:
        raise ProjectError("Paste a YouTube link or a video file path")
    opts = normalise_options(options)
    pid = uuid.uuid4().hex[:10]
    if re.match(r"^https?://", source, re.I):
        meta = youtube.info(source)
        src = {"kind": "url", "url": meta["webpage_url"], "video_id": meta["id"], "duration": meta["duration"],
               "width": meta["width"], "height": meta["height"], "thumbnail": meta["thumbnail"],
               "is_youtube": "youtube.com" in meta["webpage_url"] or "youtu.be" in meta["webpage_url"]}
        title = meta["title"]
        if meta["duration"] and meta["duration"] > 4 * 3600:
            raise ProjectError("Videos longer than 4 hours aren't supported")
    else:
        path = Path(source)
        if not path.is_file():
            raise ProjectError("File not found. Check the path.")
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ProjectError(f"Unsupported file type {path.suffix}")
        info = probe(str(path))
        if not info["has_video"]:
            raise ProjectError("This file has no picture, only sound.")
        if not info["has_audio"] and opts["mode"] == "talk":
            raise ProjectError("This video has no sound. Set “Pick clips by” to Auto or What is seen.")
        st = path.stat()
        src = {"kind": "file", "path": str(path.resolve()), "duration": info["duration"], "width": info["width"],
               "height": info["height"], "fps": info["fps"], "has_audio": info["has_audio"], "size": st.st_size, "mtime": int(st.st_mtime)}
        title = path.stem
    project = {"id": pid, "title": title, "created": time.time(), "status": "new", "error": None,
               "source": src, "options": opts, "clips": [], "scenes": [], "sentences": []}
    return save(project)


def normalise_options(o: dict) -> dict:
    return optmod.normalise(o)


def source_id(project: dict) -> str:
    s = project["source"]
    return f"url:{s['video_id']}" if s["kind"] == "url" else f"file:{s['path']}:{s['size']}:{s['mtime']}"


# --------------------------------------------------------------------------- analyse

def analyse(ctx: JobContext, pid: str) -> dict:
    project = load(pid)
    project.update(status="analyzing", error=None)
    save(project)
    work = _dir(pid) / "work"
    work.mkdir(parents=True, exist_ok=True)
    src = project["source"]
    opts = project["options"] = normalise_options(project["options"])  # older projects lack newer settings
    try:
        # 1) audio, then scene cuts in the background while the speech is transcribed
        audio: str | None = src.get("path") if src.get("has_audio", True) else None
        if src["kind"] == "url":
            ctx.progress(2, "Fetching the audio track only (no full video download)...")
            try:
                audio = str(youtube.download_audio(src["url"], work, lambda p, m: ctx.progress(2 + p * 0.2, m)))
            except youtube.YouTubeError as exc:
                if opts["mode"] != "action":
                    raise
                log.warning("No sound for this video: %s", exc)
        found: dict = {}

        def scan_scenes() -> None:
            try:
                if src["kind"] == "url":  # a tiny 240p stream is plenty for spotting cuts
                    scan = youtube.stream_urls(src["url"], "scan")
                    found["cuts"] = detect_scenes(scan["video"], duration=src["duration"], headers=scan.get("headers"))
                else:
                    found["cuts"] = detect_scenes(src["path"], duration=src["duration"])
            except Exception as exc:  # noqa: BLE001 - cuts only refine clip edges; never fail the analysis
                log.warning("Scene scan skipped: %s", exc)

        scanner = threading.Thread(target=scan_scenes, name=f"scenes-{pid}", daemon=True)
        if opts["mode"] != "action":  # that mode looks at every shot itself
            scanner.start()
        ctx.check_cancel()

        # 2) transcription, unless nothing is said
        result = {"words": [], "engine": "", "language": None}
        if audio and opts["mode"] != "action":
            ctx.progress(25, "Transcribing speech (finding scene cuts alongside)...")
            try:
                result = transcribe(audio, source_id(project), opts["language"], work,
                                    lambda p, m: ctx.progress(25 + p * 0.45, m))
            except NoSpeechError:
                if opts["mode"] == "talk":
                    raise
        ctx.progress(70, "Finishing the scene scan...")
        if scanner.ident:
            scanner.join()
        scenes = found.get("cuts", [])
        words = result["words"]
        if opts["mode"] != "talk" and action.is_wordless(words, src.get("duration") or 0):
            return _analyse_wordless(ctx, project, audio, scenes)
        lang = opts["language"] if opts["language"] != "auto" else result["language"]
        if lang not in ("en", "hi", "hinglish"):
            lang = "hi" if has_hindi_script(" ".join(w["w"] for w in words[:200])) else "en"
        (_dir(pid) / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        ctx.progress(71, "Listening for pauses and reactions...")
        pauses = reactions = None
        quiet: list = []
        try:
            loud = listen.loudness(audio)
            quiet = listen.quiet_places(loud)
            pauses, reactions = listen.gaps_after(words, loud, quiet)
        except Exception as exc:  # noqa: BLE001 - only refines the cuts; the word times still work
            log.warning("Sound check skipped: %s", exc)
        _save_quiet(pid, quiet)
        sentences = build_sentences(words, pauses=pauses, reactions=reactions)
        ctx.check_cancel()

        # 3) highlights
        clips, method = highlights.pick_clips(
            sentences, scenes, src.get("duration") or words[-1]["e"], min_len=opts["min_len"],
            max_len=opts["max_len"], max_clips=opts["max_clips"], language=lang, script=opts["script"],
            focus=opts["focus"], words=words, pauses=pauses, reactions=reactions, quiet=quiet,
            progress=lambda p, m: ctx.progress(72 + p * 0.26, m))
        for s in sentences:
            s.pop("_tok", None)  # scorer cache, not worth saving
        for c in clips:
            c.update(selected=True, captions={}, render=None)
        if resolve_script({"options": opts, "language": lang}) == "roman":
            romanise_titles(clips)  # titles from the offline picker come straight from the Devanagari transcript
        if src["kind"] == "url":  # keep the audio track: exports read it locally (steadier than YouTube)
            _keep_audio(pid, Path(audio))
        project.update(status="ready", scenes=scenes, sentences=sentences, clips=clips, language=lang,
                       engine=result["engine"], method=method, error=None,
                       analysed_with={k: opts[k] for k in sorted(optmod.ANALYSE_KEYS)})
        save(project)
        ctx.progress(100, f"Found {len(clips)} clips")
        return {"project_id": pid, "clips": len(clips)}
    except BaseException as exc:
        project = load(pid)
        project.update(status="error" if isinstance(exc, Exception) else "new",
                       error=str(exc) if isinstance(exc, Exception) else None)
        save(project)
        raise
    finally:
        for f in work.glob("source_audio.*"):
            f.unlink(missing_ok=True)


def _analyse_wordless(ctx: JobContext, project: dict, audio: str | None, scenes: list[float]) -> dict:
    """Nothing is said: watch the video and build clips from its best shots."""
    pid, src, opts = project["id"], project["source"], project["options"]
    video, headers, stills, still_headers = src.get("path"), None, src.get("path"), None
    if src["kind"] == "url":
        small, better = youtube.stream_urls(src["url"], "scan"), youtube.stream_urls(src["url"], "faces")
        video, headers, stills, still_headers = small["video"], small.get("headers"), better["video"], better.get("headers")
    ctx.progress(71, "Nobody is talking here. Watching the video instead...")
    frames = action.watch(video, src.get("duration") or 0, headers, lambda p: ctx.progress(71 + p * 0.12, None))
    if not len(frames):
        raise ProjectError("The picture could not be read, so no clips were found.")
    seen = action.look(frames)
    duration = src.get("duration") or len(frames) / action.FPS
    del frames
    loud = listen.loudness(audio) if audio else np.zeros(0, np.float32)
    ctx.check_cancel()
    shots = action.pieces(seen, loud, duration)
    by = ""
    if opts["ai_look"]:
        ctx.progress(84, "AI is looking at one still per shot...")
        by = action.ask_ai(shots, stills, still_headers, project["title"], opts["focus"],
                           lambda p: ctx.progress(84 + p * 0.1, None))
    ctx.check_cancel()
    clips = action.as_clips(action.pick_reels(shots, min_len=opts["min_len"], max_len=opts["max_len"],
                                              max_clips=opts["max_clips"], duration=duration), project["title"], by)
    if not clips:
        raise ProjectError("Nobody talks in this video and no lively shots were found. Try a shorter clip length.")
    lang = opts["language"] if opts["language"] != "auto" else "hi" if opts["script"] in ("roman", "devanagari") else "en"
    ctx.progress(95, "Writing titles...")
    action.name_clips(clips, project["title"], highlights._script_instruction(lang, opts["script"]))
    if resolve_script({"options": opts, "language": lang}) == "roman":
        romanise_titles(clips)
    for c in clips:
        c.update(selected=True, captions={}, render=None)
    (_dir(pid) / "words.json").write_text("[]", encoding="utf-8")
    _save_quiet(pid, [])
    if src["kind"] == "url" and audio:
        _keep_audio(pid, Path(audio))
    project.update(status="ready", scenes=scenes, sentences=[], clips=clips, language=lang, engine="", method=by or "action",
                   error=None, analysed_with={k: opts[k] for k in sorted(optmod.ANALYSE_KEYS)})
    save(project)
    ctx.progress(100, f"Found {len(clips)} clips")
    return {"project_id": pid, "clips": len(clips)}


def _keep_audio(pid: str, downloaded: Path) -> None:
    for f in _dir(pid).glob("audio.*"):
        f.unlink(missing_ok=True)
    if downloaded.is_file():
        downloaded.replace(_dir(pid) / f"audio{downloaded.suffix}")


def _local_audio(pid: str, url: str, ctx) -> str | None:
    """The project's saved audio track; fetched again (once) for projects analysed before it was kept."""
    found = sorted(_dir(pid).glob("audio.*"))
    if found:
        return str(found[0])
    work = _dir(pid) / "work"
    work.mkdir(parents=True, exist_ok=True)
    try:
        ctx.progress(8, "Fetching the audio track (once per video)...")
        _keep_audio(pid, youtube.download_audio(url, work))
    except youtube.YouTubeError as exc:
        log.warning("Audio download for export failed, streaming it instead: %s", exc)
        return None
    found = sorted(_dir(pid).glob("audio.*"))
    return str(found[0]) if found else None


# --------------------------------------------------------------------------- captions

def romanise_titles(clips: list[dict]) -> None:
    """Write clip titles and hooks in Roman Hinglish (one AI call for all of them)."""
    texts = [c.get(k) or "" for c in clips for k in ("title", "hook")]
    if any(has_hindi_script(t) for t in texts):
        conv = languages_ai.roman_texts(texts)
        for i, c in enumerate(clips):
            c["title"], c["hook"] = conv[2 * i][:150], conv[2 * i + 1][:150]


def resolve_script(project: dict, script: str | None = None) -> str:
    script = script or project["options"].get("script", "auto")
    if script != "auto":
        return script
    lang = project.get("language", "en")
    return {"hinglish": "roman", "hi": "devanagari"}.get(lang, "original")


def clip_words(clip: dict, words_all: list[dict]) -> list[dict]:
    """The words spoken in a clip, with clip-relative times. Word times are only accurate to a fraction of a second,
    so words after the chosen last one are left out even when they seem to start inside the clip."""
    a, b = clip["start"], clip["end"]
    until = min(b - 0.05, clip.get("keep_until") or b)
    return [{"w": w["w"], "s": round(max(0.0, w["s"] - a), 3), "e": round(min(b, w["e"]) - a, 3)}
            for w in words_all if w["e"] > a + 0.05 and w["s"] < until - 0.01]


def caption_lines(project: dict, clip: dict, script: str | None = None, words_all: list[dict] | None = None) -> list[dict]:
    """Caption lines [{s, e, text}] (clip-relative) for a script; generated once and cached on the clip."""
    script = resolve_script(project, script)
    cached = (clip.get("captions") or {}).get(script)
    if cached and not (is_rough(cached) and (in_urdu(cached) or languages_ai.llm.available())):
        return cached
    words_all = words_all if words_all is not None else load_words(project["id"])
    words = clip_words(clip, words_all)
    o = normalise_options(project["options"])
    rough = False
    if script == "roman":
        words, rough = languages_ai.roman_words(words)
    elif script != "english":  # Hindi captions: never mix in the Urdu letters Whisper sometimes writes
        words, rough = languages_ai.devanagari_words(words)
    if script == "english":
        groups = group_caption_lines(words, max_words=5, max_chars=34)
        texts = languages_ai.translate_lines(groups)
        if texts is None:
            raise ProjectError("English translation needs a Gemini key or an OpenAI-compatible model in Settings")
        lines = [{"s": g[0]["s"], "e": g[-1]["e"], "text": t, "translated": True} for g, t in zip(groups, texts) if g]
    else:
        lines = lines_for_editing(words, o["style"], o["words_per_line"])
    if rough:  # the AI was unavailable: letter-by-letter spelling, tried again with AI next time
        for ln in lines:
            ln["rough"] = True
    clip.setdefault("captions", {})[script] = lines
    return lines


def is_rough(lines: list[dict]) -> bool:
    """Captions worth making again: spelled by the offline rules (not the AI) or left in Urdu letters,
    and not edited by anyone yet."""
    return (any(ln.get("rough") for ln in lines) or in_urdu(lines)) and not any(ln.get("edited") for ln in lines)


def in_urdu(lines: list[dict]) -> bool:
    return any(has_urdu(ln.get("text", "")) for ln in lines)


def set_caption_lines(pid: str, clip_id: str, script: str, lines: list[dict]) -> list[dict]:
    with _lock:
        project = load(pid)
        clip = _find_clip(project, clip_id)
        script = resolve_script(project, script)
        clean = []
        for ln in lines:
            try:
                s, e = float(ln["s"]), float(ln["e"])
            except (KeyError, TypeError, ValueError):
                continue
            if e > s:
                item = {"s": round(s, 3), "e": round(e, 3), "text": str(ln.get("text", ""))[:200]}
                if ln.get("translated"):
                    item["translated"] = True
                if ln.get("edited") or str(ln.get("text", "")).split() != [w.get("w") for w in ln.get("words") or []
                                                                            if isinstance(w, dict)]:
                    item["edited"] = True
                elif ln.get("rough"):
                    item["rough"] = True
                if isinstance(ln.get("words"), list):
                    item["words"] = [{"w": str(w.get("w", "")), "s": float(w.get("s", s)), "e": float(w.get("e", e))}
                                     for w in ln["words"] if isinstance(w, dict)]
                clean.append(item)
        clip.setdefault("captions", {})[script] = clean
        save(project)
        return clean


# --------------------------------------------------------------------------- render

def _slug(text: str, n: int = 40) -> str:
    """ASCII file name part (Devanagari titles are transliterated so files share easily)."""
    text = transliterate_devanagari(text)
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return (text[:n] or "clip").rstrip("_")


def render_clip(ctx: JobContext, pid: str, clip_id: str, overrides: dict | None = None, preview: bool = False) -> dict:
    """Export a clip. `preview`: the same edit, fast and small (540p, small web stream, no cover), for checking
    timing and captions; it leaves the real export alone and saves the face framing for it."""
    project = load(pid)
    clip = _find_clip(project, clip_id)
    opts = normalise_options(dict(project["options"], **{k: v for k, v in (overrides or {}).items() if v is not None}))
    if preview:
        opts.update(resolution="540", quality="preview", loudnorm=False)
    src = project["source"]
    work = _dir(pid) / "work"
    work.mkdir(parents=True, exist_ok=True)
    parts = clip.get("parts")  # a wordless clip: several shots of the video, one after another
    clip_len = sum(b - a for a, b in parts) if parts else clip["end"] - clip["start"]

    ctx.progress(2, "Preparing captions...")
    script = resolve_script(project, opts["script"])
    hook = ""
    if opts["top_text"] != "off":
        if opts["top_source"] == "title":
            hook = clip.get("title") or ""
        else:
            hook = clip.get("hook") or clip.get("title") or ""
    if script == "roman" and has_hindi_script(hook):  # top text follows the caption script
        hook = languages_ai.roman_texts([hook])[0]
    ass = work / f"{clip_id}.ass"

    # Reels edit: which parts of the clip play, and in what order (cold open first, pauses cut out)
    a0 = clip["start"]
    src_words = [] if parts else clip_words(clip, load_words(pid))
    extras = {"cold": None, "keys": []}
    if src_words and (opts["cold_open"] or (opts["keyword_pop"] and opts["captions"])):
        extras = _clip_extras(pid, clip, src_words, project.get("sentences", []), ctx)
    silences, breaths = None, []
    if src_words and (opts["trim_silence"] != "off" or opts["tight_end"] or opts["cold_open"]):
        sound = _local_audio(pid, src["url"], ctx) if src["kind"] == "url" else src["path"]
        if sound:
            try:
                breaths = find_silences(sound, a0, clip_len, 0.1)  # short ones are enough to start a teaser in
                silences = [q for q in breaths if q[1] - q[0] >= 0.25]
            except MediaError as exc:
                log.warning("Pause detection skipped: %s", exc)
    segments = reels.keep_segments(src_words, clip_len, reels.GAPS[opts["trim_silence"]], opts["tight_end"], silences,
                                   keep_until=(clip.get("keep_until") or 0.0) - a0)
    cold = tuple(extras["cold"]) if opts["cold_open"] and extras.get("cold") else None
    if cold and silences is not None:
        cold = reels.snap_span(cold, breaths)
    timeline, out_len = reels.build_timeline(segments, cold)

    if opts["captions"] and not parts:
        lines = caption_lines(project, clip, script)
        with _lock:  # persist generated caption cache without clobbering concurrent edits
            fresh = load(pid)
            caps = _find_clip(fresh, clip_id).setdefault("captions", {})
            if not caps.get(script) or is_rough(caps[script]):
                caps[script] = lines
            save(fresh)
        translated = any(ln.get("translated") for ln in lines)
        word_lines = lines_from_edits(lines)
        words = [w for ln in word_lines for w in ln]
        if not translated and not any(ln.get("edited") for ln in lines):
            word_lines = None  # untouched captions: regroup with the current words-per-line setting
        line_texts = [ln["text"] for ln in lines if ln["text"].split()] if translated else None
        if opts["keyword_pop"] and not translated:
            words = reels.mark_keywords(words, extras.get("keys", []))
            if word_lines is not None:
                word_lines = [reels.mark_keywords(ln, extras.get("keys", [])) for ln in word_lines]
        words = reels.map_words(words, timeline)
        if word_lines is not None:
            word_lines, line_texts = reels.map_lines(word_lines, timeline, line_texts)
    else:
        words, word_lines, line_texts = [], [], None
    show = {"captions": bool(words), "hook_top": HOOK_TOP}

    def make_ass(pos_pct: float) -> None:
        build_ass(words, ass, clip_len=out_len, style=opts["style"],
                  hook=hook, hook_seconds=out_len if opts["top_text"] == "always" else opts["hook_seconds"],
                  line_texts=line_texts, lines=word_lines, size_pct=opts["caption_size"], pos_pct=pos_pct,
                  words_per_line=opts["words_per_line"], uppercase=opts["uppercase"], highlight=opts["highlight"],
                  show_captions=show["captions"], hook_top=show["hook_top"], hook_look=opts["top_look"],
                  keyword_colour=opts["keyword_colour"] if opts["keyword_pop"] else None)

    zoom_start, zoom_toggles = reels.zoom_plan(timeline, reels.map_words(src_words, timeline))
    edit = {"segments": segments, "cold": cold, "zoom": reels.ZOOMS[opts["punch_zoom"]], "zoom_start": zoom_start,
            "zoom_toggles": zoom_toggles, "bar": opts["highlight"] if opts["progress_bar"] else None,
            "music_volume": opts["music_volume"] / 100}
    if parts:  # zooming in would cut off the machine, and there are no words to time it to
        edit.update(parts=[tuple(p) for p in parts], zoom=0.0)
    music = _music_path(opts["music_file"])

    ctx.progress(8, "Joining the shots..." if parts else "Finding faces for 9:16 framing...")
    headers = None
    if src["kind"] == "url":
        urls = youtube.stream_urls(src["url"], "render")
        video_src, audio_src, headers = urls["video"], urls["audio"], urls.get("headers")
        audio_src = _local_audio(pid, src["url"], ctx) or audio_src
        w, h = urls["width"] or src.get("width", 0), urls["height"] or src.get("height", 0)
    else:
        video_src = src["path"]
        audio_src = src["path"] if src.get("has_audio", True) else None
        w, h = src["width"], src["height"]
    # Face tracking is the slow part; reuse it when only captions / output settings changed.
    check_subs = opts["layout"] == "auto" and opts["own_subs"] != "off" and not parts
    plan_key = [clip["start"], clip["end"], opts["layout"], opts["tracking"], w, h, "people"] + ([True] if check_subs else []) + ([parts] if parts else [])
    cached = clip.get("plan_cache") or {}
    if cached.get("key") == plan_key:
        plan = cached["plan"]
        ctx.progress(12, "Reusing face framing from the last export...")
    elif parts:  # keep the whole subject in view
        plan = reframe.plan(video_src, 0.0, clip_len, w, h, [], "center" if opts["layout"] == "center" else "blur")
    else:
        face_src, face_headers = _face_source(src, video_src, headers, w, h) if opts["layout"] in ("auto", "face") \
            else (video_src, headers)
        plan = reframe.plan(face_src, clip["start"], clip["end"], w, h, project.get("scenes", []), opts["layout"],
                            headers=face_headers, tracking=opts["tracking"], check_subtitles=check_subs)
    if src["kind"] != "url":
        plan = {**plan, "hdr": is_hdr(video_src)}
    ctx.check_cancel()
    own_subs = bool(plan.get("own_subs")) and check_subs
    if own_subs and opts["own_subs"] == "fit_off" and show["captions"]:
        show["captions"] = False  # the video already has subtitles: two sets of text look busy
    pos = opts["caption_pos"]
    if show["captions"] and plan.get("layout") == "fit" and w > h:
        pos = fit_caption_pos(pos, opts["caption_size"], w, h)  # keep off the picture (it may carry subtitles)
    top = hook_layout(hook)
    if top:
        above = 1920 * (1 - pos / 100) - 2 * opts["caption_size"] if show["captions"] else None  # room for two lines
        show["hook_top"] = hook_place(top["h"], plan.get("face_rows"), above, opts["top_pos"])
    make_ass(pos)

    out_dir = EXPORTS_DIR / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    index = next(i for i, c in enumerate(project["clips"]) if c["id"] == clip_id) + 1
    out = out_dir / f"{index:02d}_{_slug(clip.get('title') or 'clip')}_{clip_id}.mp4"
    render_plan = plan
    if preview:
        out = out_dir / f"preview_{clip_id}.mp4"
        if src["kind"] == "url":  # the small stream is much quicker to fetch and decode
            video_src, headers, render_plan = _other_stream(src, "faces", video_src, headers, w, h, plan)
        return _render_preview(ctx, pid, clip_id, span=(clip["start"], clip["end"]), video_src=video_src, audio_src=audio_src, plan=render_plan,
                               ass=ass, out=out, work=work, headers=headers, opts=opts, edit=edit, music=music,
                               out_len=out_len, plan_key=plan_key, full_plan=plan, own_subs=own_subs)
    cover = None
    if opts["cover"] == "designed":
        cover = _designed_cover(ctx, pid, clip_id, opts, script, src=src, video_src=video_src, headers=headers,
                                w=w, h=h, plan=plan, cold=cold, out_jpg=out.with_suffix(".jpg"))
    intro = cover if cover and opts["cover_intro"] else None
    if src["kind"] == "url" and plan.get("layout") == "crop":  # only part of the picture is used: start from a bigger one
        video_src, headers, render_plan = _other_stream(src, "sharp", video_src, headers, w, h, plan)
    render(video_src=video_src, audio_src=audio_src, start=clip["start"], end=clip["end"], plan=render_plan,
           ass_path=ass, out_path=out, workdir=work, headers=headers, loudnorm=opts["loudnorm"],
           resolution=opts["resolution"], quality=opts["quality"], edit=edit, music_file=music, intro_image=intro,
           progress=lambda p, m: ctx.progress(18 + p * 0.8, m))
    if opts["cover"] == "frame":
        cover = save_cover(out, out.with_suffix(".jpg"), at=min(1.2, out_len / 2))
    elif opts["cover"] == "off":
        out.with_suffix(".jpg").unlink(missing_ok=True)
    if cover and opts["cover_embed"]:
        ctx.progress(99, "Embedding the cover...")
        covers.embed_cover(out, cover)

    if opts["post_text"] and languages_ai.llm.available():
        ctx.progress(99, "Writing the post text...")
        try:
            write_post(pid, clip_id, out.with_suffix(".txt"), again=False)
        except ProjectError as exc:  # the video is what matters: never fail an export over this
            log.warning("Post text skipped: %s", exc)

    with _lock:
        project = load(pid)
        c = _find_clip(project, clip_id)
        c["plan_cache"] = {"key": plan_key, "plan": plan}
        old = (c.get("render") or {}).get("file")
        if old and old != out.name:  # renamed clip: don't leave the previous export lying around
            (out_dir / Path(old).name).unlink(missing_ok=True)
            for ext in (".jpg", ".txt"):
                (out_dir / Path(old).name).with_suffix(ext).unlink(missing_ok=True)
        c["render"] = {"file": out.name, "url": f"/exports/{pid}/{out.name}", "at": time.time(),
                       "layout": plan.get("layout"), "script": script if show["captions"] else "none",
                       "own_subs": own_subs,
                       "style": opts["style"], "resolution": opts["resolution"],
                       "size_mb": round(out.stat().st_size / 1048576, 2),
                       "seconds": round(out_len + (0.1 if intro else 0), 2),
                       "cold_open": bool(cold), "cuts": len(segments) - 1,
                       "cover": f"/exports/{pid}/{cover.name}" if cover else None}
        save(project)
    if opts["auto_facebook"]:
        # Only Pages that don't have this clip yet: a re-export is never posted twice.
        sent = (c.get("facebook") or {}).get("sent") or {}
        chosen = [p for p in opts["facebook_pages"].split("|") if p]
        if not chosen:
            _facebook_result(pid, clip_id, {}, "Tick at least one Page in this project's Settings")
        elif todo := [p for p in chosen if p not in sent]:
            ctx.progress(99, "Sending to Facebook...")
            try:
                send_to_facebook(pid, clip_id, todo)
            except ProjectError as exc:  # the export itself is fine: the reason is shown on the clip card
                log.warning("Not sent to Facebook: %s", exc)
                _facebook_result(pid, clip_id, {}, str(exc))
    ctx.progress(100, f"Exported {out.name}")
    return c["render"]


def fit_caption_pos(pos_pct: float, size_pct: float, w: int, h: int) -> float:
    """With "full frame + blur" the picture is a strip across the middle; move captions that would sit on it
    into the blurred area just below (height in % of the frame, measured from the bottom)."""
    picture = 1080 * h / w / 1920                    # picture height as a share of the 9:16 frame
    bottom = (1 - picture) / 2 * 100                 # where the picture starts, from the bottom
    text = 7.5 * size_pct / 100                      # one caption line incl. outline, in %
    if pos_pct >= bottom + picture * 100 or pos_pct + text <= bottom:
        return pos_pct                               # already clear of the picture
    return round(max(3.0, bottom - text - 1.5), 1)


def _other_stream(src: dict, quality: str, video_src: str, headers: dict | None, w: int, h: int, plan: dict):
    """(video, headers, plan) for the same web video at another size, with the framing scaled to it."""
    try:
        other = youtube.stream_urls(src["url"], quality)
    except youtube.YouTubeError as exc:
        log.info("Stream '%s' unavailable: %s", quality, exc)
        return video_src, headers, plan
    sw, sh = other.get("width") or 0, other.get("height") or 0
    if not (sw and sh and w and h and abs(sw / sh - w / h) < 0.05):
        return video_src, headers, plan
    return other["video"], other.get("headers"), scale_plan(plan, sw / w)


def scale_plan(plan: dict, k: float) -> dict:
    """A framing plan for the same video at another size (crop sizes and positions are in source pixels)."""
    if plan.get("layout") != "crop" or abs(k - 1) < 1e-6:
        return plan
    out = dict(plan)
    out["crop_w"] = max(2, int(round(plan["crop_w"] * k / 2)) * 2)
    out["crop_h"] = max(2, int(round(plan["crop_h"] * k / 2)) * 2)
    out["pieces"] = [(t0, t1, x0 * k, x1 * k) for t0, t1, x0, x1 in plan["pieces"]]
    return out


def _render_preview(ctx, pid: str, clip_id: str, *, span, video_src, audio_src, plan, ass, out, work, headers, opts,
                    edit, music, out_len, plan_key, full_plan, own_subs) -> dict:
    render(video_src=video_src, audio_src=audio_src, start=span[0], end=span[1], plan=plan, ass_path=ass, out_path=out, workdir=work,
           headers=headers, loudnorm=False, resolution="540", quality="preview", edit=edit, music_file=music,
           progress=lambda p, m: ctx.progress(18 + p * 0.8, m and m.replace("Rendering", "Quick preview")))
    with _lock:
        project = load(pid)
        c = _find_clip(project, clip_id)
        c["plan_cache"] = {"key": plan_key, "plan": full_plan}  # the real export reuses this framing
        c["preview"] = {"url": f"/exports/{pid}/{out.name}", "at": time.time(), "seconds": round(out_len, 2),
                        "layout": full_plan.get("layout"), "own_subs": own_subs,
                        "size_mb": round(out.stat().st_size / 1048576, 2)}
        save(project)
    ctx.progress(100, "Preview ready")
    return c["preview"]


def clip_ideas(pid: str, clip_id: str) -> dict:
    """Ask the AI for 3 hook lines and 3 cover titles; kept on the clip until asked again."""
    project = load(pid)
    clip = _find_clip(project, clip_id)
    from app import llm
    if not llm.available():
        raise ProjectError("Ideas need an AI key (Gemini or Groq) in Settings")
    script = resolve_script(project, project["options"].get("script"))
    try:
        got = covers.ideas(clip.get("title", ""), clip.get("hook", ""), about(clip),
                           project.get("language") or "", script)
    except llm.LLMError as exc:
        raise ProjectError(f"The AI couldn't write ideas right now: {exc}") from exc
    if script == "roman":
        for key in ("hooks", "covers"):
            if any(has_hindi_script(t) for t in got[key]):
                got[key] = languages_ai.roman_texts(got[key])
    if not got["hooks"] and not got["covers"]:
        raise ProjectError("The AI reply had no usable ideas. Try again.")
    with _lock:
        fresh = load(pid)
        c = _find_clip(fresh, clip_id)
        c["ideas"] = got
        save(fresh)
    return got


def write_post(pid: str, clip_id: str, file: Path | None = None, again: bool = True) -> dict:
    """YouTube title, caption and hashtags for a clip; kept on the clip, and next to its export as a text file.
    `again`: write a new version even if there is one."""
    from app import llm
    project = load(pid)
    clip = _find_clip(project, clip_id)
    post = None if again else clip.get("post")
    if not post:
        if not llm.available():
            raise ProjectError("Post text needs an AI key (Gemini or Groq) in Settings")
        script = resolve_script(project, project["options"].get("script"))
        try:
            post = posts.write_post(clip.get("title", ""), clip.get("hook", ""), about(clip), project.get("language") or "",
                                    script, project.get("title", ""))
        except llm.LLMError as exc:
            raise ProjectError(f"The AI couldn't write the post right now: {exc}") from exc
        if script == "roman" and any(has_hindi_script(post[k]) for k in ("youtube_title", "caption")):
            lines = [post["youtube_title"], *post["caption"].splitlines()]
            lines = languages_ai.roman_texts(lines)
            post["youtube_title"], post["caption"] = lines[0], "\n".join(lines[1:])
        with _lock:
            fresh = load(pid)
            _find_clip(fresh, clip_id)["post"] = post
            save(fresh)
    if file is None and (clip.get("render") or {}).get("file"):
        file = (EXPORTS_DIR / pid / Path(clip["render"]["file"]).name).with_suffix(".txt")
    if file is not None and file.parent.is_dir():
        file.write_text(posts.as_text(post), encoding="utf-8")
    return post


def send_to_facebook(pid: str, clip_id: str, pages: list[str], again: bool = False) -> dict:
    """Copy an exported clip and its caption into the folders of these Pages, which PostGenie watches.
    `again`: also send it to Pages that already have it. One Page failing doesn't stop the others."""
    pages = list(dict.fromkeys(pages))
    if not pages:
        raise ProjectError("Tick at least one Facebook Page")
    with _send_lock:  # two quick clicks must not post twice
        clip = _find_clip(load(pid), clip_id)
        had = (clip.get("facebook") or {}).get("sent") or {}
        if not again and any(p in had for p in pages):
            raise ProjectError("This clip was already sent to " + ", ".join(p for p in pages if p in had))
        if not clip.get("render"):
            raise ProjectError("Export the clip first")
        folder = load_settings()["facebook_folder"]
        if not folder:
            raise ProjectError("Choose the Facebook folder in ⚙ Settings first")
        video = EXPORTS_DIR / pid / Path(clip["render"]["file"]).name
        text = facebook.caption(clip.get("post"), clip.get("title") or "")
        done, failed = {}, []
        for page in pages:
            try:
                done[page] = {"file": facebook.send(video, folder, page, text).name, "at": time.time()}
            except facebook.SendError as exc:
                failed.append(f"{page}: {exc}")
        return _facebook_result(pid, clip_id, done, "; ".join(failed))


def _facebook_result(pid: str, clip_id: str, sent: dict, error: str) -> dict:
    """Remember on the clip which Pages have it, and what went wrong last time (if anything)."""
    with _lock:
        project = load(pid)
        clip = _find_clip(project, clip_id)
        clip["facebook"] = {"sent": {**((clip.get("facebook") or {}).get("sent") or {}), **sent}, "error": error}
        save(project)
        return clip["facebook"]


def _face_source(src: dict, video_src: str, headers: dict | None, w: int, h: int) -> tuple[str, dict | None]:
    """A 360p stream is plenty for finding faces and much lighter to decode than the export stream."""
    if src["kind"] == "url":
        try:
            other = youtube.stream_urls(src["url"], "faces")
            if other["width"] and other["height"] and abs(other["width"] / other["height"] - w / max(1, h)) < 0.05:
                return other["video"], other.get("headers")
        except youtube.YouTubeError as exc:
            log.info("Small stream for face tracking unavailable: %s", exc)
    return video_src, headers


def _designed_cover(ctx, pid: str, clip_id: str, opts: dict, script: str, *, src: dict, video_src: str,
                    headers: dict | None, w: int, h: int, plan: dict, cold, out_jpg: Path,
                    next_face: bool = False) -> Path | None:
    """Best face moment + bold cover title -> JPG. Face candidates and the AI title are cached on the clip."""
    project = load(pid)
    clip = _find_clip(project, clip_id)
    a0, b0 = clip["start"], clip["end"]
    key = [a0, b0, w, h]
    cache = clip.get("cover_cache") or {}
    parts = clip.get("parts")
    if parts:
        if next_face:
            cache["pick"] = cache.get("pick", 0) + 1
        cache = {"key": key, "cands": [], "pick": cache.get("pick", 0) % len(parts)}
    elif cache.get("key") != key:
        ctx.progress(13, "Finding the best face for the cover...")
        face_src, face_headers = _face_source(src, video_src, headers, w, h)
        try:
            cands = covers.candidates(face_src, a0, b0 - a0, w, h, face_headers, prefer=tuple(cold) if cold else None)
        except MediaError as exc:
            log.warning("Cover frame search failed: %s", exc)
            cands = []
        cache = {"key": key, "cands": cands, "pick": 0}
    elif next_face and cache.get("cands"):
        cache["pick"] = (cache.get("pick", 0) + 1) % len(cache["cands"])
    text = clip.get("cover_text")
    if text is None:  # first time: the AI writes it (an empty string means "no title")
        ctx.progress(15, "Writing the cover title...")
        got = covers.cover_title(clip.get("title", ""), clip.get("hook", ""), about(clip),
                                 project.get("language") or "", script)
        words = got["text"]
        if script == "roman" and has_hindi_script(words):
            words = languages_ai.roman_texts([words])[0]
        emph = got.get("emphasis", "")
        if emph and any(covers._bare(x) == covers._bare(emph) for x in words.split()):
            words = covers._mark(words, emph)
        text = words[:60]
    with _lock:
        fresh = load(pid)
        c = _find_clip(fresh, clip_id)
        c["cover_cache"], c["cover_text"] = cache, text
        save(fresh)
    cands = cache.get("cands") or []
    face = cands[cache.get("pick", 0) % len(cands)] if cands else None
    clip_t = face["t"] if face else (cold[0] + 0.4 if cold else min(1.2, (b0 - a0) / 2))
    if parts:  # the middle of a shot; the strongest one is first
        a, b = parts[cache["pick"]]
        clip_t = (a + b) / 2 - a0
    out_w, out_h = SIZES.get(str(opts["resolution"]), SIZES["1080"])
    ctx.progress(17, "Designing the cover...")
    return covers.make_cover(video_src=video_src, headers=headers, at=a0 + clip_t, face=face, src_w=w, src_h=h,
                             plan=plan, clip_t=clip_t, out_w=out_w, out_h=out_h, title=text, emphasis="",
                             colour=opts["highlight"], workdir=_dir(pid) / "work", out_path=out_jpg)


def new_cover(ctx, pid: str, clip_id: str, next_face: bool = False) -> dict:
    """Redo only the cover of an exported clip (another face, or new cover text) and re-embed it."""
    project = load(pid)
    clip = _find_clip(project, clip_id)
    r = clip.get("render")
    out = EXPORTS_DIR / pid / Path((r or {}).get("file", "")).name
    if not r or not out.is_file():
        raise ProjectError("Export the clip first")
    opts = normalise_options(project["options"])
    src = project["source"]
    if src["kind"] == "url":
        urls = youtube.stream_urls(src["url"], "render")
        video_src, headers = urls["video"], urls.get("headers")
        w, h = urls["width"] or src.get("width", 0), urls["height"] or src.get("height", 0)
    else:
        video_src, headers, w, h = src["path"], None, src["width"], src["height"]
    plan = (clip.get("plan_cache") or {}).get("plan") or {"layout": "fit"}
    cold = (clip.get("extras") or {}).get("cold") if opts["cold_open"] else None
    cover = _designed_cover(ctx, pid, clip_id, opts, resolve_script(project, opts["script"]), src=src,
                            video_src=video_src, headers=headers, w=w, h=h, plan=plan, cold=cold,
                            out_jpg=out.with_suffix(".jpg"), next_face=next_face)
    if not cover:
        raise ProjectError("Could not make the cover image")
    if opts["cover_embed"]:
        covers.embed_cover(out, cover)
    with _lock:
        fresh = load(pid)
        c = _find_clip(fresh, clip_id)
        c["render"].update({"cover": f"/exports/{pid}/{cover.name}", "at": time.time(),
                            "size_mb": round(out.stat().st_size / 1048576, 2)})
        save(fresh)
    ctx.progress(100, "Cover updated")
    return c["render"]


def _clip_extras(pid: str, clip: dict, words: list[dict], sentences: list[dict], ctx) -> dict:
    """Cold-open line + key words for a clip (AI, cached until the clip's timing changes)."""
    key = [clip["start"], clip["end"]]
    cached = clip.get("extras") or {}
    if cached.get("key") == key:
        return cached
    ctx.progress(5, "Picking the cold-open line and key words...")
    a0, b0 = clip["start"], clip["end"]
    rel = [{"s": s["s"] - a0, "e": s["e"] - a0, "text": s["text"]} for s in sentences if s["s"] >= a0 and s["e"] <= b0]
    extras = {**reels.pick_extras(words, b0 - a0, rel), "key": key}
    with _lock:
        fresh = load(pid)
        _find_clip(fresh, clip["id"])["extras"] = extras
        save(fresh)
    return extras


MUSIC_EXTENSIONS = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus", ".flac"}


def _music_path(raw: str) -> str | None:
    path = (raw or "").strip().strip('"').strip("'")
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() in MUSIC_EXTENSIONS and p.is_file():
        return str(p)
    log.warning("Background music skipped: %s is not an audio file on this PC", path)
    return None


# --------------------------------------------------------------------------- manual clips

def add_clip(pid: str, start: float, end: float, title: str = "") -> dict:
    """A clip the user marks by hand (any range of the video)."""
    with _lock:
        project = load(pid)
        if project.get("status") != "ready":
            raise ProjectError("Wait until the analysis has finished")
        dur = project["source"].get("duration") or 1e9
        start, end = max(0.0, float(start)), min(dur, float(end))
        if end - start < 1.0:
            raise ProjectError("A clip must be at least 1 second long")
        if end - start > 300:
            raise ProjectError("A clip can be at most 5 minutes long")
        words = [w for w in load_words(pid) if w["e"] > start and w["s"] < end]
        text = " ".join(w["w"] for w in words)
        clip = {"id": uuid.uuid4().hex[:8], "start": round(start, 2), "end": round(end, 2),
                "title": (title or highlights._auto_title(text) if text else title or "My clip")[:150],
                "hook": "", "score": 0, "reason": "Added by you", "source": "manual", "text": text,
                "selected": True, "captions": {}, "render": None}
        project["clips"].append(clip)
        save(project)
        return clip


def delete_clip(pid: str, clip_id: str) -> None:
    with _lock:
        project = load(pid)
        _find_clip(project, clip_id)
        project["clips"] = [c for c in project["clips"] if c["id"] != clip_id]
        save(project)
