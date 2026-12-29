"""Flamingo web server (FastAPI). Run: python -m app  (or run.bat)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import string
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import __version__, facebook, gpu, languages_ai, llm, options as optmod, projects
from app.config import (EXPORTS_DIR, SettingsError, FFMPEG, FONTS_DIR, VIDEO_EXTENSIONS, WEB_DIR, YUNET_MODEL, load_settings,
                        public_settings, save_settings)
from app.jobs import jobs
from app.media import MediaError, nvenc_available
from app.youtube import YouTubeError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
for _noisy in ("httpx", "huggingface_hub", "faster_whisper"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("flamingo")


@asynccontextmanager
async def lifespan(_: FastAPI):
    jobs.bind_loop(asyncio.get_running_loop())
    # Projects left "analyzing" by a crash or closed window can't be running any more.
    for p in projects.list_projects():
        if p["status"] == "analyzing":
            proj = projects.load(p["id"])
            proj.update(status="error", error="Analysis was interrupted (app closed). Press Find clips again.")
            projects.save(proj)
    log.info("Flamingo %s ready", __version__)
    yield


app = FastAPI(title="Flamingo", version=__version__, lifespan=lifespan)
# Local app: refuse requests addressed to any other host name (blocks DNS-rebinding from web pages).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])


class _FreshStatic(StaticFiles):
    """UI files: the browser re-checks them each load (a cheap ETag check), so updates show up at once."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", _FreshStatic(directory=WEB_DIR), name="static")
app.mount("/exports", StaticFiles(directory=EXPORTS_DIR), name="exports")


@app.exception_handler(projects.ProjectError)
@app.exception_handler(YouTubeError)
@app.exception_handler(MediaError)
@app.exception_handler(SettingsError)
async def _user_error(_: Request, exc: Exception):
    log.warning("Request refused: %s", exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


# --------------------------------------------------------------------------- status & settings

@app.get("/api/status")
async def status():
    s = load_settings()
    return {
        "version": __version__,
        "ffmpeg": bool(FFMPEG),
        "nvenc": await run_in_threadpool(nvenc_available),
        "gpu": await run_in_threadpool(gpu.gpu_name),
        "cuda_whisper": await run_in_threadpool(gpu.cuda_whisper_ok),
        "groq": bool(s.get("groq_api_key")),
        "ai": llm.available(),
        "face_model": YUNET_MODEL.is_file(),
        "hindi_font": any(FONTS_DIR.glob("NotoSansDevanagari*")),
        "jobs": jobs.active(),
    }


@app.get("/api/options")
async def options():
    return {"schema": optmod.OPTION_SCHEMA, "defaults": optmod.DEFAULTS, "length_presets": optmod.LENGTH_PRESETS,
            "reels_preset": {k: optmod.DEFAULTS[k] for k in optmod.REELS_KEYS}}


@app.get("/api/settings")
async def get_settings():
    return public_settings()


@app.post("/api/settings")
async def post_settings(payload: dict):
    save_settings(payload)
    return public_settings()


@app.get("/api/facebook/pages")
async def facebook_pages():
    folder = load_settings()["facebook_folder"]
    return {"folder": folder, "pages": await run_in_threadpool(facebook.pages, folder)}


@app.post("/api/settings/test")
async def test_settings():
    s = load_settings()
    out = await run_in_threadpool(llm.test_connection)
    if s.get("groq_api_key"):
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.get("https://api.groq.com/openai/v1/models",
                                     headers={"Authorization": f"Bearer {s['groq_api_key']}"})
            out["groq"] = "ok" if r.status_code == 200 else f"error: HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            out["groq"] = f"error: {exc}"
    else:
        out["groq"] = "not configured"
    return out


# --------------------------------------------------------------------------- file browser

class BrowseIn(BaseModel):
    path: str = ""


@app.post("/api/browse")
async def browse(body: BrowseIn):
    raw = body.path.strip().strip('"')
    if not raw:
        if sys.platform == "win32":
            drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
            home = Path.home()
            quick = [str(p) for p in (home / "Videos", home / "Downloads", home / "Desktop") if p.is_dir()]
            return {"path": "", "parent": None, "dirs": quick + drives, "videos": [], "absolute": True}
        raw = str(Path.home())
    p = Path(raw)
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise HTTPException(400, "Folder not found")
    dirs, videos = [], []
    try:
        for item in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if item.name.startswith(("$", ".")):
                continue
            try:
                if item.is_dir():
                    dirs.append(item.name)
                elif item.suffix.lower() in VIDEO_EXTENSIONS:
                    videos.append({"name": item.name, "size_mb": round(item.stat().st_size / 1048576, 1)})
            except OSError:
                continue
    except PermissionError:
        raise HTTPException(403, "Permission denied")
    parent = str(p.parent) if p.parent != p else ""
    return {"path": str(p), "parent": parent, "dirs": dirs, "videos": videos, "absolute": False}


# --------------------------------------------------------------------------- projects

class CreateIn(BaseModel):
    source: str
    options: dict = {}


@app.get("/api/projects")
async def list_projects():
    return await run_in_threadpool(projects.list_projects)


def _submit_render(pid: str, clip: dict):
    return jobs.submit("render", f"Rendering “{(clip.get('title') or 'clip')[:50]}”",
                       lambda ctx: projects.render_clip(ctx, pid, clip["id"]), project_id=pid)


def _analyse_new(ctx, pid: str) -> dict:
    """First analysis of a video; its clips are then exported too if the project asks for that. Re-analysing never
    does this: it finds new clips, and with automatic posting similar ones would go out a second time."""
    result = projects.analyse(ctx, pid)
    project = projects.load(pid)
    if projects.normalise_options(project["options"])["auto_export"]:
        for clip in project["clips"]:
            _submit_render(pid, clip)
    return result


@app.post("/api/projects")
async def create_project(body: CreateIn):
    project = await run_in_threadpool(projects.create, body.source, body.options)
    job = jobs.submit("analyze", f"Analysing {project['title'][:60]}",
                      lambda ctx: _analyse_new(ctx, project["id"]), project_id=project["id"])
    return {"project": project, "job": job.public()}


@app.get("/api/projects/{pid}")
async def get_project(pid: str):
    p = await run_in_threadpool(projects.load, pid)
    p.pop("sentences", None)
    p["options"] = projects.normalise_options(p.get("options"))
    for c in p.get("clips", []):
        c.pop("captions", None)
        c.pop("plan_cache", None)
        c.pop("cover_cache", None)
    return p


@app.delete("/api/projects/{pid}")
async def delete_project(pid: str):
    if any(j["project_id"] == pid for j in jobs.active()):
        raise HTTPException(409, "This project has a running job; cancel it first")
    await run_in_threadpool(projects.delete, pid)
    return {"ok": True}


@app.post("/api/projects/{pid}/analyze")
async def reanalyse(pid: str, body: dict):
    project = await run_in_threadpool(projects.load, pid)
    project["options"] = projects.normalise_options({**project["options"], **(body.get("options") or {})})
    projects.save(project)
    job = jobs.submit("analyze", f"Analysing {project['title'][:60]}",
                      lambda ctx: projects.analyse(ctx, pid), project_id=pid)
    return {"job": job.public()}


@app.patch("/api/projects/{pid}/options")
async def set_options(pid: str, body: dict):
    project = await run_in_threadpool(projects.load, pid)
    project["options"] = projects.normalise_options({**project["options"], **body})
    projects.save(project)
    return project["options"]


@app.patch("/api/projects/{pid}/clips/{cid}")
async def patch_clip(pid: str, cid: str, body: dict):
    clip = await run_in_threadpool(projects.update_clip, pid, cid, body)
    return {k: v for k, v in clip.items() if k not in ("captions", "plan_cache", "cover_cache")}


@app.get("/api/projects/{pid}/clips/{cid}/words")
async def clip_words(pid: str, cid: str):
    """Words in and around a clip, to set its first and last word by clicking."""
    return {"words": await run_in_threadpool(projects.words_around, pid, cid)}


class NewClipIn(BaseModel):
    start: float
    end: float
    title: str = ""


@app.post("/api/projects/{pid}/clips")
async def add_clip(pid: str, body: NewClipIn):
    clip = await run_in_threadpool(projects.add_clip, pid, body.start, body.end, body.title)
    return {k: v for k, v in clip.items() if k not in ("captions", "plan_cache", "cover_cache")}


@app.delete("/api/projects/{pid}/clips/{cid}")
async def delete_clip(pid: str, cid: str):
    if any(j["project_id"] == pid and j["kind"] == "render" for j in jobs.active()):
        raise HTTPException(409, "Wait for the running export to finish")
    await run_in_threadpool(projects.delete_clip, pid, cid)
    return {"ok": True}


@app.get("/api/projects/{pid}/clips/{cid}/captions")
async def get_captions(pid: str, cid: str, script: str = "auto"):
    def work():
        project = projects.load(pid)
        clip = projects._find_clip(project, cid)
        resolved = projects.resolve_script(project, script)
        lines = projects.caption_lines(project, clip, resolved)
        projects.set_caption_lines(pid, cid, resolved, lines)
        return {"script": resolved, "lines": lines}
    return await run_in_threadpool(work)


@app.put("/api/projects/{pid}/clips/{cid}/captions")
async def put_captions(pid: str, cid: str, body: dict):
    lines = await run_in_threadpool(projects.set_caption_lines, pid, cid, body.get("script", "auto"),
                                    body.get("lines") or [])
    return {"lines": lines}


@app.post("/api/projects/{pid}/clips/{cid}/captions/check")
async def check_captions(pid: str, cid: str, body: dict):
    """AI proofreading: which words in these caption lines look misheard (nothing is changed)."""
    texts = [str(t)[:200] for t in (body.get("lines") or [])[:400]]

    def work():
        project = projects.load(pid)
        about = f"{project.get('title', '')} / {projects._find_clip(project, cid).get('title', '')}"
        if not llm.available():
            raise projects.ProjectError("Checking words needs an AI key (Gemini or Groq) in Settings")
        try:
            return {"fixes": languages_ai.check_captions(texts, about) if any(texts) else []}
        except llm.LLMError as exc:
            raise projects.ProjectError(f"The AI couldn't check the captions right now: {exc}") from exc
    return await run_in_threadpool(work)


@app.post("/api/projects/{pid}/render")
async def render_clips(pid: str, body: dict):
    project = await run_in_threadpool(projects.load, pid)
    ids = body.get("clip_ids") or [c["id"] for c in project["clips"] if c.get("selected", True)]
    if not ids:
        raise HTTPException(400, "Select at least one clip")
    overrides = body.get("options") or {}
    if overrides:
        project["options"] = projects.normalise_options({**project["options"], **overrides})
        projects.save(project)
    out = []
    for cid in ids:
        out.append(_submit_render(pid, projects._find_clip(project, cid)).public())
    return {"jobs": out}


@app.post("/api/projects/{pid}/clips/{cid}/cover")
async def redo_cover(pid: str, cid: str, body: dict):
    """Redo an exported clip's cover: `next` picks the next-best face, otherwise the cover text is re-applied."""
    project = await run_in_threadpool(projects.load, pid)
    clip = projects._find_clip(project, cid)
    if not clip.get("render"):
        raise HTTPException(400, "Export the clip first")
    job = jobs.submit("render", f"Cover for “{(clip.get('title') or 'clip')[:50]}”",
                      lambda ctx: projects.new_cover(ctx, pid, cid, bool(body.get("next"))), project_id=pid)
    return {"job": job.public()}


@app.post("/api/projects/{pid}/clips/{cid}/ideas")
async def clip_ideas(pid: str, cid: str):
    """3 hook lines and 3 cover titles from the AI, to pick from on the clip card."""
    return await run_in_threadpool(projects.clip_ideas, pid, cid)


@app.post("/api/projects/{pid}/clips/{cid}/post")
async def write_post(pid: str, cid: str):
    """YouTube title, caption and hashtags for this clip (written again each time it is asked)."""
    return await run_in_threadpool(projects.write_post, pid, cid)


class SendIn(BaseModel):
    pages: list[str]
    again: bool = False


@app.post("/api/projects/{pid}/clips/{cid}/facebook")
async def send_to_facebook(pid: str, cid: str, body: SendIn):
    """Hand an exported clip to Page folders PostGenie watches; `again` allows Pages that already have it."""
    if any(j["project_id"] == pid and j["kind"] == "render" for j in jobs.active()):
        raise HTTPException(409, "Wait for the running export to finish")
    return await run_in_threadpool(projects.send_to_facebook, pid, cid, body.pages, body.again)


@app.post("/api/projects/{pid}/clips/{cid}/preview")
async def preview_clip(pid: str, cid: str):
    """Quick 540p render of the final cut (same edit, captions and framing) to check before exporting."""
    project = await run_in_threadpool(projects.load, pid)
    clip = projects._find_clip(project, cid)
    job = jobs.submit("render", f"Preview of “{(clip.get('title') or 'clip')[:50]}”",
                      lambda ctx: projects.render_clip(ctx, pid, cid, preview=True), project_id=pid)
    return {"job": job.public()}


@app.get("/api/projects/{pid}/media")
async def source_media(pid: str):
    project = await run_in_threadpool(projects.load, pid)
    src = project["source"]
    if src["kind"] != "file" or not Path(src["path"]).is_file():
        raise HTTPException(404, "No local media for this project")
    return FileResponse(src["path"])


@app.post("/api/projects/{pid}/open-folder")
async def open_folder(pid: str):
    projects.load(pid)
    folder = EXPORTS_DIR / pid
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(folder)  # noqa: S606 - opens Explorer on the user's own export folder
    return {"path": str(folder)}


# --------------------------------------------------------------------------- jobs

@app.get("/api/jobs")
async def list_jobs():
    return jobs.active()


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    return {"ok": jobs.cancel(job_id)}


@app.get("/api/events")
async def events(request: Request):
    q = jobs.subscribe()

    async def stream():
        try:
            for j in jobs.active():
                yield f"data: {json.dumps(j, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            jobs.unsubscribe(q)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
