from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_index_and_status():
    r = client.get("/")
    assert r.status_code == 200 and "Flamingo" in r.text
    s = client.get("/api/status").json()
    for key in ("ffmpeg", "nvenc", "groq", "ai", "face_model", "jobs"):
        assert key in s


def test_options_cover_languages_and_scripts():
    specs = {s["key"]: s for s in client.get("/api/options").json()["schema"]}
    assert set(specs["language"]["options"]) == {"auto", "en", "hi", "hinglish"}
    assert {"devanagari", "roman", "english"} <= set(specs["script"]["options"])


def test_settings_masks_secrets_and_keeps_them():
    client.post("/api/settings", json={"gemini_api_key": "secret-123", "gemini_model": "gemini-flash-latest"})
    s = client.get("/api/settings").json()
    assert s["gemini_api_key"] == "••••••••"
    # sending the mask back must not overwrite the stored key
    client.post("/api/settings", json={"gemini_api_key": "••••••••"})
    from app.config import load_settings
    assert load_settings()["gemini_api_key"] == "secret-123"
    client.post("/api/settings", json={"gemini_api_key": ""})


def test_bad_sources_are_rejected():
    r = client.post("/api/projects", json={"source": "Z:\\nope\\missing.mp4"})
    assert r.status_code == 400 and "not found" in r.json()["detail"].lower()
    r = client.post("/api/projects", json={"source": ""})
    assert r.status_code == 400


def test_foreign_host_header_is_refused():
    r = client.get("/api/status", headers={"host": "evil.example.com"})
    assert r.status_code == 400


def test_browse_lists_roots():
    d = client.post("/api/browse", json={"path": ""}).json()
    assert d["dirs"]


def test_settings_reject_links_and_bad_groq_keys():
    r = client.post("/api/settings", json={"groq_api_key": "https://console.groq.com/keys"})
    assert r.status_code == 400 and "link" in r.json()["detail"]
    r = client.post("/api/settings", json={"groq_api_key": "not-a-groq-key"})
    assert r.status_code == 400 and "gsk_" in r.json()["detail"]
    from app.config import load_settings
    assert load_settings()["groq_api_key"] == ""


def _fake_project():
    import json
    from app import projects
    pid = "abcdef0123"
    projects.save({"id": pid, "title": "Fake", "created": 0, "status": "ready", "error": None,
                   "source": {"kind": "file", "path": "x.mp4", "duration": 120, "width": 1920, "height": 1080},
                   "options": projects.normalise_options({}), "clips": [], "scenes": [], "sentences": []})
    words = [{"w": f"word{i}", "s": i * 0.5, "e": i * 0.5 + 0.4} for i in range(240)]
    (projects._dir(pid) / "words.json").write_text(json.dumps(words), encoding="utf-8")
    return pid


def test_add_and_delete_clip_and_options():
    pid = _fake_project()
    r = client.post(f"/api/projects/{pid}/clips", json={"start": 10, "end": 25.5})
    assert r.status_code == 200, r.text
    clip = r.json()
    assert clip["source"] == "manual" and clip["text"].startswith("word20") and clip["end"] == 25.5
    assert client.post(f"/api/projects/{pid}/clips", json={"start": 10, "end": 10.2}).status_code == 400
    o = client.patch(f"/api/projects/{pid}/options", json={"min_len": 20, "max_len": 45, "caption_size": 130,
                                                             "resolution": "720", "focus": "best bits"}).json()
    assert (o["min_len"], o["max_len"], o["caption_size"], o["resolution"]) == (20, 45, 130, "720")
    p = client.get(f"/api/projects/{pid}").json()
    assert len(p["clips"]) == 1 and "plan_cache" not in p["clips"][0]
    assert client.delete(f"/api/projects/{pid}/clips/{clip['id']}").status_code == 200
    assert client.get(f"/api/projects/{pid}").json()["clips"] == []
    client.delete(f"/api/projects/{pid}")


def test_options_endpoint_serves_schema():
    o = client.get("/api/options").json()
    keys = {s["key"] for s in o["schema"]}
    assert {"min_len", "max_len", "caption_size", "caption_pos", "highlight", "tracking", "quality"} <= keys
    assert set(o["defaults"]) == keys


def test_ui_files_are_revalidated():
    r = client.get("/static/app.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"


def _exported_clip(pid, post=None):
    from app import projects
    from app.config import EXPORTS_DIR
    (EXPORTS_DIR / pid).mkdir(parents=True, exist_ok=True)
    (EXPORTS_DIR / pid / "01_T_c1.mp4").write_bytes(b"video")
    project = projects.load(pid)
    project["clips"] = [{"id": "c1", "start": 0, "end": 20, "title": "My title", "hook": "", "text": "x", "post": post,
                         "render": {"file": "01_T_c1.mp4"}}]
    projects.save(project)


def test_send_clip_to_several_facebook_pages(tmp_path):
    pid = _fake_project()
    _exported_clip(pid, {"youtube_title": "Y", "caption": "Line one\nकैसा लगा?", "hashtags": ["#a", "#b"]})
    url = f"/api/projects/{pid}/clips/c1/facebook"
    r = client.post(url, json={"pages": ["Farm"]})
    assert r.status_code == 400 and "Settings" in r.json()["detail"]
    assert client.post("/api/settings", json={"facebook_folder": str(tmp_path / "missing")}).status_code == 400
    root = tmp_path / "root"
    for name in ("Farm", "Dance", "_Old", "Memes"):
        (root / name).mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    assert client.post("/api/settings", json={"facebook_folder": str(root)}).status_code == 200
    try:
        assert client.get("/api/facebook/pages").json()["pages"] == ["Dance", "Farm", "Memes"]
        assert client.post(url, json={"pages": []}).status_code == 400
        got = client.post(url, json={"pages": ["Farm", "../outside", "Dance", "Farm"]}).json()
        assert set(got["sent"]) == {"Farm", "Dance"} and "../outside" in got["error"]  # one bad Page doesn't stop the rest
        assert list((tmp_path / "outside").iterdir()) == [] and list((root / "Memes").iterdir()) == []
        for name in ("Farm", "Dance"):
            assert (root / name / "01_T_c1.mp4").read_bytes() == b"video"
            assert (root / name / "01_T_c1.txt").read_text(encoding="utf-8") == "Line one\nकैसा लगा?\n\n#a #b"
        r = client.post(url, json={"pages": ["Farm", "Memes"]})        # never twice by accident
        assert r.status_code == 400 and "Farm" in r.json()["detail"] and list((root / "Memes").iterdir()) == []
        got = client.post(url, json={"pages": ["Farm"], "again": True}).json()
        assert got["sent"]["Farm"]["file"] == "01_T_c1_2.mp4" and "Dance" in got["sent"] and got["error"] == ""
    finally:
        client.post("/api/settings", json={"facebook_folder": ""})
        client.delete(f"/api/projects/{pid}")


def test_facebook_copy_failure_leaves_nothing_behind(tmp_path, monkeypatch):
    import pytest
    from app import facebook
    assert facebook.caption(None, " My title ") == "My title"
    video, page = tmp_path / "a.mp4", tmp_path / "root" / "page"
    video.write_bytes(b"video")
    page.mkdir(parents=True)

    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(facebook.shutil, "copyfile", full)
    with pytest.raises(facebook.SendError, match="No space"):
        facebook.send(video, str(page.parent), "page", "text")
    assert list(page.iterdir()) == []


def _wait_for_jobs(seconds=20):
    import time
    from app.jobs import jobs
    end = time.time() + seconds
    while jobs.active() and time.time() < end:
        time.sleep(0.05)
    assert not jobs.active()


def test_each_new_video_goes_to_its_own_pages(tmp_path, monkeypatch):
    from app import projects
    from app.config import EXPORTS_DIR
    for name in ("Farm", "Dance", "Memes"):
        (tmp_path / "root" / name).mkdir(parents=True)
    client.post("/api/settings", json={"facebook_folder": str(tmp_path / "root")})
    made = []

    def create(source, options):
        pid = f"{len(made) + 1:010x}"
        made.append(pid)
        return projects.save({"id": pid, "title": source, "created": 0, "status": "new", "error": None, "clips": [], "scenes": [],
                              "source": {"kind": "file", "path": source, "duration": 60}, "options": projects.normalise_options(options)})

    def analyse(ctx, pid):
        p = projects.load(pid)
        p.update(status="ready", clips=[{"id": f"{p['title']}{i}", "start": 0, "end": 20, "title": p["title"]} for i in (1, 2)])
        projects.save(p)
        return {}

    def render(ctx, pid, cid, **_):  # stands in for the slow export; the sending itself is the real code
        (EXPORTS_DIR / pid).mkdir(parents=True, exist_ok=True)
        (EXPORTS_DIR / pid / f"{cid}.mp4").write_bytes(cid.encode())
        p = projects.load(pid)
        projects._find_clip(p, cid)["render"] = {"file": f"{cid}.mp4"}
        projects.save(p)
        if p["options"]["auto_facebook"]:
            projects.send_to_facebook(pid, cid, p["options"]["facebook_pages"].split("|"))
    for name, fn in (("create", create), ("analyse", analyse), ("render_clip", render)):
        monkeypatch.setattr(projects, name, fn)
    videos = lambda page: sorted(f.name for f in (tmp_path / "root" / page).glob("*.mp4"))
    try:
        auto = {"auto_export": True, "auto_facebook": True}
        for source, options in (("tractor", {**auto, "facebook_pages": "Farm"}), ("salsa", {**auto, "facebook_pages": "Dance|Memes"}),
                                ("draft", {"facebook_pages": "Farm"})):
            assert client.post("/api/projects", json={"source": source, "options": options}).status_code == 200
        _wait_for_jobs()
        assert videos("Farm") == ["tractor1.mp4", "tractor2.mp4"]      # "draft" waits: nothing automatic was turned on
        assert videos("Dance") == videos("Memes") == ["salsa1.mp4", "salsa2.mp4"]
        assert {p["title"]: p["pages"] for p in client.get("/api/projects").json() if p["id"] in made}["salsa"] == "Dance|Memes"
        client.post(f"/api/projects/{made[0]}/analyze", json={})       # finding clips again must not post again
        _wait_for_jobs()
        assert videos("Farm") == ["tractor1.mp4", "tractor2.mp4"]
    finally:
        client.post("/api/settings", json={"facebook_folder": ""})
        for pid in made:
            client.delete(f"/api/projects/{pid}")
