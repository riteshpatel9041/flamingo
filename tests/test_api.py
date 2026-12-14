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
    o = client.get("/api/options").json()
    assert set(o["languages"]) == {"auto", "en", "hi", "hinglish"}
    assert {"devanagari", "roman", "english"} <= set(o["scripts"])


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
