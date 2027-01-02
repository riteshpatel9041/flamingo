import json
import re
import subprocess
import numpy as np
import pytest
from pathlib import Path

from app import highlights, llm
from app.captions import build_ass, lines_for_editing, lines_from_edits
from app.language import (build_sentences, group_caption_lines, has_devanagari, merge_punctuation,
                          transliterate_devanagari)
from app.reframe import crop_x_expr
from app.render import render, video_filter


def W(text, s, e):
    return {"w": text, "s": s, "e": e}


def test_merge_punctuation_aligns_tokens():
    words = [W("hello", 0, .4), W("world", .5, .9), W("how", 1.0, 1.2), W("are", 1.2, 1.4), W("you", 1.4, 1.6)]
    segs = [{"s": 0, "e": .95, "text": "Hello, world."}, {"s": 1.0, "e": 1.7, "text": "How are you?"}]
    out = merge_punctuation(words, segs)
    assert [w["w"] for w in out] == ["Hello,", "world.", "How", "are", "you?"]


def test_sentences_split_on_punctuation_pause_and_hindi_danda():
    words = [W("नमस्ते", 0, .5), W("दोस्तों।", .5, 1), W("आज", 1.1, 1.3), W("बात", 1.3, 1.6),
             W("next", 3.0, 3.3), W("part", 3.3, 3.6)]
    sents = build_sentences(words)
    assert [s["text"] for s in sents] == ["नमस्ते दोस्तों।", "आज बात", "next part"]
    assert sents[1]["w0"] == 2 and sents[1]["w1"] == 4


def test_transliteration_common_words():
    out = transliterate_devanagari("आज हम बात करेंगे")
    assert out.split()[0] == "aaj"
    assert out.split()[1] == "ham"
    assert out.split()[2] == "baat"
    assert not has_devanagari(transliterate_devanagari("क्या आप जानते हैं?"))
    assert transliterate_devanagari("hello") == "hello"


def test_caption_lines_are_short():
    words = [W(f"w{i}", i * .3, i * .3 + .25) for i in range(20)]
    lines = group_caption_lines(words, max_words=3, max_chars=18)
    assert all(1 <= len(l) <= 4 for l in lines)
    assert sum(len(l) for l in lines) == 20


def test_edit_roundtrip_keeps_exact_timings_when_unchanged():
    words = [W("one", 0, .3), W("two", .3, .6), W("three", .7, 1.0)]
    lines = lines_for_editing(words, "karaoke")
    again = lines_from_edits(lines)
    assert [w for l in again for w in l] == words
    lines[0]["text"] = "uno dos"
    edited = lines_from_edits(lines)
    assert [w["w"] for w in edited[0]] == ["uno", "dos"]


def test_ass_has_highlight_hook_and_devanagari_font(tmp_path: Path):
    words = [W("नमस्ते", 0, .5), W("दोस्तों", .5, 1.0), W("आज", 1.1, 1.3)]
    out = build_ass(words, tmp_path / "a.ass", clip_len=3, style="karaoke", hook="बड़ा राज़")
    text = out.read_text(encoding="utf-8")
    assert "Dialogue:" in text and "\\c&H0000E5FF&" in text
    assert "Nirmala UI" in text or "Noto Sans Devanagari" in text
    assert ",Hook,," in text


def test_heuristic_picks_non_overlapping_clips():
    sents = []
    t = 0.0
    for i in range(60):
        txt = "Why is this the biggest mistake?" if i % 10 == 0 else "This is a normal sentence about things."
        sents.append({"i": i, "s": t, "e": t + 4.5, "text": txt, "w0": 0, "w1": 0})
        t += 5
    clips, method = highlights.pick_clips(sents, [], t, min_len=15, max_len=35, max_clips=4)
    assert method == "heuristic" and len(clips) == 4
    spans = sorted((c["start"], c["end"]) for c in clips)
    assert all(a[1] <= b[0] + 0.01 for a, b in zip(spans, spans[1:]))
    assert all(15 <= c["end"] - c["start"] <= 36 for c in clips)


def test_short_video_still_gets_a_clip():
    sents = [{"i": 0, "s": 0, "e": 4, "text": "Hello there.", "w0": 0, "w1": 2}]
    clips, _ = highlights.pick_clips(sents, [], 5, min_len=30, max_len=60, max_clips=3)
    assert len(clips) == 1


def test_crop_expression_and_filters():
    expr = crop_x_expr([(0, 2, 100, 100), (2, 4, 100, 300), (4, 6, 500, 500)])
    assert expr.startswith("if(lt(t,2.000),100.0,") and "500.0" in expr
    vf = video_filter({"layout": "crop", "crop_w": 608, "crop_h": 1080, "pieces": [(0, 5, 10, 10)]}, "c.ass")
    assert "crop=w=608" in vf and "ass=c.ass:fontsdir=fonts" in vf and vf.endswith("[v]")
    assert "boxblur" in video_filter({"layout": "fit"}, None)


def test_parse_json_tolerates_fences_and_think():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('<think>hmm</think> sure: {"clips": []} ok') == {"clips": []}


def test_neighbouring_clips_never_overlap():
    from app import highlights
    # back-to-back sentences with tiny gaps
    sents, t = [], 0.0
    for i in range(40):
        sents.append({"i": i, "s": t, "e": t + 4.0, "text": f"why is this the biggest secret number {i}?", "w0": 0, "w1": 0})
        t += 4.05
    clips, _ = highlights.pick_clips(sents, [], t, min_len=15, max_len=35, max_clips=6, language="en", script="auto")
    spans = sorted((c["start"], c["end"]) for c in clips)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))


def test_options_normalise_clamps_and_migrates():
    from app import options
    o = options.normalise({"length": "long", "max_clips": 999, "caption_size": "abc", "highlight": "red",
                           "style": "neon", "focus": "  funny   bits ", "hook": "false", "junk": 1})
    assert (o["min_len"], o["max_len"]) == (55, 90)
    assert o["max_clips"] == 30 and o["caption_size"] == 115 and o["top_text"] == "off"
    assert o["highlight"] == "#33ff66" and o["style"] == "neon" and o["focus"] == "funny bits"
    assert "junk" not in o and set(o) == set(options.DEFAULTS)
    o = options.normalise({"min_len": 70, "max_len": 20})
    assert o["min_len"] < o["max_len"] and o["max_len"] - o["min_len"] >= 5
    assert options.ass_colour("#ffe500") == "&H0000E5FF"


def test_caption_options_change_the_ass(tmp_path):
    words = [{"w": w, "s": i * 0.4, "e": i * 0.4 + 0.35} for i, w in enumerate("one two three four five six".split())]
    out = build_ass(words, tmp_path / "a.ass", clip_len=3, style="karaoke", size_pct=150, pos_pct=50,
                    words_per_line=2, uppercase="off", highlight="#ff0000", hook="Hi", hook_seconds=5)
    text = out.read_text(encoding="utf-8")
    assert ",120,&H00FFFFFF" in text          # 80 * 150%
    assert ",70,70,960,1" in text             # 50% of 1920
    assert "&H000000FF&" in text and "ONE" not in text
    assert "0:00:05.00,Hook" in text or "0:00:03.00,Hook" in text
    dialogues = [l for l in text.splitlines() if l.startswith("Dialogue: 0")]
    assert all(len(l.split(",,")[-1].replace("{", " ").split()) for l in dialogues)
    none = build_ass(words, tmp_path / "b.ass", clip_len=3, show_captions=False, hook="")
    assert "Dialogue" not in none.read_text(encoding="utf-8")


def test_focus_text_steers_the_offline_picker():
    sents, t = [], 0.0
    for i in range(60):
        txt = "We talked about cricket and the final match today." if 30 <= i < 36 else "This is a normal sentence about things."
        sents.append({"i": i, "s": t, "e": t + 4.5, "text": txt, "w0": 0, "w1": 0})
        t += 5
    clips, _ = highlights.pick_clips(sents, [], t, min_len=15, max_len=35, max_clips=1, focus="cricket match")
    assert 140 <= clips[0]["start"] <= 185


def test_output_size_in_filter():
    vf = video_filter({"layout": "fit"}, None, 720, 1280)
    assert "scale=720:1280" in vf and "1080" not in vf


def test_web_inputs_are_read_in_chunks_local_files_are_not():
    from app.media import input_args
    assert input_args(r"C:\videos\a.mp4", {"User-Agent": "x"}) == []
    web = input_args("https://example.com/v", {"User-Agent": "x"})
    assert "-headers" in web and "-reconnect" in web
    if "-request_size" in web:  # FFmpeg 8+: bounded ranges dodge YouTube's throttling
        assert web[web.index("-request_size") + 1] == str(4 << 20)


def _ffmpeg(*args):
    import subprocess
    from app.config import FFMPEG
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *map(str, args)], check=True)


def test_export_check_catches_missing_sound_and_short_files(tmp_path):
    import pytest
    from app.config import FFMPEG
    from app.render import _check_output
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")
    av, silent = tmp_path / "av.mp4", tmp_path / "v.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=64x64:d=2", "-f", "lavfi", "-i", "sine=d=2", "-shortest", av)
    _ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=64x64:d=2", silent)
    assert _check_output(av, 2.0, want_audio=True) == ""
    assert "without sound" in _check_output(silent, 2.0, want_audio=True)
    assert _check_output(silent, 2.0, want_audio=False) == ""
    assert "stopped early" in _check_output(av, 10.0, want_audio=True)


def test_cancelled_export_stops_ffmpeg(tmp_path):
    import pytest
    from app.config import FFMPEG
    from app.render import render
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")
    src = tmp_path / "src.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:d=20", "-f", "lavfi", "-i", "sine=d=20", "-shortest", src)

    class Stop(BaseException):
        pass

    def progress(p, m):
        if p > 0:
            raise Stop

    out = tmp_path / "out.mp4"
    with pytest.raises(Stop):
        render(video_src=str(src), audio_src=str(src), start=0, end=20, plan={"layout": "fit"}, ass_path=None,
               out_path=out, workdir=tmp_path, progress=progress)
    assert not out.exists()


def test_hinglish_default_keeps_english_videos_english(monkeypatch):
    from app import languages_ai, options
    assert options.DEFAULTS["script"] == "roman"
    assert "English" in highlights._script_instruction("en", "roman")
    assert "Hinglish" in highlights._script_instruction("hi", "roman")
    assert languages_ai.roman_texts(["Big money tips", ""]) == ["Big money tips", ""]
    monkeypatch.setattr(llm, "available", lambda: [])  # offline: rule-based transliteration
    title, hook = languages_ai.roman_texts(["यूरोप का सच", "नमस्ते दोस्तों"])
    assert title and hook and not has_devanagari(title + hook)


def test_quota_errors_rest_the_provider(monkeypatch):
    import httpx
    from app import llm as L
    req = httpx.Request("POST", "https://x")
    daily = httpx.Response(429, request=req, text='{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}')
    assert L._quota_error(daily).wait == 3600
    burst = httpx.Response(429, request=req, text='{"error": {"message": "slow down"}}')
    assert L._quota_error(burst) is None  # short limits are retried, not rested
    calls = []

    def gemini(*a):
        calls.append("gemini")
        raise L.QuotaError("quota", 600)

    monkeypatch.setattr(L, "available", lambda: ["gemini", "groq"])
    monkeypatch.setitem(L._CALL, "gemini", gemini)
    monkeypatch.setitem(L._CALL, "groq", lambda *a: '{"ok": true}')
    monkeypatch.setattr(L, "_resting", {})
    assert L.ask_json("s", "u") == ({"ok": True}, "groq")
    assert L.ask_json("s", "u") == ({"ok": True}, "groq")
    assert calls == ["gemini"]  # second request skipped the resting provider


def test_top_text_modes_and_no_captions(tmp_path):
    from app import options
    words = [{"w": w, "s": i * 0.5, "e": i * 0.5 + 0.4} for i, w in enumerate("aaj hum baat karenge".split())]
    always = build_ass(words, tmp_path / "a.ass", clip_len=20, hook="Europe visa ka sach!", hook_seconds=20,
                       show_captions=False).read_text(encoding="utf-8")
    top = [l for l in always.splitlines() if ",Hook," in l]
    assert len(top) == 1 and "0:00:20.00" in top[0] and "\\fad(150,0)" in top[0]   # stays the whole clip
    assert not [l for l in always.splitlines() if l.startswith("Dialogue: 0")]     # no captions
    intro = build_ass(words, tmp_path / "b.ass", clip_len=20, hook="Hi", hook_seconds=3).read_text(encoding="utf-8")
    assert "0:00:03.00,Hook" in intro and "\\fad(150,250)" in intro
    # old projects: the on/off hook switch becomes the new setting
    assert options.normalise({"hook": False})["top_text"] == "off"
    assert options.normalise({"hook": True})["top_text"] == "intro"
    assert options.normalise({"top_text": "always"})["top_text"] == "always"
    assert options.normalise({})["top_source"] == "hook"


# --------------------------------------------------------------------------- Reels boost

def _w(text, s, e, **kw):
    return {"w": text, "s": s, "e": e, **kw}


def test_pauses_are_cut_and_the_end_is_tight():
    from app import reels
    words = [_w("a", 0.1, 1.0), _w("b", 1.1, 2.0), _w("c", 3.5, 4.0), _w("d", 4.1, 9.0)]  # 'd' swallows a pause
    silences = [(2.0, 3.5), (5.0, 10.0)]
    segs = reels.keep_segments(words, 10.0, 0.6, True, silences)
    assert segs[0][0] == 0.0 and len(segs) == 2
    assert abs(segs[0][1] - 2.12) < 1e-6 and abs(segs[1][0] - 3.38) < 1e-6
    assert segs[-1][1] <= 5.0 + reels.TAIL + 1e-6          # ends when the sound stops, not when 'd' "ends"
    assert reels.keep_segments(words, 10.0, None, False) == [(0.0, 10.0)]


def test_cold_open_words_play_first_and_in_place():
    from app import reels
    words = [_w("intro", 0.2, 1.0), _w("big", 6.0, 6.5, k=True), _w("reveal", 6.6, 7.2)]
    timeline, out_len = reels.build_timeline([(0.0, 8.0)], (5.9, 7.4))
    assert abs(out_len - 9.5) < 1e-6
    mapped = reels.map_words(words, timeline)
    assert [m["w"] for m in mapped] == ["big", "reveal", "intro", "big", "reveal"]
    assert mapped[0]["s"] == 0.1 and mapped[0].get("k") and mapped[3]["s"] == 7.5
    lines, texts = reels.map_lines([[words[0]], words[1:]], timeline, ["Intro!", "Big reveal"])
    assert texts == ["Big reveal", "Intro!", "Big reveal"] and len(lines) == 3


def test_teaser_starts_and_ends_in_a_pause_or_is_left_out():
    from app import reels
    pauses = [(4.0, 4.6), (8.1, 8.3), (12.0, 12.5)]
    assert reels.snap_span((4.5, 8.2), pauses) == (4.5, 8.25)    # starts just before the voice, ends just after it
    assert reels.snap_span((4.9, 7.8), pauses) == (4.5, 8.25)    # rough word times: moved to the pauses next to them
    assert reels.snap_span((6.0, 8.2), pauses) is None           # would start inside a word
    assert reels.snap_span((4.5, 10.0), pauses) is None          # would stop inside a word
    assert reels.snap_span((4.5, 8.2), []) is None and reels.snap_span(None, pauses) is None


def test_sound_level_is_steady_and_starts_softly(tmp_path):
    import numpy as np
    from app.config import FFMPEG
    from app.render import LOUDNESS, render
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")
    src, out = tmp_path / "src.mp4", tmp_path / "out.mp4"
    # Loud for 3 seconds, then a tenth of it: loudnorm by itself drifts on this.
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:d=12", "-f", "lavfi", "-i",
            "aevalsrc='if(lt(t,4),0.3,0.03)*sin(2*PI*440*t)':d=12:s=48000", "-shortest", src)
    render(video_src=str(src), audio_src=str(src), start=1, end=11, plan={"layout": "fit"}, ass_path=None,
           out_path=out, workdir=tmp_path, resolution="540", quality="preview")
    pcm = subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(pcm, np.float32)

    def db(a, b):
        return 20 * np.log10(np.sqrt((x[int(a * 48000):int(b * 48000)] ** 2).mean()) + 1e-6)
    assert db(0, 0.01) < db(0.2, 0.5) - 8                                   # no burst at the very start
    assert abs(db(0.2, 0.5) - db(2.2, 2.5)) < 1 and abs(db(4, 4.5) - db(9, 9.5)) < 1   # the level never drifts
    assert abs((db(1, 2) - db(6, 7)) - 20) < 1.5                            # quiet stays quieter than loud
    assert LOUDNESS - 6 < db(1, 2) < 0


def test_zoom_flips_at_cuts_and_keywords_match_by_time():
    from app import reels
    timeline, _ = reels.build_timeline([(0, 3), (4, 12)], (8, 10))
    start, toggles = reels.zoom_plan(timeline, [_w("x", t, t + 0.3) for t in (2.5, 6.0, 9.0, 12.0)])
    assert start == 1 and toggles[:2] == [2.0, 5.0]
    expr = reels.zoom_expr(1.06, start, toggles)
    assert expr.startswith("(1+0.060*mod(1+gte(t,2.000)")
    marked = reels.mark_keywords([_w("paisa", 3.0, 3.4), _w("hai", 3.5, 3.7)], [3.01])
    assert marked[0].get("k") and not marked[1].get("k")


def test_rule_extras_without_ai(monkeypatch):
    from app import reels
    monkeypatch.setattr(llm, "available", lambda: [])
    words = [_w("normal", 0, 1), _w("₹500", 6, 6.5), _w("sach", 7, 7.4)]
    sents = [{"s": 1.0, "e": 3.0, "text": "Hello there"}, {"s": 6.0, "e": 8.0, "text": "Kya ye sach hai?"}]
    ex = reels.pick_extras(words, 20.0, sents)
    assert ex["by"] == "rules" and ex["cold"] == [5.92, 8.15] and ex["keys"] == [6.0, 7.0]


def test_reels_render_end_to_end(tmp_path):
    import pytest
    from app.config import FFMPEG
    from app.media import probe
    from app.render import render, save_cover
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")
    src, music = tmp_path / "src.mp4", tmp_path / "m.mp3"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:d=12:r=25", "-f", "lavfi", "-i", "sine=d=12", "-shortest", src)
    _ffmpeg("-f", "lavfi", "-i", "sine=f=330:d=3", music)
    ass = build_ass([_w("hello", 0.2, 0.8, k=True), _w("world", 0.9, 1.5)], tmp_path / "c.ass", clip_len=9,
                    hook="Top text", hook_seconds=9, keyword_colour="#4dff88")
    plan = {"layout": "crop", "crop_w": 202, "crop_h": 360, "pieces": [(0.0, 12.0, 100.0, 200.0)]}
    edit = {"segments": [(0.0, 3.0), (4.0, 8.0)], "cold": (6.0, 8.0), "zoom": 1.1, "zoom_start": 1,
            "zoom_toggles": [2.0, 5.0], "bar": "#ffe500", "music_volume": 0.2}
    out = render(video_src=str(src), audio_src=str(src), start=1.0, end=11.0, plan=plan, ass_path=ass,
                 out_path=tmp_path / "out.mp4", workdir=tmp_path, resolution="720", edit=edit, music_file=str(music))
    info = probe(str(out))
    assert (info["width"], info["height"]) == (720, 1280) and info["has_audio"]
    assert abs(info["duration"] - 9.0) < 0.3          # 2 s cold open + 3 s + 4 s
    assert save_cover(out, tmp_path / "out.jpg", 1.0)


# --------------------------------------------------------------------------- designed covers

def _face(x, y, w, h, conf=0.95, yaw=0.0):
    """A YuNet-style row: box, right eye, left eye, nose, mouth corners, confidence."""
    ex, ey, mx = x + w * 0.3, y + h * 0.4, x + w * 0.35
    nose = x + w * 0.5 + yaw * w * 0.4
    return [x, y, w, h, ex, ey, x + w * 0.7, ey, nose, y + h * 0.6, mx, y + h * 0.78, x + w * 0.65, y + h * 0.78, conf]


def test_cover_prefers_real_front_facing_unclipped_faces():
    from app import cover
    good = cover.face_score(_face(260, 100, 120, 150), 640, 360, 200)
    assert good > 0
    assert cover.face_score(_face(260, 100, 120, 150, conf=0.5), 640, 360, 200) == 0       # unsure detection
    assert cover.face_score(_face(260, 100, 120, 150, yaw=0.9), 640, 360, 200) == 0        # side view
    hand = _face(200, 120, 220, 220); hand[6], hand[7] = hand[4] + 20, hand[5]              # "eyes" 20 px apart
    assert cover.face_score(hand, 640, 360, 200) == 0
    assert cover.face_score(_face(560, 100, 120, 150), 640, 360, 200) < good * 0.6         # cut off at the edge
    assert cover.face_score(_face(260, 100, 120, 150), 640, 360, 5) < good                 # blurry


def test_cover_text_crop_and_options(tmp_path):
    from app import cover, options
    assert cover.clean_text("Royal Look Ka *Secret* 🤫") == "Royal Look Ka *Secret*"
    assert cover._emphasis("Visa *REJECT* ho gaya", "") == ("Visa REJECT ho gaya", "REJECT")
    ass = cover.title_ass("Visa *reject* ho gaya", "", "#ffe500", tmp_path / "c.ass").read_text(encoding="utf-8")
    assert "VISA {\\c&H0000E5FF&" in ass and "REJECT" in ass and "PlayResY: 1920" in ass
    cw, ch, x, y = cover.face_crop({"cx": 1800, "cy": 500, "fw": 200, "fh": 260}, 1920, 1080)
    assert abs(cw / ch - 9 / 16) < 0.01 and x + cw <= 1920 and y >= 0 and y + ch <= 1080
    assert options.normalise({"cover": False})["cover"] == "off"
    assert options.normalise({"cover": True})["cover"] == "designed"
    assert options.normalise({})["cover_embed"] is True and options.normalise({})["cover_intro"] is False


def test_cover_embed_and_first_frame(tmp_path):
    import pytest
    import subprocess
    from app import cover
    from app.config import FFMPEG, FFPROBE
    from app.media import probe
    from app.render import render
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")
    src, jpg = tmp_path / "src.mp4", tmp_path / "c.jpg"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:d=6:r=25", "-f", "lavfi", "-i", "sine=d=6", "-shortest", src)
    _ffmpeg("-f", "lavfi", "-i", "color=c=red:s=720x1280", "-frames:v", "1", jpg)
    plan = {"layout": "fit"}
    edit = {"segments": [(0.0, 4.0)], "zoom": 1.06, "zoom_start": 0, "zoom_toggles": [2.0], "bar": "#ffe500"}
    out = render(video_src=str(src), audio_src=str(src), start=0.5, end=4.5, plan=plan, ass_path=None,
                 out_path=tmp_path / "o.mp4", workdir=tmp_path, resolution="720", edit=edit, intro_image=jpg)
    assert abs(probe(str(out))["duration"] - 4.1) < 0.25
    first = subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=1:1",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    assert first[0] > 200 and first[1] < 60                      # the red cover comes first
    for _ in range(2):                                           # re-embedding replaces, never piles up
        assert cover.embed_cover(out, jpg)
    streams = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                              "stream=codec_name:stream_disposition=attached_pic", "-of", "csv=p=0", str(out)],
                             capture_output=True, text=True).stdout.split()
    assert streams.count("mjpeg,1") == 1 and len(streams) == 3


def test_export_check_catches_a_picture_that_stops_early(tmp_path):
    import pytest
    from app.config import FFMPEG
    from app.render import _check_output
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")
    f = tmp_path / "frozen.mp4"   # 1 s of picture, 5 s of sound (a web stream that died mid-export)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x284:d=1:r=25", "-f", "lavfi", "-i", "sine=d=5", f)
    assert "picture stopped early" in _check_output(f, 5.0, want_audio=True)


def test_fit_framing_keeps_captions_off_the_picture():
    from app.projects import fit_caption_pos
    assert fit_caption_pos(35, 115, 1920, 1080) < 26      # 16:9 picture covers about 34-66 % of the height
    assert fit_caption_pos(20, 115, 1920, 1080) == 20     # already below it
    assert fit_caption_pos(70, 100, 1920, 1080) == 70     # above it


def test_hinglish_retries_bad_ai_replies_and_redoes_rough_captions(monkeypatch):
    import json
    from app import languages_ai, projects
    words = [{"w": "नहीं", "s": i * 0.5, "e": i * 0.5 + 0.4} for i in range(40)]
    calls = []

    def ask(system, user, **kw):
        tokens = json.loads(user)
        calls.append(len(tokens))
        if len(tokens) == 40:  # first reply drops a word: retried in halves, not sent to the rules
            return {"tokens": ["nahi"] * 39}, "groq"
        return {"tokens": ["nahi"] * len(tokens)}, "groq"
    monkeypatch.setattr(llm, "available", lambda: ["groq"])
    monkeypatch.setattr(llm, "ask_json", ask)
    out, rough = languages_ai.roman_words(words)
    assert calls == [40, 20, 20] and not rough and {w["w"] for w in out} == {"nahi"}

    # AI down: rough rule spelling is marked, kept while offline, and redone once the AI is back
    def down(*a, **kw):
        raise llm.LLMError("rate limited")
    monkeypatch.setattr(llm, "ask_json", down)
    project = {"id": "p", "language": "hi", "options": {}}
    clip = {"start": 0.0, "end": 20.0, "captions": {}}
    lines = projects.caption_lines(project, clip, "roman", words_all=words)
    assert projects.is_rough(lines) and lines[0]["words"][0]["w"] == "nahin"
    monkeypatch.setattr(llm, "available", lambda: [])
    assert projects.caption_lines(project, clip, "roman", words_all=words) is lines
    monkeypatch.setattr(llm, "available", lambda: ["groq"])
    monkeypatch.setattr(llm, "ask_json", ask)
    again = projects.caption_lines(project, clip, "roman", words_all=words)
    assert not projects.is_rough(again) and again[0]["words"][0]["w"] == "nahi"
    edited = [dict(ln, edited=True) for ln in lines]  # someone fixed the words by hand: never overwritten
    assert not projects.is_rough(edited)


def _scene(seed=1):
    """A busy outdoor-ish frame: smooth blobs plus a fence of vertical bars."""
    import cv2
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (0, 0), 12)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    for x in range(40, 600, 14):
        cv2.rectangle(img, (x, 120), (x + 5, 350), (30, 30, 30), -1)
    return img


def _subtitle(img, text="MUJHE TOH AISA BHI CHAL"):
    import cv2
    out = img.copy()
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.1, 3)
    org = ((640 - tw) // 2, 320)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 230, 255), 3, cv2.LINE_AA)
    return out


def test_own_subtitles_are_spotted_but_fences_and_logos_are_not():
    import cv2
    from app import reframe
    calm = np.full((360, 640, 3), 120, np.uint8)
    assert reframe.text_line(_subtitle(calm))
    assert reframe.text_line(_subtitle(calm, "WOH AISA PHENA"))
    assert not reframe.text_line(calm)
    logo = calm.copy()
    cv2.putText(logo, "EUROPE TRAVEL", (8, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
    assert not reframe.text_line(logo)  # corner logos at the top are not subtitles
    for seed in range(4):
        assert not reframe.text_line(_scene(seed))
    assert reframe.has_own_subtitles([3.0, 3.5, 9.0, 9.4])
    assert not reframe.has_own_subtitles([3.0, 3.5, 4.0])  # one sign or title card is not subtitles
    big = cv2.resize(_subtitle(calm), (1920, 1080), interpolation=cv2.INTER_NEAREST)  # any frame size works
    assert reframe.text_line(big)


def test_plan_uses_full_frame_when_the_video_has_its_own_subtitles(tmp_path):
    import cv2
    from app import reframe
    frames = tmp_path / "f"
    frames.mkdir()
    calm = np.full((360, 640, 3), 120, np.uint8)
    for i in range(16):  # 8 s at 2 fps: subtitles at 1-2 s and 5-6 s
        img = _subtitle(calm) if i in (2, 3, 10, 11) else calm
        cv2.imwrite(str(frames / f"{i:03d}.png"), img)
    src = tmp_path / "subs.mp4"
    _ffmpeg("-framerate", "2", "-i", str(frames / "%03d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "2", str(src))
    plan = reframe.plan(str(src), 0, 8, 640, 360, [], "auto", check_subtitles=True)
    assert plan["layout"] == "fit" and plan["own_subs"]
    plain = reframe.plan(str(src), 0, 8, 640, 360, [], "auto")
    assert not plain.get("own_subs")


def test_quick_preview_renders_the_final_cut_small_and_leaves_the_export_alone(tmp_path):
    import pytest
    from app import projects
    from app.config import EXPORTS_DIR, FFMPEG
    from app.media import probe
    if not FFMPEG:
        pytest.skip("FFmpeg not installed")

    class Ctx:
        def progress(self, pct, msg=None):
            pass

        def check_cancel(self):
            pass
    src = tmp_path / "talk.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:d=12:r=25", "-f", "lavfi", "-i", "sine=d=12", "-shortest", src)
    project = projects.create(str(src), {"language": "en", "layout": "center", "cover": "designed",
                                         "cold_open": False, "keyword_pop": False})
    pid = project["id"]
    words = [{"w": w, "s": 1 + i * 0.6, "e": 1.5 + i * 0.6} for i, w in enumerate("save money the smart way today".split())]
    (projects._dir(pid) / "words.json").write_text(json.dumps(words), encoding="utf-8")
    project["clips"] = [{"id": "c1", "start": 1.0, "end": 9.0, "title": "Test", "hook": "Hook", "text": "",
                         "selected": True, "captions": {}, "render": None}]
    projects.save(project)
    res = projects.render_clip(Ctx(), pid, "c1", preview=True)
    out = EXPORTS_DIR / pid / "preview_c1.mp4"
    info = probe(str(out))
    assert (info["width"], info["height"]) == (540, 960) and info["has_audio"]
    clip = projects.load(pid)["clips"][0]
    assert clip["render"] is None and clip["preview"]["url"].endswith("preview_c1.mp4") and res["seconds"] > 0
    assert clip["plan_cache"]["plan"]["layout"] == "crop"  # the real export reuses the framing
    assert not (EXPORTS_DIR / pid / "preview_c1.jpg").exists()  # no cover for a preview
    projects.update_clip(pid, "c1", {"start": 2.0})
    assert "preview" not in projects.load(pid)["clips"][0]  # new timing: the old preview is stale


def test_scale_plan_for_a_smaller_stream():
    from app.projects import scale_plan
    plan = {"layout": "crop", "crop_w": 1214, "crop_h": 2160, "pieces": [(0.0, 5.0, 300.0, 900.0)]}
    small = scale_plan(plan, 640 / 3840)
    assert (small["crop_w"], small["crop_h"]) == (202, 360) and small["pieces"] == [(0.0, 5.0, 50.0, 150.0)]
    assert scale_plan({"layout": "fit"}, 0.5) == {"layout": "fit"}


def test_ideas_give_three_clean_hooks_and_marked_cover_titles(monkeypatch):
    from app import cover
    reply = {"hooks": ["Europe mein thand ka asli sach?", "Europe mein thand ka asli sach?", "Ye galti mat karna 😱",
                       "Hi", "Jacket ke bina bahar gaye"],
             "covers": ["Thand *Kitni* Hai?", "Royal Look Secret", "Bahut zyada lamba cover title jo kaam nahi karega"]}
    monkeypatch.setattr(llm, "ask_json", lambda *a, **k: (reply, "groq"))
    got = cover.ideas("Royal Look", "Old hook", "text", "hi", "roman")
    assert got["hooks"] == ["Europe mein thand ka asli sach?", "Ye galti mat karna", "Jacket ke bina bahar gaye"]
    assert got["covers"] == ["Thand *Kitni* Hai?", "Royal Look *Secret*"]  # 9-word one dropped, emphasis added
    assert cover._mark("Paise Bachao Abhi", "abhi") == "Paise Bachao *Abhi*"


def test_long_words_shrink_to_stay_inside_the_frame(tmp_path):
    from app import textfit
    from app.cover import title_ass

    def drawn_sizes(ass: str) -> list[int]:
        return [int(s) for s in re.findall(r"\\fs(\d+)\}", ass)]
    room = textfit.FRAME_W - 2 * 70
    long, short = "RESPONSIBILITIES", "ok"
    for pct in (100, 160):
        ass = build_ass([_w(long, 0, 1, k=True), _w(short, 2, 3)], tmp_path / "a.ass", clip_len=4, size_pct=pct,
                        lines=[[_w(long, 0, 1, k=True)], [_w(short, 2, 3)]],
                        keyword_colour="#4dff88").read_text(encoding="utf-8")
        size = (drawn_sizes(ass) or [80 * pct / 100])[0]
        assert textfit.width(long, "Arial Black", size) * 1.18 <= room  # fits even while popped
        assert len(drawn_sizes(ass)) <= 1  # the short caption keeps its full size
    hook = "Supercalifragilisticexpialidociousness kya hai?"
    ass = build_ass([], tmp_path / "h.ass", clip_len=4, hook=hook).read_text(encoding="utf-8")
    size = int(re.search(r"Style: Hook,[^,]+,(\d+)", ass).group(1))
    assert textfit.width(hook.split()[0], "Arial Black", size) <= textfit.FRAME_W - 2 * 80

    cover = title_ass("RAINYHOMESECRET", "", "#ffe500", tmp_path / "t.ass").read_text(encoding="utf-8")
    size = int(re.search(r"Style: T,[^,]+,(\d+)", cover).group(1))
    assert textfit.width("RAINYHOMESECRET", "Arial Black", size) * 1.1 <= textfit.FRAME_W - 2 * 60
    glued = title_ass("RainyHomeSecret", "RainyHomeSecret", "#ffe500", tmp_path / "g.ass").read_text(encoding="utf-8")
    assert "RAINY" in glued and "RAINYHOME" not in glued  # words the AI glued together are split again


def test_text_width_is_estimated_when_the_font_is_missing():
    from app import textfit
    assert textfit.width("hello", "No Such Font", 100) == 5 * 100 * textfit.FALLBACK
    assert textfit.fit_scale(500, 1000) == 1.0 and textfit.fit_scale(2000, 1000) == 0.5


def test_urdu_letters_become_hinglish_or_hindi(monkeypatch):
    from app import languages_ai, projects
    from app.language import has_urdu, transliterate_devanagari, urdu_to_devanagari
    assert urdu_to_devanagari("بھائی") == "भाई" and urdu_to_devanagari("ہے۔") == "है।"
    assert urdu_to_devanagari("hello भाई") == "hello भाई"
    assert transliterate_devanagari("کیا?") == "kya?"
    assert urdu_to_devanagari("گئی") == "गई"
    said = [_w("بھائی", 0, 0.4), _w("आप", 0.5, 0.8), _w("gym", 0.9, 1.2), _w("کہاں؟", 1.3, 1.6)]

    monkeypatch.setattr(languages_ai.llm, "available", lambda: [])  # no AI: the rules, marked as rough
    out, rough = languages_ai.roman_words(said)
    assert rough and all(w["w"].isascii() for w in out) and out[2]["w"] == "gym"
    out, rough = languages_ai.devanagari_words(said)
    assert rough and not any(has_urdu(w["w"]) for w in out) and [w["w"] for w in out[1:3]] == ["आप", "gym"]

    # captions saved in Urdu letters are made again, even without AI, unless someone edited them
    project = {"id": "x", "options": {"script": "roman"}, "language": "hi"}
    old = [{"s": 0, "e": 1.6, "text": "بھائی کہاں"}]
    clip = {"start": 0, "end": 2, "captions": {"roman": old}}
    assert not projects.in_urdu(projects.caption_lines(project, clip, "roman", said))
    edited = [dict(old[0], edited=True)]
    clip["captions"] = {"roman": edited}
    assert projects.caption_lines(project, clip, "roman", said) is edited

    monkeypatch.setattr(languages_ai.llm, "available", lambda: ["gemini"])
    monkeypatch.setattr(languages_ai.llm, "ask_json",
                        lambda *a, **k: ({"tokens": ["bhai", "aap", "gym", "kahan?"]}, "gemini"))
    out, rough = languages_ai.roman_words(said)
    assert not rough and [w["w"] for w in out] == ["bhai", "aap", "gym", "kahan?"]


def test_an_ai_that_hangs_is_skipped_for_a_while(monkeypatch):
    import httpx
    from app import llm
    asked = []

    def hang(*a):
        asked.append("gemini")
        raise httpx.ReadTimeout("no answer")
    monkeypatch.setattr(llm, "_resting", {})
    monkeypatch.setattr(llm, "available", lambda: ["gemini", "groq"])
    monkeypatch.setattr(llm, "_CALL", {"gemini": hang, "groq": lambda *a: '{"ok": true}'})
    assert llm.ask_json("s", "u") == ({"ok": True}, "groq")
    assert llm.ask_json("s", "u") == ({"ok": True}, "groq")
    assert asked == ["gemini"]  # only the first request waited for it


def _person(cx, w=50.0, talk=0.0, cy=120.0):
    return {"cx": cx, "cy": cy, "w": w, "h": w * 1.3, "conf": 0.9, "talk": talk}


def test_framing_stays_on_one_person_and_cuts_instead_of_drifting():
    from app import tracking as T
    crop = 202.5
    times = [round(i * T.STEP, 3) for i in range(36)]  # 12 s
    # two people; "the biggest face" flips every sample, the left one talks first, then the right one
    samples = [(t, [_person(150, 50 + (i % 2) * 4, 0.3 if t < 6 else 0.01),
                    _person(480, 52 - (i % 2) * 4, 0.01 if t < 6 else 0.3)]) for i, t in enumerate(times)]
    pieces = T.follow(samples, [], 12.0, 640, crop, 2.5, 0.06)
    assert all(abs(x1 - x0) < 1 for _, _, x0, x1 in pieces)  # never slides between them
    for t, want in ((2.0, 150), (10.0, 480)):
        x = T.crop_at(pieces, t)
        assert x < want - 25 and want + 25 < x + crop
    assert pieces[0][0] == 0.0 and pieces[-1][1] == 12.0
    assert all(abs(a[1] - b[0]) < 1e-6 for a, b in zip(pieces, pieces[1:]))  # no gaps


def test_framing_does_not_slice_a_neighbour_and_follows_a_walk():
    from app import tracking as T
    crop = 202.5
    x = T._place([_person(300)], [_person(400)], crop, 640 - crop)  # centred would cut the neighbour's face in half
    assert x < 300 - 25 and x + crop > 325
    assert x + crop <= 400 - 28 or x + crop >= 400 + 28
    walk = [(round(i * T.STEP, 3), [_person(100 + 12 * i)]) for i in range(36)]
    pieces = T.follow(walk, [], 12.0, 640, crop, 2.5, 0.06)
    inside = [T.crop_at(pieces, t) <= f[0]["cx"] <= T.crop_at(pieces, t) + crop for t, f in walk]
    assert all(inside)
    assert T.follow([], [], 5.0, 640, crop, 2.5, 0.06) == [(0.0, 5.0, 218.75, 218.75)]  # nobody: the middle


def test_new_shots_are_seen_on_the_exact_frame():
    from app import tracking as T
    w = T.Watcher(1.0)
    dark, light = np.zeros((360, 640, 3), np.uint8), np.full((360, 640, 3), 90, np.uint8)
    looked = [w.add(i / T.FPS, dark if i < 47 else light, lambda f: None) for i in range(90)]
    assert len(w.cuts) == 1 and 46 / 30 < w.cuts[0] <= 47 / 30
    assert looked[47]  # faces are looked for again straight after the cut
    assert T.merge_cuts([1.57, 2.4], w.cuts, 3.0) == [w.cuts[0], 2.385]


def test_text_that_flashes_for_an_instant_is_not_subtitles():
    from app import reframe
    assert not reframe.has_own_subtitles([14.67, 21.0])
    assert not reframe.has_own_subtitles([34.33, 71.33, 71.67, 72.0])
    assert reframe.has_own_subtitles([16.3, 16.6, 17.0, 21.0, 21.3])


def test_top_text_card_keeps_off_faces_and_inside_the_frame(tmp_path):
    from app import textfit
    from app.captions import HOOK_LINES, HOOK_TOP, hook_layout, hook_place
    for text in ("Hi", "Sabse khatarnak entrepreneurship responsibilities ka asli sach kya hai aur kyun?", "बड़ा राज़ 😱",
                 "Supercalifragilisticexpialidociousness kya hai?"):
        top = hook_layout(text)
        assert top["w"] <= textfit.FRAME_W - 2 * 80 and len(top["lines"]) <= HOOK_LINES
        assert " ".join(top["lines"]) == text.replace(" 😱", "")
    assert hook_layout("  ") is None
    clear, faces = [0.0] * 20, [0, 0, 0.05, 0.7, 0.9, 1, 1, 0.8, 0.3] + [0.0] * 11
    high = [0.6, 0.8, 0.9, 0.9, 0.8, 0.5] + [0.0] * 14
    assert hook_place(104, clear, 1000) == HOOK_TOP and hook_place(104, None, None) == HOOK_TOP
    assert hook_place(300, high, 1000) == 1000 - 300 - 36  # faces fill the top: go below them
    assert hook_place(104, faces, 1000) == 150  # just above the faces
    assert hook_place(104, faces, 1000, "top") == HOOK_TOP and hook_place(104, clear, 1000, "low") > 800
    ass = build_ass([], tmp_path / "a.ass", clip_len=4, hook="Kya baat hai?", hook_top=700).read_text(encoding="utf-8")
    assert "\\p1" in ass and ",720)" in ass


def test_post_text_is_cleaned_and_saved_next_to_the_export(monkeypatch, tmp_path):
    import pytest
    from app import posts, projects
    from app.llm import LLMError
    reply = {"youtube_title": ' "Kya  baat hai" ', "caption": "Pehli line #ad\n\nBatao comment mein? #x",
             "hashtags": ["#Desi Comedy", "desicomedy", "viral!", "हिंदी", ""]}
    monkeypatch.setattr(posts.llm, "ask_json", lambda *a, **k: (reply, "gemini"))
    post = posts.write_post("t", "h", "text", "hi", "roman")
    assert post == {"youtube_title": "Kya  baat hai".replace("  ", " "), "caption": "Pehli line\nBatao comment mein?",
                    "hashtags": ["#DesiComedy", "#viral", "#हिंदी"]}
    src = tmp_path / "talk.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=s=320x180:d=2", "-f", "lavfi", "-i", "sine=d=2", "-shortest", str(src))
    project = projects.create(str(src), {})
    project["clips"] = [{"id": "c1", "start": 0, "end": 2, "title": "T", "hook": "H", "text": "x"}]
    projects.save(project)
    monkeypatch.setattr(posts.llm, "available", lambda: ["gemini"])
    file = tmp_path / "clip.txt"
    assert projects.write_post(project["id"], "c1", file) == post
    assert "#DesiComedy" in file.read_text(encoding="utf-8")
    assert projects.load(project["id"])["clips"][0]["post"] == post
    reply = {"youtube_title": "", "caption": ""}
    assert projects.write_post(project["id"], "c1", file, again=False) == post  # kept, not asked again
    with pytest.raises(LLMError):
        posts.write_post("t", "h", "text", "hi", "roman")


def test_word_check_only_points_at_words_that_are_there(monkeypatch):
    from app import languages_ai
    fixes = [{"line": 0, "wrong": "junoonli", "right": "genuinely"}, {"line": 0, "wrong": "nahi hai", "right": "x"},
             {"line": 9, "wrong": "a", "right": "b"}, {"line": 1, "wrong": "bhai", "right": "Bhai"},
             {"line": 1, "wrong": "kesi", "right": None}, {"line": "?", "wrong": 1}, {"line": 0, "wrong": "junoonli", "right": "y"}]
    monkeypatch.setattr(languages_ai.llm, "ask_json", lambda *a, **k: ({"fixes": fixes}, "groq"))
    assert languages_ai.check_captions(["junoonli ni", "bhai kesi"]) == [
        {"line": 0, "wrong": "junoonli", "right": "genuinely"}, {"line": 1, "wrong": "kesi", "right": ""}]


def test_stopping_a_program_also_stops_the_one_it_started(tmp_path):
    """Chocolatey's ffmpeg.exe is a small launcher: the real FFmpeg is its child and must not live on."""
    import subprocess
    import sys
    import time
    from app.media import stop_process
    held = tmp_path / "held.bin"
    child = f"import time; f = open(r'{held}', 'wb'); print('ready', flush=True); time.sleep(20)"
    launcher = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    proc = subprocess.Popen([sys.executable, "-c", launcher], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    began = time.time()
    stop_process(proc, held)
    assert proc.poll() is not None and not held.exists() and time.time() - began < 10
    stop_process(proc, held)  # already gone: nothing to do


def test_auto_facebook_sends_an_export_once(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from app import options, projects
    assert options.normalise({})["auto_facebook"] is False  # posting is always the user's choice
    assert options.normalise({"facebook_pages": " A | B|A||"})["facebook_pages"] == "A|B"
    src = tmp_path / "talk.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=s=320x180:d=3", "-f", "lavfi", "-i", "sine=d=3", "-shortest", str(src))
    farm, dance = tmp_path / "root" / "Farm", tmp_path / "root" / "Dance"
    farm.mkdir(parents=True)
    settings = {**projects.load_settings(), "facebook_folder": str(tmp_path / "root")}
    monkeypatch.setattr(projects, "load_settings", lambda: settings)
    monkeypatch.setattr(projects.languages_ai.llm, "available", lambda: [])
    base = {"captions": False, "top_text": "off", "layout": "blur", "cover": "off", "resolution": "720", "keyword_pop": False}
    project = projects.create(str(src), base)
    project["clips"] = [{"id": "c1", "start": 0, "end": 3, "title": "Tractor day", "hook": "", "text": "x"}]
    projects.save(project)
    ctx = SimpleNamespace(progress=lambda *a: None, check_cancel=lambda: None)
    pid = project["id"]
    fb = lambda: projects.load(pid)["clips"][0]["facebook"]
    auto = {"auto_facebook": True, "facebook_pages": "Farm|Dance"}
    projects.render_clip(ctx, pid, "c1", preview=True, overrides=auto)
    projects.render_clip(ctx, pid, "c1")
    assert list(farm.iterdir()) == []                       # off by default, and previews are never sent
    projects.render_clip(ctx, pid, "c1", overrides={"auto_facebook": True})
    assert "at least one Page" in fb()["error"]             # the export still succeeds
    projects.render_clip(ctx, pid, "c1", overrides=auto)
    assert list(fb()["sent"]) == ["Farm"] and "Dance" in fb()["error"]
    dance.mkdir()
    for _ in range(2):                                      # the missing Page catches up; nobody gets it twice
        projects.render_clip(ctx, pid, "c1", overrides=auto)
    assert len(list(farm.glob("*.mp4"))) == len(list(dance.glob("*.mp4"))) == 1 and fb()["error"] == ""
    assert next(dance.glob("*.txt")).read_text(encoding="utf-8") == "Tractor day"


# --------------------------------------------------------------------------- listening, exact cuts, wordless videos

def test_quiet_places_and_cuts_land_in_silence():
    import numpy as np
    from app import listen
    db = np.full(500, -20.0, np.float32)          # 10 s of voice ...
    db[100:130] = db[300:340] = -60.0             # ... with silence at 2.0-2.6 s and 6.0-6.8 s
    quiet = listen.quiet_places(db)
    assert quiet == [(2.0, 2.6), (6.0, 6.8)]
    assert 2.4 <= listen.snap_start(2.7, quiet) <= 2.6            # just before the voice starts again
    assert 6.0 < listen.snap_end(6.1, quiet, 6.7) <= 6.4          # a little air after it stops
    words = [W("a", 1.0, 2.6), W("b", 2.65, 3.0)]                 # the word's own end time has swallowed the pause
    pauses, reactions = listen.gaps_after(words, db, quiet)
    assert pauses[0] >= 0.5 and reactions[0] == 0.0


def test_hindi_without_full_stops_is_split_at_real_pauses():
    text = "मैं आज बाजार गया था वहां बहुत भीड़ थी फिर मैंने सब्जी खरीदी और घर आ गया".split()
    words = [W(t, i * .4, i * .4 + .4) for i, t in enumerate(text)]   # no gaps between the word times at all
    pauses = [0.0] * len(words)
    pauses[4] = pauses[8] = 0.5
    sents = build_sentences(words, pauses=pauses)
    assert [s["text"].split()[-1] for s in sents] == ["था", "थी", "गया"]


def test_editor_pass_trusts_quotes_over_numbers_and_never_ends_on_and(monkeypatch):
    from app import highlights, llm
    text = "so hello friends today I will tell you the one secret of farming that nobody ever told you and then we go".split()
    words = [W(t, i * .5, i * .5 + .45) for i, t in enumerate(text)]
    n = len(words)
    reply = {"clips": [{"clip": "CLIP 0", "first_word": 1, "starts": "today I will tell", "last_word": 19,
                        "ends": "nobody ever told you and", "hook": 9, "payoff": 8, "clear": 7, "feeling": 6}]}
    monkeypatch.setattr(llm, "ask_json", lambda *a, **k: (reply, "gemini"))
    cand = {"w0": 0, "w1": n - 1, "score": 50, "title": "x"}
    highlights.refine([cand], words, [0.0] * n, [0.0] * n, 5, 12)
    assert (text[cand["w0"]], text[cand["w1"]]) == ("today", "you")
    assert cand["ratings"]["hook"] == 9 and cand["score"] == 78


def test_editor_pass_asks_again_about_clips_it_got_no_answer_for(monkeypatch):
    from app import highlights, llm
    words = [W(f"w{i}", i * .5, i * .5 + .45) for i in range(120)]
    asked = []

    def fake(system, prompt, **k):
        nums = [int(x) for x in re.findall(r"CLIP (\d+):", prompt)]
        asked.append(nums)
        # answers only for the first clip it sees, as a bare list
        return [{"clip": nums[0], "first_word": nums[0] * 40, "last_word": nums[0] * 40 + 20, "hook": 8, "payoff": 8,
                 "clear": 8, "feeling": 8}], "gemini"
    monkeypatch.setattr(llm, "ask_json", fake)
    cands = [{"w0": i * 40, "w1": i * 40 + 25, "score": 50, "title": "x"} for i in range(2)]
    highlights.refine(cands, words, [0.0] * 120, [0.0] * 120, 5, 15)
    assert asked == [[0, 1], [1]] and all(c["score"] == 80 for c in cands)
    assert llm.rows([{"clips": [{"a": 1}]}], "clips") == llm.rows([{"a": 1}], "clips") == [{"a": 1}] and llm.rows(None, "x") == []


def test_long_transcripts_are_read_in_parts(monkeypatch):
    from app import highlights, llm
    sents = [{"i": i, "s": i * 10.0, "e": i * 10.0 + 9, "text": f"line {i} " + "word " * 30} for i in range(200)]
    asked = []

    def fake(system, prompt, **k):
        asked.append(prompt)
        if len(asked) == 2:
            raise llm.LLMError("busy")
        i = int(re.search(r"\[(\d+)\]", prompt).group(1))
        return {"clips": [{"start_sentence": i, "end_sentence": i + 2, "score": 80, "title": "t"}]}, "groq"
    monkeypatch.setattr(llm, "ask_json", fake)
    got = highlights.ai_candidates(sents, 20, 40, 6, "en", "auto")
    assert len(asked) >= 3 and all(len(p) < 15_000 for p in asked)
    assert len(got) == len(asked) - 1          # the part that failed is skipped, the rest still counts


def test_busy_gemini_model_is_replaced_by_its_lighter_sibling(monkeypatch):
    from app import llm
    used = []

    def fake(model, *a, **k):
        used.append(model)
        if model != llm.GEMINI_BACKUP:
            raise llm.LLMError("HTTP 503: overloaded")
        return '{"ok": 1}'
    monkeypatch.setattr(llm, "_gemini_model", fake)
    monkeypatch.setattr(llm, "_resting", {})
    s = {"gemini_model": "gemini-flash-latest"}
    assert llm._gemini(s, "", "", 10, 0) == llm._gemini(s, "", "", 10, 0) == '{"ok": 1}'
    assert used == ["gemini-flash-latest", llm.GEMINI_BACKUP, llm.GEMINI_BACKUP]   # not asked again straight away


def test_engine_noise_is_not_speech():
    from app.action import is_wordless
    assert is_wordless([], 60)
    assert is_wordless([W("Thank", 1, 2), W("you.", 2, 3)], 120)
    assert is_wordless([W("हाँ", i, i + 1) for i in range(100)], 100)
    assert not is_wordless([W(f"word{i % 60}", i * .4, i * .4 + .3) for i in range(200)], 80)


def _silent_video(path: Path) -> Path:
    """Four moving shots and a still title card, no sound."""
    import subprocess
    from app.config import FFMPEG
    shots = ["testsrc2=s=640x360:r=25:d=7", "color=navy:s=640x360:r=25:d=7", "mandelbrot=s=640x360:r=25,trim=duration=7",
             "testsrc2=s=640x360:r=25:d=7,hue=h=120", "life=s=640x360:r=25:mold=10:ratio=0.2:death_color=red:life_color=yellow,trim=duration=7"]
    cmd = [FFMPEG, "-y", "-v", "error"]
    for s in shots:
        cmd += ["-f", "lavfi", "-i", s]
    chain = "".join(f"[{i}:v]format=yuv420p,setsar=1,setpts=PTS-STARTPTS[s{i}];" for i in range(5))
    subprocess.run(cmd + ["-filter_complex", chain + "".join(f"[s{i}]" for i in range(5)) + "concat=n=5[v]", "-map", "[v]",
                          "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)
    return path


class _Ctx:
    def progress(self, *a): pass
    def check_cancel(self): pass


def test_silent_video_becomes_a_reel_of_its_best_shots(monkeypatch, tmp_path):
    from app import llm, projects
    from app.config import EXPORTS_DIR
    from app.media import probe
    monkeypatch.setattr(llm, "available", lambda: [])
    video = _silent_video(tmp_path / "machine.mp4")
    with pytest.raises(projects.ProjectError):
        projects.create(str(video), {"mode": "talk"})
    p = projects.create(str(video), {"min_len": 10, "max_len": 18, "max_clips": 1, "cover": "off", "resolution": "720"})
    projects.analyse(_Ctx(), p["id"])
    p = projects.load(p["id"])
    clip = p["clips"][0]
    assert p["method"] == "action" and 2 <= len(clip["parts"]) <= 4
    assert not any(a < 13.5 and b > 7.5 for a, b in clip["parts"])      # the still card is left out
    length = sum(b - a for a, b in clip["parts"])
    assert 7 <= length <= 18.1
    # drop a shot and put another first
    parts = clip["parts"][::-1][:2]
    clip = projects.update_clip(p["id"], clip["id"], {"parts": parts})
    assert clip["parts"] == parts and clip["start"] == min(a for a, _ in parts)
    out = projects.render_clip(_Ctx(), p["id"], clip["id"])
    info = probe(str(EXPORTS_DIR / p["id"] / out["file"]))
    assert abs(info["duration"] - sum(b - a for a, b in parts)) < 0.3 and (info["width"], info["height"]) == (720, 1280)
    assert out["script"] == "none"
    # typing in times turns it into one continuous piece
    clip = projects.update_clip(p["id"], clip["id"], {"start": 1.0, "end": 9.0})
    assert "parts" not in clip and (clip["start"], clip["end"]) == (1.0, 9.0)
    with pytest.raises(projects.ProjectError):
        projects.update_clip(p["id"], clip["id"], {"parts": [[0, 5]]})
    projects.delete(p["id"])


def test_ai_scores_from_stills_decide_but_never_mix_with_other_scores(monkeypatch):
    import numpy as np
    from app import action, llm
    monkeypatch.setattr(llm, "available", lambda: ["gemini"])
    monkeypatch.setattr(action, "_still", lambda *a: np.zeros((180, 320, 3), np.uint8))
    shots = [{"a": i * 8.0, "b": i * 8.0 + 6, "score": 0.9 - i * 0.1, "hist": np.ones(64) / 64} for i in range(5)]
    before = [c["score"] for c in shots]
    monkeypatch.setattr(llm, "ask_about_picture", lambda *a, **k: ({"shots": [{"n": 0, "score": 9}]}, "gemini"))
    assert action.ask_ai(shots, "x", None, "t") == "" and [c["score"] for c in shots] == before
    rows = [{"n": i, "score": s, "sees": f"shot {i}"} for i, s in enumerate((1, 2, 9, 5, 8))]
    monkeypatch.setattr(llm, "ask_about_picture", lambda *a, **k: ({"shots": rows}, "gemini"))
    assert action.ask_ai(shots, "x", None, "t") == "gemini"
    reel = action.pick_reels(shots, min_len=10, max_len=20, max_clips=1, duration=40)[0]
    assert reel["parts"][0][0] == 16.0 and [0.0, 6.0] not in reel["parts"]   # the 9 opens; the 1 is not used


def test_music_plays_on_a_silent_video(tmp_path):
    import subprocess
    from app.config import FFMPEG
    from app.media import probe
    video, tune = _silent_video(tmp_path / "v.mp4"), tmp_path / "m.wav"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=440:d=3", str(tune)], check=True)
    out = render(video_src=str(video), audio_src=None, start=0, end=30, plan={"layout": "fit"}, ass_path=None,
                 out_path=tmp_path / "o.mp4", workdir=tmp_path, quality="preview", resolution="540", music_file=str(tune),
                 edit={"parts": [(14.5, 17.0), (0.5, 3.0)], "segments": [(0.0, 5.0)]})
    info = probe(str(out))
    assert info["has_audio"] and abs(info["duration"] - 5.0) < 0.2


def test_words_around_a_clip_give_exact_cut_times(tmp_path):
    import json as js
    from app import projects
    pid = "ab12cd34ef"
    words = [W("नमस्ते", 1.0, 1.4), W("दोस्तों", 1.5, 2.0), W("آج", 3.0, 3.4), W("चलो", 3.5, 4.4)]
    projects.save({"id": pid, "title": "t", "status": "ready", "language": "hi", "options": {"script": "roman"},
                   "source": {"kind": "file", "path": "x", "duration": 60},
                   "clips": [{"id": "c1", "start": 0.8, "end": 2.3, "title": "t", "hook": "", "text": "old", "captions": {}}]})
    folder = projects.PROJECTS_DIR / pid
    (folder / "words.json").write_text(js.dumps(words), encoding="utf-8")
    projects._save_quiet(pid, [(2.05, 2.9)])
    got = projects.words_around(pid, "c1")
    assert [g["pause"] for g in got] == [False, True, False, True]
    assert all(g["w"].isascii() for g in got) and got[2]["from"] == 2.78 and got[1]["to"] == 2.4
    clip = projects.update_clip(pid, "c1", {"start": got[2]["from"], "end": got[3]["to"]})
    assert clip["text"] == "آج चलो" and clip["keep_until"] == clip["end"]    # a hand-made ending is respected
    projects.delete(pid)


# --------------------------------------------------------------------------- sentence-aware cuts, colours, clean joins

def test_hindi_cuts_need_a_finished_verb_not_just_a_pause():
    from app.highlights import _stops
    text = "अब आप तो घूमने जा रहे हैं इस जगह पर बहुत ठंड है तो चलो दो मिनट".split()
    words = [W(t, i * .4, i * .4 + .4) for i, t in enumerate(text)]
    pauses = [0.4] * len(words)                                   # a noisy video: short "pauses" everywhere
    ends = [text[i] for i in range(len(words)) if _stops(words, pauses, [0.0] * len(words), i)]
    assert ends == ["हैं"]                                         # not "रहे | हैं", "इस |", "है | तो" or "दो | मिनट"
    english = [W(t, i * .4, i * .4 + .4) for i, t in enumerate("we sold the tractor and bought a drill".split())]
    pauses = [0, 0, 0, .4, .4, 0, 0, .4]
    assert [i for i in range(8) if _stops(english, pauses, [0.0] * 8, i)] == [3, 7]


def test_last_check_moves_cuts_only_to_offered_places(monkeypatch):
    from app import highlights, llm
    text = "so yes. I sold the big tractor last year. My bill fell by half. Next we talk about the seeds".split()
    words = [W(t, i * .5, i * .5 + .45) for i, t in enumerate(text)]
    none = [0.0] * len(words)
    seen = []

    def fake(system, prompt, **k):
        seen.append(prompt)
        s = re.search(r"S(\d+): \(before: so yes\.\) >>> I sold", prompt).group(1)
        e = re.search(r"E(\d+): .*by half\. <<<", prompt).group(1)
        return {"clips": [{"clip": 0, "start": f"S{s}", "end": int(e)}, {"clip": 7, "start": 0, "end": 0}]}, "gemini"
    monkeypatch.setattr(llm, "ask_json", fake)
    c = {"w0": 4, "w1": 11, "title": "t"}                          # "big ... fell"
    highlights.check_cuts([c], words, none, none, 4, 12)
    assert (text[c["w0"]], text[c["w1"]]) == ("I", "half.")
    c = {"w0": 4, "w1": 11, "title": "t"}
    highlights.check_cuts([c], words, none, none, 1, 1)            # would break the length limit: nothing changes
    assert (c["w0"], c["w1"]) == (4, 11)

    def busy(*a, **k):
        raise llm.LLMError("busy")
    monkeypatch.setattr(llm, "ask_json", busy)
    highlights.check_cuts([c], words, none, none, 4, 12)
    assert (c["w0"], c["w1"]) == (4, 11)


def _colour_at(video: Path, x: int, y: int) -> list[int]:
    import subprocess
    from app.config import FFMPEG
    out = subprocess.run([FFMPEG, "-v", "error", "-i", str(video), "-vf",
                          f"scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24,crop=8:8:{x}:{y},scale=1:1",
                          "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return list(out[:3])


def test_blurred_background_keeps_its_colour_on_graphics_card_frames(tmp_path):
    """Frames from the card are nv12; FFmpeg's blur turns those green unless they are converted first."""
    import subprocess
    from app.config import FFMPEG
    from app.render import layout_chain
    for fmt in ("yuv420p", "nv12"):
        out = tmp_path / f"{fmt}.mp4"
        graph = f"[0:v]format={fmt}[x];" + layout_chain({"layout": "fit"}, "x", "lay", 540, 960) + ";[lay]format=yuv420p[v]"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "color=0xC04020:s=640x360:d=0.2", "-filter_complex", graph,
                        "-map", "[v]", "-c:v", "libx264", "-crf", "8", "-colorspace", "bt709", str(out)], check=True)
        r, g, b = _colour_at(out, 60, 60)
        assert r > 120 and g < 80 and b < 70, (fmt, r, g, b)


def test_phone_hdr_keeps_its_colours(tmp_path):
    import subprocess
    from app import media
    from app.config import FFMPEG
    if not media._can_tonemap():
        pytest.skip("this FFmpeg has no zscale")
    src = tmp_path / "phone.mp4"
    made = subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "color=0xE02020:s=640x360:r=25:d=0.6,format=gbrpf32le",
                           "-vf", "zscale=pin=709:tin=bt709:min=gbr:rin=pc:p=2020:t=arib-std-b67:m=2020_ncl:r=tv:npl=203,format=yuv420p10le",
                           "-c:v", "libx265", "-x265-params", "log-level=error", "-color_primaries", "bt2020",
                           "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", str(src)], capture_output=True)
    if made.returncode:
        pytest.skip("this FFmpeg can't make HDR test video")
    assert media.is_hdr(str(src)) and not media.is_hdr("https://example.com/v.mp4")
    got = {}
    for hdr in (True, False):
        out = render(video_src=str(src), audio_src=None, start=0, end=0.6, plan={"layout": "fit", "hdr": hdr}, ass_path=None,
                     out_path=tmp_path / f"{hdr}.mp4", workdir=tmp_path, quality="preview", resolution="540")
        r, g, b = _colour_at(out, 270, 480)
        got[hdr] = r - (g + b) / 2
    assert got[True] > 150 and got[True] > got[False] + 30         # a strong red again, not a greyish one


def test_jump_cuts_do_not_click(tmp_path):
    """Cutting a tone mid-wave leaves a jump in the sound; the joins are faded for a few milliseconds."""
    import subprocess
    from app.config import FFMPEG
    src = tmp_path / "tone.mp4"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=320x180:r=25:d=4", "-f", "lavfi", "-i",
                    "sine=100:r=48000:d=4", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True)
    out = render(video_src=str(src), audio_src=str(src), start=0, end=4, plan={"layout": "fit"}, ass_path=None, loudnorm=False,
                 out_path=tmp_path / "o.mp4", workdir=tmp_path, quality="preview", resolution="540",
                 edit={"segments": [(0.0, 1.0025), (1.5, 2.5075), (3.0, 3.8)]})
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)[4800:-4800]
    smooth = np.abs(np.diff(x[:9600])).max()
    assert np.abs(np.diff(x)).max() < 2.5 * smooth


def test_decoding_on_the_card_is_only_used_with_its_encoder():
    from app.render import _DECODE, _decode_with
    args = [_DECODE, "-ss", "1", "-i", "a.mp4", "-i", "b.m4a"]
    assert _decode_with(args, "nvenc") == ["-hwaccel", "cuda", "-ss", "1", "-i", "a.mp4", "-i", "b.m4a"]
    assert _decode_with(args, "x264") == args[1:]


def test_cropped_web_videos_are_read_from_a_bigger_stream(monkeypatch):
    from app import projects, youtube
    plan = {"layout": "crop", "crop_w": 608, "crop_h": 1080, "pieces": [(0, 5, 300.0, 300.0)]}
    monkeypatch.setattr(youtube, "stream_urls", lambda url, q: {"video": q, "headers": {"a": "b"}, "width": 2560, "height": 1440})
    video, headers, bigger = projects._other_stream({"url": "u"}, "sharp", "small", None, 1920, 1080, plan)
    assert video == "sharp" and headers == {"a": "b"} and bigger["crop_h"] == 1440 and bigger["pieces"][0][2] == 400.0

    def refuse(url, q):
        raise youtube.YouTubeError("no")
    monkeypatch.setattr(youtube, "stream_urls", refuse)
    assert projects._other_stream({"url": "u"}, "sharp", "small", None, 1920, 1080, plan) == ("small", None, plan)


def test_clips_do_not_end_on_half_a_thought():
    from app.highlights import _choices, _stops
    text = "फिर जो पानी है वह बचा रहेगा थर्ड पंछी जाता है क्योंकि बीज गिरता है फॉर्थ धूप".split()
    words = [W(t, i * .4, i * .4 + .4) for i, t in enumerate(text)]
    none = [0.0] * len(words)
    ends = [text[i - 1] + " " + text[i] for i in range(1, len(words)) if _stops(words, none, none, i)]
    assert ends == ["गिरता है"]                       # not "जो पानी है |" and not "जाता है | क्योंकि"
    text = "We talk. It is like. a dream. Why does it work? Because roots grow. Next topic".split()
    words = [W(t, i * .4, i * .4 + .4) for i, t in enumerate(text)]
    none = [0.0] * len(words)
    assert [text[i] for i in _choices(words, none, none, 9, True)] == ["talk.", "dream.", "grow."]


def test_long_checks_are_asked_in_batches(monkeypatch):
    from app import highlights, llm
    words = [W(f"word{i}{'.' if i % 9 == 8 else ''}".capitalize(), i * .5, i * .5 + .45) for i in range(900)]
    none, sizes = [0.0] * 900, []

    def fake(system, prompt, **k):
        sizes.append(len(prompt))
        if len(sizes) == 1:
            raise llm.LLMError("busy")                 # one batch failing must not cost the others
        return {"clips": [{"clip": int(n), "start": 0, "end": 0} for n in re.findall(r"CLIP (\d+):", prompt)]}, "groq"
    monkeypatch.setattr(llm, "ask_json", fake)
    cands = [{"w0": 100 * i + 40, "w1": 100 * i + 90, "title": "t"} for i in range(8)]
    before = [dict(c) for c in cands]
    highlights.check_cuts(cands, words, none, none, 10, 60)
    assert len(sizes) > 1 and max(sizes) < 14_000
    assert cands[0] == before[0] and cands[-1] != before[-1]


def test_one_long_take_is_played_through_not_chopped_up():
    from app.action import pick_reels
    hist = np.ones(64) / 64
    take = [{"a": 10.0 * i + 1, "b": 10.0 * i + 9, "score": s, "hist": hist, "shot": (0.0, 80.0)}
            for i, s in enumerate((.3, .4, .5, .9, .8, .7, .3, .2))]
    reel = pick_reels(take, min_len=20, max_len=40, max_clips=1, duration=80)[0]
    (a, b), = reel["parts"]
    assert 20 <= b - a <= 40 and a <= 31 and b >= 49 and reel["length"] == round(b - a, 2)
    # several takes: neighbours from the same take are joined, real cuts stay
    shots = [{"a": 0.0, "b": 8.0, "score": .5, "hist": hist, "shot": (0.0, 17.0)},
             {"a": 8.4, "b": 16.4, "score": .5, "hist": hist, "shot": (0.0, 17.0)},
             {"a": 20.0, "b": 28.0, "score": .9, "hist": hist, "shot": (19.7, 28.2)}]
    reel = pick_reels(shots, min_len=20, max_len=40, max_clips=1, duration=60)[0]
    assert reel["parts"] == [[20.0, 28.0], [0.0, 16.4]]
