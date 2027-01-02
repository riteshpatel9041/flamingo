"""Final 1080x1920 render: crop/fit + captions + loudness normalisation, encoded on the GPU (NVENC)
with an automatic CPU (x264) fallback."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import FFMPEG, FONTS_DIR, load_settings
from app.media import MediaError, input_args, nvenc_available, probe, require_ffmpeg, stop_process
from app.reels import zoom_expr
from app.reframe import crop_x_expr

log = logging.getLogger("flamingo")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OUT_W, OUT_H = 1080, 1920
SIZES = {"1080": (1080, 1920), "720": (720, 1280), "540": (540, 960)}  # 540: quick preview
# (NVENC cq, x264 crf, max bitrate). Shorts/Reels/TikTok re-encode uploads to ~4-6 Mbps, so more is wasted.
QUALITY = {"high": (21, 20, "10M"), "balanced": (25, 23, "8M"), "small": (29, 27, "3500K"),
           "preview": (30, 28, "2500K")}  # quick preview: fastest encoder settings

INTRO = 0.1  # seconds the cover shows as the first frame
SOFT_START, SOFT_END = 0.05, 0.08  # the whole clip's sound comes in and goes out this gently
LOUDNESS, PEAK = -14.0, -1.5  # target level (LUFS) and highest peak (dBTP)
FADE = 0.008  # sound fades this long on both sides of a cut: too short to hear, long enough to avoid a click
# HDR (most new phones record it) squeezed into normal colours; shown as it is, it looks grey and washed out
TONEMAP = ("zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p,")


def layout_chain(plan: dict, src: str, out: str, out_w: int = OUT_W, out_h: int = OUT_H, shift: float = 0.0) -> str:
    """9:16 framing for one input. `shift`: the input starts this many seconds into the clip.
    `plan["hdr"]`: the source is HDR (colours are converted after scaling, on fewer pixels)."""
    layout = plan.get("layout", "fit")
    tone = TONEMAP if plan.get("hdr") else ""
    if layout == "crop":
        pieces = [(t0 - shift, t1 - shift, x0, x1) for t0, t1, x0, x1 in plan["pieces"]]
        x = crop_x_expr(pieces)
        return (f"[{src}]crop=w={plan['crop_w']}:h={plan['crop_h']}:x='{x}':y=0,"
                f"scale={out_w}:{out_h}:flags=lanczos:out_range=tv,{tone}setsar=1[{out}]")
    if layout == "vertical":
        return (f"[{src}]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos:out_range=tv,"
                f"{tone}pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[{out}]")
    # Fit over a blurred copy of itself. The blur needs yuv420p: with the graphics card's nv12 frames it turns green.
    return (f"[{src}]split=2[{out}_b][{out}_f];"
            f"[{out}_b]scale=270:480:force_original_aspect_ratio=increase:out_range=tv,crop=270:480,{tone}format=yuv420p,"
            f"boxblur=10:2,eq=brightness=-0.08,scale={out_w}:{out_h}:flags=bilinear,setsar=1[{out}_bg];"
            f"[{out}_f]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos:out_range=tv,"
            f"{tone}setsar=1[{out}_fg];[{out}_bg][{out}_fg]overlay=(W-w)/2:(H-h)/2[{out}]")


def video_filter(plan: dict, ass_name: str | None, out_w: int = OUT_W, out_h: int = OUT_H) -> str:
    """Plain clip (no Reels edits): framing + captions."""
    chain = layout_chain(plan, "0:v", "lay", out_w, out_h)
    tail = f",ass={ass_name}:fontsdir=fonts" if ass_name else ""
    return chain + f";[lay]null{tail},format=yuv420p[v]"


def build_graph(*, plan: dict, ass_name: str | None, out_w: int, out_h: int, edit: dict,
                v_main: str, a_main: str | None, v_cold: str | None, a_cold: str | None,
                music: str | None) -> str:
    """The whole FFmpeg graph: framing -> cuts (+ cold open) -> punch-in zoom -> captions -> progress bar,
    and audio: the same cuts -> loudness -> optional ducked music. Outputs [v] and (with audio) [a]."""
    segs, cold = edit["segments"], edit.get("cold")
    g = [layout_chain(plan, v_main, "lay", out_w, out_h)]
    n = len(segs)
    g.append(f"[lay]split={n}" + "".join(f"[vs{i}]" for i in range(n)) if n > 1 else "[lay]null[vs0]")
    if a_main:
        g.append(f"[{a_main}]asplit={n}" + "".join(f"[as{i}]" for i in range(n)) if n > 1 else f"[{a_main}]anull[as0]")
    parts = []

    def soft(length: float) -> str:
        if n + bool(cold) < 2 or length < 4 * FADE:
            return ""
        return f",afade=t=in:d={FADE},afade=t=out:st={length - FADE:.3f}:d={FADE}"
    if cold and v_cold:
        clen = cold[1] - cold[0]
        g.append(layout_chain(plan, v_cold, "layc", out_w, out_h, shift=cold[0]))
        g.append(f"[layc]trim=duration={clen:.3f},setpts=PTS-STARTPTS[vc]")
        if a_main:
            g.append(f"[{a_cold}]atrim=duration={clen:.3f},asetpts=PTS-STARTPTS{soft(clen)}[ac]")
        parts.append(("vc", "ac"))
    for i, (a, b) in enumerate(segs):
        g.append(f"[vs{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
        if a_main:
            g.append(f"[as{i}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS{soft(b - a)}[a{i}]")
        parts.append((f"v{i}", f"a{i}"))
    if len(parts) > 1:
        ins = "".join(f"[{v}][{a}]" if a_main else f"[{v}]" for v, a in parts)
        g.append(f"{ins}concat=n={len(parts)}:v=1:a={1 if a_main else 0}[cv]" + ("[ca]" if a_main else ""))
    else:
        g.append(f"[{parts[0][0]}]null[cv]")
        if a_main:
            g.append(f"[{parts[0][1]}]anull[ca]")

    chain = "[cv]"
    if edit.get("zoom"):
        z = zoom_expr(edit["zoom"], edit.get("zoom_start", 0), edit.get("zoom_toggles", []))
        chain += (f"scale=w='ceil({out_w}*{z}/2)*2':h='ceil({out_h}*{z}/2)*2':eval=frame:flags=bicubic,"
                  f"crop={out_w}:{out_h}:(iw-ow)/2:(ih-oh)*0.4,")
    if ass_name:
        chain += f"ass={ass_name}:fontsdir=fonts,"
    if edit.get("bar"):
        bar_h = max(6, round(out_h * 0.006))
        g.append(f"color=c=0x{edit['bar'].lstrip('#')}:s={out_w}x{bar_h}:r=30[barsrc]")
        g.append(chain + "null[pre]")
        g.append(f"[pre][barsrc]overlay=x='-W+W*t/{max(0.5, edit['out_len']):.3f}':y=0:shortest=1,format=yuv420p[v]")
    else:
        g.append(chain + "format=yuv420p[v]")

    if a_main:
        norm = _level(edit)
        g.append(f"[ca]afade=t=in:d={SOFT_START},"
                 f"afade=t=out:st={max(0.0, edit['out_len'] - SOFT_END):.3f}:d={SOFT_END}[cs]")
        fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        if music:
            vol = edit.get("music_volume", 0.12)
            fade_at = max(0.0, edit["out_len"] - 1.2)
            g.append(f"[cs]{fmt},asplit=2[voice][key]")
            g.append(f"[{music}]{fmt},volume={vol:.3f},afade=t=out:st={fade_at:.2f}:d=1.2[mus]")
            g.append("[mus][key]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350[duck]")
            g.append(f"[voice][duck]amix=inputs=2:duration=first:normalize=0,{norm}{fmt}[a]")
        else:
            g.append(f"[cs]{norm}{fmt}[a]")
    elif music:  # a silent video: the music is all there is
        g.append(f"[{music}]{norm_fmt(edit)},afade=t=out:st={max(0.0, edit['out_len'] - 1.2):.2f}:d=1.2[a]")
    return ";".join(g)


def _level(edit: dict) -> str:
    """The filter that brings the sound to the target level. With a measured `edit["gain"]` the whole clip gets the same
    gain; loudnorm on its own guesses as it goes, so the level audibly drifts in the first seconds."""
    if not edit.get("loudnorm", True):
        return ""
    if edit.get("gain") is None:
        return f"loudnorm=I={LOUDNESS:g}:TP={PEAK:g}:LRA=11,"
    return f"volume={edit['gain']:.2f}dB,alimiter=limit={10 ** (PEAK / 20):.3f}:attack=5:release=80:level=0:latency=1,"


def measure_gain(src: str, ranges: list[tuple[float, float]]) -> float | None:
    """dB that bring these parts (seconds) of a local file to the target level; None when it can't be measured."""
    first, last = min(a for a, _ in ranges), max(b for _, b in ranges)
    keep = "+".join(f"between(t,{a - first:.3f},{b - first:.3f})" for a, b in ranges)
    res = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-ss", f"{first:.3f}", "-t", f"{last - first:.3f}", "-i", src,
                          "-vn", "-sn", "-af", f"aselect='{keep}',asetpts=N/SR/TB,ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, creationflags=_NO_WINDOW, text=True, encoding="utf-8", errors="replace")
    summary = res.stderr.rpartition("Summary:")[2]
    level, peak = (re.search(p, summary) for p in (r"I:\s+(-?[\d.]+) LUFS", r"Peak:\s+(-?[\d.]+) dBFS"))
    if res.returncode or not level or not peak or float(level[1]) < -60:  # silence: nothing to bring up
        return None
    # A few loud moments may be held down by the limiter, but not so much that everything sounds squashed.
    return round(min(LOUDNESS - float(level[1]), PEAK - float(peak[1]) + 9, 25), 2)


def norm_fmt(edit: dict) -> str:
    return _level(edit) + "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"


def join_graph(lengths: list[float], videos: list[str], audios: list[str] | None) -> str:
    """Several shots of the source, one input each, played one after another as [vin] (and [ain])."""
    g = []
    for i, n in enumerate(lengths):
        g.append(f"[{videos[i]}]trim=duration={n:.3f},setpts=PTS-STARTPTS,setsar=1[pv{i}]")
        if audios:  # tiny fades: no clicks where two shots meet
            g.append(f"[{audios[i]}]aresample=48000,atrim=duration={n:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d=0.05,afade=t=out:st={max(0.0, n - 0.05):.3f}:d=0.05[pa{i}]")
    pads = "".join(f"[pv{i}][pa{i}]" if audios else f"[pv{i}]" for i in range(len(lengths)))
    g.append(f"{pads}concat=n={len(lengths)}:v=1:a={1 if audios else 0}[vin]" + ("[ain]" if audios else ""))
    return ";".join(g)


def _fetch_piece(src: str, headers: dict | None, at: float, length: float, folder: Path,
                 name: str = "cold_piece.mp4") -> str | None:
    """Copy a few seconds of a web video to a local file (near-lossless), checked for the full length."""
    out = folder / name
    for _ in range(3):
        out.unlink(missing_ok=True)
        res = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *input_args(src, headers),
                              "-ss", f"{at:.3f}", "-i", src, "-t", f"{length + 0.5:.3f}", "-an", "-c:v", "libx264",
                              "-preset", "ultrafast", "-crf", "12", str(out)],
                             capture_output=True, creationflags=_NO_WINDOW)
        if res.returncode == 0 and out.is_file():
            try:
                info = probe(str(out))
                if info["has_video"] and (info["video_duration"] or info["duration"]) >= length - 0.1:
                    return str(out)
            except MediaError:
                pass
    log.warning("Could not fetch a piece of the video first; reading it from the web during the export")
    return None


def ensure_fonts(workdir: Path) -> None:
    """Caption fonts next to the .ass files (FFmpeg runs with workdir as its folder)."""
    fonts = workdir / "fonts"
    if not fonts.is_dir():
        fonts.mkdir(parents=True, exist_ok=True)
        for f in FONTS_DIR.glob("*.[ot]tf"):
            shutil.copy2(f, fonts / f.name)


_DECODE = "<decode>"  # stands in the FFmpeg command where the way to decode a picture input goes


def _decode_with(inputs: list[str], encoder: str) -> list[str]:
    """Decode on the graphics card when it also encodes. FFmpeg itself falls back to the processor for formats the
    card can't read; the x264 retry doesn't touch the card at all."""
    hw = ["-hwaccel", "cuda"] if encoder == "nvenc" else []
    return [a for arg in inputs for a in (hw if arg == _DECODE else [arg])]


def _check_output(path: Path, dur: float, want_audio: bool) -> str:
    """FFmpeg can finish "successfully" after a web stream silently ends early; catch that here."""
    try:
        info = probe(str(path))
    except MediaError as exc:
        return str(exc)
    if not info["has_video"]:
        return "the export came out without video"
    if want_audio and not info["has_audio"]:
        return "the export came out without sound"
    if info["duration"] < min(dur * 0.9, dur - 0.5):
        return f"the export stopped early ({info['duration']:.1f} s of {dur:.1f} s)"
    if 0 < info["video_duration"] < dur - 1.0:
        return f"the picture stopped early ({info['video_duration']:.1f} s of {dur:.1f} s; the sound kept going)"
    return ""


def render(*, workdir: Path, **what) -> Path:
    """See _render. Pieces of a web video fetched for this export are deleted again, whatever happens."""
    with tempfile.TemporaryDirectory(prefix="pieces_", dir=workdir, ignore_cleanup_errors=True) as pieces:
        return _render(workdir=workdir, pieces_dir=Path(pieces), **what)


def _render(*, video_src: str, audio_src: str | None, start: float, end: float, plan: dict,
           ass_path: Path | None, out_path: Path, workdir: Path, headers: dict | None = None,
           loudnorm: bool = True, resolution: str = "1080", quality: str = "balanced",
           pieces_dir: Path, edit: dict | None = None, music_file: str | None = None, intro_image: Path | None = None,
           progress=lambda p, m: None) -> Path:
    """`edit` (Reels boost) = {"segments": [(a, b)], "cold": (a, b)|None, "zoom": level, "zoom_start",
    "zoom_toggles", "bar": "#rrggbb"|None, "music_volume", "out_len"}, times relative to `start`.
    `audio_src`: None when the video has no sound; the same path as `video_src` when it carries the sound.
    `edit["parts"]` = [(a, b)]: source ranges (absolute seconds) that together are the clip, in this order; the other
    times are then relative to the start of the first one.
    `intro_image`: shown for the first INTRO seconds (the cover as the video's own first frame)."""
    require_ffmpeg()
    edit = dict(edit or {})
    edit.setdefault("segments", [(0.0, round(end - start, 3))])
    span = max(b for _, b in edit["segments"])                 # source seconds actually needed
    cold = edit.get("cold")
    edit["out_len"] = dur = max(0.2, sum(b - a for a, b in edit["segments"]) + ((cold[1] - cold[0]) if cold else 0))
    edit["loudnorm"] = loudnorm
    if loudnorm and audio_src and Path(audio_src).is_file():
        edit["gain"] = measure_gain(audio_src, edit.get("parts") or [(start + a, start + b) for a, b in edit["segments"]])
    if ass_path:
        ensure_fonts(workdir)
    ass_name = None
    if ass_path:
        ass_name = ass_path.name
        if ass_path.parent.resolve() != workdir.resolve():
            shutil.copy2(ass_path, workdir / ass_name)

    unfinished = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
    inputs: list[str] = []

    def add(src: str, at: float, length: float, loop: bool = False, picture: bool = False) -> int:
        if picture:
            inputs.append(_DECODE)
        inputs.extend(input_args(src, headers if src in (video_src, audio_src) else None))
        if loop:
            inputs.extend(["-stream_loop", "-1"])
        else:
            inputs.extend(["-ss", f"{max(0.0, at):.3f}", "-t", f"{length + 0.5:.3f}"])
        inputs.extend(["-i", src])
        return inputs.count("-i") - 1

    separate_audio = bool(audio_src) and audio_src != video_src
    join, a_main = "", None
    parts = edit.get("parts")
    if parts:
        videos, audios, pieces = [], [], [None] * len(parts)
        if headers:  # web source: a few shots at a time, so the export itself reads local files
            progress(0, f"Fetching {len(parts)} shots...")
            with ThreadPoolExecutor(3) as pool:
                pieces = list(pool.map(lambda p: _fetch_piece(video_src, headers, p[1][0], p[1][1] - p[1][0], pieces_dir,
                                                              f"shot_{p[0]}.mp4"), enumerate(parts)))
            progress(0, None)
        for (a, b), piece in zip(parts, pieces):
            n = add(piece, 0.0, b - a, picture=True) if piece else add(video_src, a, b - a, picture=True)
            videos.append(f"{n}:v")
            if audio_src:
                audios.append(f"{add(audio_src, a, b - a)}:a" if separate_audio else f"{n}:a")
        join = join_graph([b - a for a, b in parts], videos, audios) + ";"
        v_main, a_main = "vin", "ain" if audio_src else None
    else:
        iv = add(video_src, start, span, picture=True)
        v_main = f"{iv}:v"
        if audio_src:
            a_main = f"{add(audio_src, start, span)}:a" if separate_audio else f"{iv}:a"
    v_cold = a_cold = None
    cold_src = video_src
    if cold and headers:  # web source: fetch the few cold-open seconds first, so the export needs one connection
        cold_src = _fetch_piece(video_src, headers, start + cold[0], cold[1] - cold[0], pieces_dir) or video_src
    if cold:
        ic = add(cold_src, start + cold[0] if cold_src == video_src else 0.0, cold[1] - cold[0], picture=True)
        v_cold = f"{ic}:v"
        if audio_src:
            a_cold = f"{add(audio_src, start + cold[0], cold[1] - cold[0])}:a" if separate_audio else f"{ic}:a"
    music = f"{add(music_file, 0, 0, loop=True)}:a" if music_file else None
    out_w, out_h = SIZES.get(str(resolution), SIZES["1080"])
    graph = join + build_graph(plan=plan, ass_name=ass_name, out_w=out_w, out_h=out_h, edit=edit, v_main=v_main,
                        a_main=a_main, v_cold=v_cold, a_cold=a_cold, music=music)
    if intro_image:
        inputs.extend(["-framerate", "30", "-loop", "1", "-t", f"{INTRO:.2f}", "-i", str(intro_image)])
        ii = inputs.count("-i") - 1
        graph = graph.replace("format=yuv420p[v]", "setsar=1,format=yuv420p[vm]")
        graph += (f";[{ii}:v]scale={out_w}:{out_h}:out_range=tv,setsar=1,format=yuv420p[vi];"
                  "[vi][vm]concat=n=2:v=1:a=0[v]")
        if a_main or music:
            graph = graph.replace(":d=1.2[a]", ":d=1.2[am]") if not a_main else graph
            graph = graph.replace("channel_layouts=stereo[a]", "channel_layouts=stereo[am]")
            graph += f";[am]adelay={int(INTRO * 1000)}:all=1[a]"
        dur += INTRO

    settings = load_settings()
    cq, crf, maxrate = QUALITY.get(quality, QUALITY["balanced"])
    bufsize = f"{int(float(maxrate[:-1]) * (1000 if maxrate.endswith('M') else 1)) * 3 // 2}K"
    encoders = (["nvenc"] if settings.get("use_nvenc", True) and nvenc_available() else []) + ["x264"]
    if headers:  # network source: a refused request (HTTP 403) is worth one more try with the same encoder
        encoders = [e for enc in encoders for e in (enc, enc)]
    last_err = ""
    for i, enc in enumerate(encoders):
        if i and encoders[i - 1] == enc and "403" not in last_err:
            continue  # the repeat is only for network refusals
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
               *_decode_with(inputs, enc), "-filter_complex", graph, "-map", "[v]", *(["-map", "[a]"] if a_main or music else []),
               "-t", f"{dur:.3f}"]
        fast = quality == "preview"
        if enc == "nvenc" and fast:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
                    "-maxrate", maxrate, "-bufsize", bufsize]
        elif enc == "nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
                    "-maxrate", maxrate, "-bufsize", bufsize, "-profile:v", "high",
                    "-spatial-aq", "1", "-temporal-aq", "1", "-rc-lookahead", "20"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "ultrafast" if fast else "veryfast", "-crf", str(crf), "-maxrate", maxrate,
                    "-bufsize", bufsize, "-profile:v", "high", "-threads", "4"]
        cmd += ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "128k" if fast else "160k", "-ar", "48000", "-movflags", "+faststart", str(unfinished)]
        progress(0, f"Rendering ({'GPU NVENC' if enc == 'nvenc' else 'CPU x264'})...")
        proc = subprocess.Popen(cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=_NO_WINDOW, text=True, encoding="utf-8", errors="replace")
        try:
            for line in proc.stdout:
                if line.startswith(("out_time_us=", "out_time_ms=")):
                    try:
                        t = int(line.split("=", 1)[1]) / 1_000_000
                    except ValueError:
                        continue
                    progress(min(99.0, 100 * t / dur), None)  # raises if the user cancelled
            err = proc.stderr.read()
            proc.wait()
        except BaseException:
            stop_process(proc, unfinished)  # cancelled: don't leave FFmpeg running
            raise
        if proc.returncode == 0 and unfinished.is_file() and unfinished.stat().st_size > 1000:
            problem = _check_output(unfinished, dur, want_audio=separate_audio)
            if not problem:
                unfinished.replace(out_path)  # only finished, checked files get the real name
                return out_path
            err = f"{problem} (HTTP 403 suspected: a web stream stopped early)" if headers else problem
        last_err = err.strip()[-1200:]
        log.warning("Render with %s failed: %s", enc, last_err)
        unfinished.unlink(missing_ok=True)
    raise MediaError(f"Render failed: {last_err}")


def save_cover(video: Path, out: Path, at: float) -> Path | None:
    """A JPG frame of the finished clip (with its top text and captions) to use as the Reel cover."""
    res = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, at):.2f}",
                          "-i", str(video), "-frames:v", "1", "-q:v", "3", str(out)],
                         capture_output=True, creationflags=_NO_WINDOW)
    return out if res.returncode == 0 and out.is_file() else None
