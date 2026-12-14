"""End-to-end: synthetic talking video -> transcribe (local Whisper) -> pick clips -> render 1080x1920.

Slow (downloads a small Whisper model on first run). Enable with:  set FLAMINGO_E2E=1
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("FLAMINGO_E2E") != "1", reason="set FLAMINGO_E2E=1 to run")

SCRIPT = (
    "Why do most people never save money? Here is the biggest mistake. They wait until the end of the month. "
    "Stop doing that. The secret is simple. Pay yourself first, the moment your salary arrives. "
    "Move ten percent into a separate account before you spend anything. "
    "Nobody talks about this, but it works because you never see that money. "
    "So remember, automate it once and forget about it. "
    "Now let me tell you a quick story about my friend. He earned a lot but saved nothing. "
    "Every month he said next month I will start. Five years later he had zero savings. "
    "Then he tried this one trick and in a single year he saved more than ever before. "
    "That's why the system matters more than the amount. Start small, start today. "
    "What is stopping you? Try it this month and see the difference for yourself."
)


class Ctx:
    def progress(self, pct, msg=None):
        if msg:
            print(f"  [{pct:5.1f}%] {msg}")

    def check_cancel(self):
        pass


def _make_video(tmp: Path) -> Path:
    from app.config import FFMPEG
    wav = tmp / "speech.wav"
    ps = (f"Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.Rate=0; $s.SetOutputToWaveFile('{wav}'); $s.Speak(\"{SCRIPT}\"); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)
    out = tmp / "talk.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
                    "-i", str(wav), "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows text-to-speech")
def test_full_pipeline(tmp_path):
    os.environ["FLAMINGO_LOCAL_WHISPER_MODEL"] = os.environ.get("FLAMINGO_TEST_MODEL", "base")
    from app import projects
    from app.media import probe

    video = _make_video(tmp_path)
    project = projects.create(str(video), {"language": "en", "length": "short", "max_clips": 3, "layout": "auto"})
    projects.analyse(Ctx(), project["id"])
    project = projects.load(project["id"])
    assert project["status"] == "ready", project.get("error")
    assert project["clips"], "no clips found"
    clip = project["clips"][0]
    print("  top clip:", clip["title"], clip["start"], clip["end"], clip["score"])

    result = projects.render_clip(Ctx(), project["id"], clip["id"])
    from app.config import EXPORTS_DIR
    out = EXPORTS_DIR / project["id"] / result["file"]
    info = probe(str(out))
    assert (info["width"], info["height"]) == (1080, 1920)
    assert info["has_audio"]
    assert abs(info["duration"] - (clip["end"] - clip["start"])) < 1.0
