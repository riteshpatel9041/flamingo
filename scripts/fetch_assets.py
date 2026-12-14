"""Download the two small free assets Flamingo uses (run by setup.bat):

* YuNet face detector (OpenCV Zoo, MIT licence) ~230 KB
* Noto Sans Devanagari Bold (SIL Open Font Licence) for Hindi captions
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
ASSETS = [
    (ROOT / "assets/models/face_detection_yunet_2023mar.onnx",
     ["https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
      "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"]),
    (ROOT / "assets/fonts/NotoSansDevanagari-Bold.ttf",
     ["https://github.com/notofonts/notofonts.github.io/raw/main/fonts/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Bold.ttf",
      "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Bold.ttf"]),
]


def main() -> int:
    failed = 0
    for target, urls in ASSETS:
        if target.is_file() and target.stat().st_size > 10_000:
            print(f"  ok   {target.name} (already present)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        for url in urls:
            try:
                r = httpx.get(url, follow_redirects=True, timeout=60)
                if r.status_code == 200 and len(r.content) > 10_000:
                    target.write_bytes(r.content)
                    print(f"  got  {target.name} ({len(r.content) // 1024} KB, sha256 {hashlib.sha256(r.content).hexdigest()[:12]})")
                    break
            except httpx.HTTPError:
                continue
        else:
            failed += 1
            print(f"  FAIL {target.name}: could not download (Flamingo still works; see README)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
