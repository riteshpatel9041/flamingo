"""Make pip-installed CUDA libraries visible to CTranslate2 (local Whisper) on Windows."""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path

log = logging.getLogger("flamingo")
_handles = []


def register_cuda_dlls() -> None:
    roots = {Path(sysconfig.get_paths()["purelib"]), Path(sysconfig.get_paths()["platlib"])}
    for root in roots:
        for bin_dir in (root / "nvidia").glob("*/bin"):
            d = str(bin_dir)
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                try:
                    _handles.append(os.add_dll_directory(d))
                except OSError:
                    continue
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


register_cuda_dlls()


@lru_cache(maxsize=1)
def cuda_whisper_ok() -> bool:
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() < 1:
            return False
    except Exception:
        return False
    if sys.platform != "win32":
        return True
    try:
        ctypes.WinDLL("cublas64_12.dll")
        ctypes.WinDLL("cudnn64_9.dll")
        return True
    except OSError:
        log.info("CUDA libraries not found; local Whisper will use the CPU.")
        return False


@lru_cache(maxsize=1)
def gpu_name() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None
