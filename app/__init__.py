"""Flamingo: a lightweight, free, local AI clipper for English, Hindi and Hinglish videos."""

import os as _os

__version__ = "1.0.0"

# Must be set before huggingface_hub is imported anywhere (it reads them at import time).
# Plain resumable HTTPS model downloads: the "xet" transfer path can stall on some networks.
_os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
_os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
_os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
