import os
import sys
import tempfile
from pathlib import Path

# Isolated storage (fresh settings, no API keys) so tests never touch real projects or settings.
_tmp = tempfile.mkdtemp(prefix="flamingo_test_")
os.environ["FLAMINGO_STORAGE"] = _tmp
for _k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_BASE_URL"):
    os.environ.pop(f"FLAMINGO_{_k}", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
