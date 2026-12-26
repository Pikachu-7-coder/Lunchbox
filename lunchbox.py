"""Launch Lunchbox AI (Streamlit web app): python lunchbox.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "lunchbox" / "app.py"

# Prefer the dedicated SmolVLM venv: it holds torch + transformers and loads
# the OCR model once, instead of starting a second heavy local service.
VENV_PY = Path.home() / "smolvlm-ocr" / "venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PY) if VENV_PY.exists() else sys.executable

if __name__ == "__main__":
    raise SystemExit(
        subprocess.call([PYTHON, "-m", "streamlit", "run", str(APP)], cwd=ROOT)
    )
