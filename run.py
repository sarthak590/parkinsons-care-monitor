"""Simple one-command runner for local development: `python run.py`."""

import os
import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

# Ensure both this process and uvicorn's reloader subprocess find `pcm_app`
# even on macOS Python 3.13 where hidden `.venv` `.pth` files can be skipped.
existing_pythonpath = os.environ.get("PYTHONPATH", "")
if str(SRC_DIR) not in existing_pythonpath.split(os.pathsep):
    os.environ["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(SRC_DIR)
    )
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


if __name__ == "__main__":
    port = int(os.environ.get("APP_PORT", "8000"))
    uvicorn.run(
        "pcm_app.main:app",
        host="127.0.0.1",
        port=port,
        reload=True,
        reload_dirs=[str(SRC_DIR)],
        app_dir=str(SRC_DIR),
    )
