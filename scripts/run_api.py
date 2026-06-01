"""Launch the FastAPI backend.

    .\\.venv\\Scripts\\python.exe scripts\\run_api.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn  # noqa: E402

from backend.utils.settings import get_settings  # noqa: E402

if __name__ == "__main__":
    s = get_settings()
    uvicorn.run("backend.api.app:app", host=s.api_host, port=s.api_port, reload=False)
