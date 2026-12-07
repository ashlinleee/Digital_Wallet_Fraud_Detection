"""Vercel entry point: exposes the FastAPI app from api/main.py."""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from api.main import app  # noqa: E402

__all__ = ["app"]
