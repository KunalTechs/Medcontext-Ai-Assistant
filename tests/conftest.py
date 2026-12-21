"""Shared pytest configuration and path setup."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
AI_ENGINE_DIR = ROOT_DIR / "ai-engine"
BACKEND_DIR = ROOT_DIR / "backend"

for path in (AI_ENGINE_DIR, BACKEND_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
