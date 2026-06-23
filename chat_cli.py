#!/usr/bin/env python3
"""Compatibility wrapper for legacy script usage."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_chat.cli import entrypoint  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(entrypoint())
