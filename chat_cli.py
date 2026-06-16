#!/usr/bin/env python3
"""Compatibility wrapper for legacy script usage."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_chat.cli import entrypoint

if __name__ == "__main__":
    raise SystemExit(entrypoint())
