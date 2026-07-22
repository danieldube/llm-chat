#!/usr/bin/env python3
"""Compatibility wrapper for legacy script usage."""

# The path bootstrap must precede the package import so this legacy wrapper works
# without installation. Duplicate-code is reported here for similarities elsewhere.
# pylint: disable=wrong-import-position,duplicate-code

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_chat.cli import entrypoint  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(entrypoint())
