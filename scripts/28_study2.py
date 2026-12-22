#!/usr/bin/env python3
"""Entry point for the pre-registered Study 2 pipeline (src/bitter_lesson/study2).

Run isolated, so nothing in downloaded data directories can be imported:
    .venv/bin/python -I scripts/28_study2.py <command> ...      (see --help)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitter_lesson.study2.__main__ import main  # noqa: E402

if __name__ == "__main__":      # worker processes import this file
    sys.exit(main())
