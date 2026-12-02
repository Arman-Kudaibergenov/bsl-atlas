# -*- coding: utf-8 -*-
"""Shared test bootstrap: put the repo root on sys.path before any test module.

Several test files relied on their own sys.path.insert lines, which conflict
depending on collection order under a full run. One conftest does it once.
"""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
