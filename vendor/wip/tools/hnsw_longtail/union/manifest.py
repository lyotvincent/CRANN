"""Shim → hnsw_longtail.union.manifest"""
from __future__ import annotations
import sys
from pathlib import Path
_root = Path(__file__).resolve().parents[3] / "python"
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from hnsw_longtail.union.manifest import *  # noqa: F403
