#!/usr/bin/env python3
"""Shim: prefer installed package `hnsw_longtail.union.cli`."""
from __future__ import annotations

import sys


def main(argv=None):
    try:
        from hnsw_longtail.union.cli import main as _main
    except ImportError:
        # editable / in-repo without install: load sibling package path
        from pathlib import Path
        import importlib.util

        root = Path(__file__).resolve().parents[3] / "python"
        sys.path.insert(0, str(root))
        from hnsw_longtail.union.cli import main as _main
    return _main(argv)


if __name__ == "__main__":
    main()
