"""Memmap-backed vector store for the union index."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .manifest import Manifest, load_manifest


def z_memmap_path(union_dir: Path, m: Manifest | None = None) -> Path:
    m = m or load_manifest(union_dir)
    return Path(union_dir) / m.z_path


def open_Z(union_dir: Path, mode: str = "r") -> np.memmap:
    m = load_manifest(union_dir)
    path = z_memmap_path(union_dir, m)
    if m.n_total == 0:
        raise RuntimeError("union is empty")
    return np.memmap(path, dtype=np.float32, mode=mode, shape=(m.n_total, m.dim))


def create_or_resize_Z(
    union_dir: Path,
    m: Manifest,
    new_n: int,
    *,
    copy_old: bool = True,
) -> np.memmap:
    """Ensure Z.memmap has shape (new_n, dim). Grows by rewrite if needed."""
    union_dir = Path(union_dir)
    path = z_memmap_path(union_dir, m)
    if path.exists() and m.n_total > 0 and copy_old:
        old = np.memmap(path, dtype=np.float32, mode="r", shape=(m.n_total, m.dim))
        if new_n < m.n_total:
            raise ValueError("cannot shrink Z")
        if new_n == m.n_total:
            return np.memmap(path, dtype=np.float32, mode="r+", shape=(m.n_total, m.dim))
        tmp = path.with_suffix(".memmap.tmp")
        neu = np.memmap(tmp, dtype=np.float32, mode="w+", shape=(new_n, m.dim))
        neu[: m.n_total] = old[: m.n_total]
        neu.flush()
        del old, neu
        tmp.replace(path)
        return np.memmap(path, dtype=np.float32, mode="r+", shape=(new_n, m.dim))
    neu = np.memmap(path, dtype=np.float32, mode="w+", shape=(new_n, m.dim))
    return neu


def append_side_arrays(
    union_dir: Path,
    *,
    dataset_codes: np.ndarray,
    local_ids: np.ndarray,
    global_ids: np.ndarray,
    labels: np.ndarray | None = None,
) -> None:
    union_dir = Path(union_dir)

    def _cat(name: str, arr: np.ndarray, dtype):
        p = union_dir / name
        arr = np.asarray(arr, dtype=dtype)
        if p.exists():
            old = np.load(p)
            np.save(p, np.concatenate([old, arr]))
        else:
            np.save(p, arr)

    _cat("dataset_ids.npy", dataset_codes, np.int32)
    _cat("local_ids.npy", local_ids, np.int64)
    _cat("global_ids.npy", global_ids, np.int64)
    if labels is not None:
        _cat("labels.npy", labels, np.int32)


def export_dense_Z_npy(union_dir: Path, out_npy: Path | None = None) -> Path:
    """Export contiguous float32 Z.npy for C++ tools that cannot read memmap headers."""
    m = load_manifest(union_dir)
    Z = open_Z(union_dir, "r")
    out = Path(out_npy) if out_npy else Path(union_dir) / "Z.npy"
    np.save(out, np.asarray(Z, dtype=np.float32))
    return out
