#!/usr/bin/env python3
"""Build or open a union HNSW index (external label = global_id)."""
from __future__ import annotations

import argparse
from pathlib import Path

import hnswlib
import numpy as np

from .manifest import DEFAULT_DIM, DEFAULT_HEADROOM, DatasetEntry, Manifest, load_manifest, save_manifest
from .store import append_side_arrays, create_or_resize_Z


def create_index(dim: int, max_elements: int, M: int, ef_c: int, space: str = "l2") -> hnswlib.Index:
    idx = hnswlib.Index(space=space, dim=dim)
    idx.init_index(max_elements=max_elements, ef_construction=ef_c, M=M)
    idx.set_ef(max(ef_c, 50))
    return idx


def load_index(union_dir: Path, m: Manifest | None = None) -> hnswlib.Index:
    m = m or load_manifest(union_dir)
    idx = hnswlib.Index(space=m.space, dim=m.dim)
    path = Path(union_dir) / m.index_path
    idx.load_index(str(path), max_elements=m.max_elements)
    return idx


def save_index(union_dir: Path, idx: hnswlib.Index, m: Manifest) -> None:
    path = Path(union_dir) / m.index_path
    idx.save_index(str(path))


def ensure_capacity(idx: hnswlib.Index, m: Manifest, need_total: int) -> Manifest:
    if need_total <= m.max_elements:
        return m
    new_max = max(need_total, int(m.max_elements * 1.5) + 1)
    print(f"resizeIndex {m.max_elements} -> {new_max}", flush=True)
    idx.resize_index(new_max)
    m.max_elements = new_max
    return m


def add_vectors(
    idx: hnswlib.Index,
    Z: np.ndarray,
    global_ids: np.ndarray,
) -> None:
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    gids = np.asarray(global_ids, dtype=np.int64)
    idx.add_items(Z, gids)


def init_union(
    union_dir: Path,
    *,
    dim: int = DEFAULT_DIM,
    M: int = 16,
    ef_construction: int = 100,
    headroom: int = DEFAULT_HEADROOM,
    space: str = "l2",
) -> Manifest:
    union_dir = Path(union_dir)
    if (union_dir / "manifest.json").exists():
        raise FileExistsError(f"{union_dir} already has manifest.json")
    m = Manifest(
        dim=dim,
        space=space,
        M=M,
        ef_construction=ef_construction,
        max_elements=headroom,
        n_total=0,
        next_global_id=0,
    )
    save_manifest(union_dir, m)
    idx = create_index(dim, headroom, M, ef_construction, space)
    save_index(union_dir, idx, m)
    print(f"init union {union_dir} dim={dim} max_elements={headroom}", flush=True)
    return m


def ingest_shard(
    union_dir: Path,
    shard_dir: Path,
    *,
    dataset_id: str | None = None,
) -> Manifest:
    """Append one prepared shard into the union (build or dynamic add)."""
    union_dir = Path(union_dir)
    shard_dir = Path(shard_dir)
    m = load_manifest(union_dir)
    meta = json_load(shard_dir / "shard_meta.json")
    ds_id = dataset_id or meta["dataset_id"]
    if m.has_dataset(ds_id):
        raise ValueError(f"dataset_id already in union: {ds_id}")
    if int(meta["dim"]) != m.dim:
        raise ValueError(f"shard dim {meta['dim']} != union dim {m.dim}")

    Z_new = np.load(shard_dir / "Z.npy").astype(np.float32, copy=False)
    n_new = int(Z_new.shape[0])
    labels = None
    if (shard_dir / "labels.npy").exists():
        labels = np.load(shard_dir / "labels.npy").astype(np.int32)

    g0 = m.next_global_id
    g1 = g0 + n_new
    need = g1
    idx = load_index(union_dir, m)
    m = ensure_capacity(idx, m, need)

    # grow Z store to final size and write new rows
    Z_mm = create_or_resize_Z(union_dir, m, need, copy_old=True)
    Z_mm[g0:g1] = Z_new
    Z_mm.flush()

    gids = np.arange(g0, g1, dtype=np.int64)
    add_vectors(idx, Z_new, gids)
    save_index(union_dir, idx, m)

    ds_code = len(m.datasets)
    local_ids = np.arange(n_new, dtype=np.int64)
    append_side_arrays(
        union_dir,
        dataset_codes=np.full(n_new, ds_code, dtype=np.int32),
        local_ids=local_ids,
        global_ids=gids,
        labels=labels,
    )

    entry = DatasetEntry(
        dataset_id=ds_id,
        source=str(meta.get("source", shard_dir)),
        n=n_new,
        global_start=g0,
        global_end=g1,
    )
    m.datasets.append(entry)
    m.n_total = need
    m.next_global_id = g1
    if m.max_elements < need:
        m.max_elements = need
    save_manifest(union_dir, m)
    print(
        f"ingested {ds_id}: n={n_new} global=[{g0},{g1}) n_total={m.n_total} "
        f"max_elements={m.max_elements}",
        flush=True,
    )
    return m


def json_load(path: Path) -> dict:
    import json

    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="create empty union with headroom")
    p_init.add_argument("--union_dir", type=Path, required=True)
    p_init.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p_init.add_argument("--M", type=int, default=16)
    p_init.add_argument("--ef_construction", type=int, default=100)
    p_init.add_argument("--headroom", type=int, default=DEFAULT_HEADROOM)

    p_add = sub.add_parser("add", help="ingest a prepared shard (also used for first dataset)")
    p_add.add_argument("--union_dir", type=Path, required=True)
    p_add.add_argument("--shard_dir", type=Path, required=True)
    p_add.add_argument("--dataset_id", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "init":
        init_union(
            args.union_dir,
            dim=args.dim,
            M=args.M,
            ef_construction=args.ef_construction,
            headroom=args.headroom,
        )
    elif args.cmd == "add":
        if not (args.union_dir / "manifest.json").exists():
            # convenience: auto-init from shard dim
            meta = json_load(args.shard_dir / "shard_meta.json")
            init_union(args.union_dir, dim=int(meta["dim"]))
        ingest_shard(args.union_dir, args.shard_dir, dataset_id=args.dataset_id)


if __name__ == "__main__":
    main()
