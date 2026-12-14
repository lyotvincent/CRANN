#!/usr/bin/env python3
"""Search the union index; optional dataset_id filter + resolve metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .build import load_index
from .manifest import load_manifest
from .store import open_Z


def resolve_hits(
    union_dir: Path,
    global_ids: np.ndarray,
    dists: np.ndarray,
) -> list[dict]:
    m = load_manifest(union_dir)
    ds_codes = np.load(Path(union_dir) / "dataset_ids.npy")
    local_ids = np.load(Path(union_dir) / "local_ids.npy")
    # map global_id -> row (dense 0..n-1 in our scheme)
    out = []
    for gid, dist in zip(global_ids.tolist(), dists.tolist()):
        if gid < 0:
            continue
        row = int(gid)  # external label == row == global_id
        code = int(ds_codes[row])
        ds = m.datasets[code]
        out.append(
            {
                "global_id": int(gid),
                "distance": float(dist),
                "dataset_id": ds.dataset_id,
                "local_id": int(local_ids[row]),
                "dataset_code": code,
            }
        )
    return out


def search(
    union_dir: Path,
    query: np.ndarray,
    *,
    k: int = 15,
    ef: int = 64,
    dataset_ids: list[str] | None = None,
    overfetch: int = 5,
) -> list[dict]:
    """
    kNN search. If dataset_ids is set, over-fetch and filter until k matches
    (or exhaust candidates).
    """
    m = load_manifest(union_dir)
    q = np.ascontiguousarray(query, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    if q.shape[1] != m.dim:
        raise ValueError(f"query dim {q.shape[1]} != {m.dim}")

    idx = load_index(union_dir, m)
    idx.set_ef(ef)

    allow = None
    if dataset_ids:
        allow = {m.dataset_index(d) for d in dataset_ids}
        ds_codes = np.load(Path(union_dir) / "dataset_ids.npy")

    want = k if not allow else max(k * overfetch, k + 50)
    want = min(want, m.n_total)
    labels, dists = idx.knn_query(q, k=want)

    results = []
    for qi in range(q.shape[0]):
        hits = []
        for gid, dist in zip(labels[qi].tolist(), dists[qi].tolist()):
            gid = int(gid)
            if allow is not None:
                if ds_codes[gid] not in allow:
                    continue
            hits.append((gid, float(dist)))
            if len(hits) >= k:
                break
        gids = np.array([h[0] for h in hits], dtype=np.int64)
        ds = np.array([h[1] for h in hits], dtype=np.float64)
        results.append(resolve_hits(union_dir, gids, ds))
    return results if len(results) > 1 else results[0]


def search_from_global_ids(
    union_dir: Path,
    query_global_ids: np.ndarray,
    **kwargs,
) -> list[list[dict]]:
    Z = open_Z(union_dir, "r")
    q = np.asarray(Z[np.asarray(query_global_ids, dtype=np.int64)], dtype=np.float32)
    # batch
    m = load_manifest(union_dir)
    idx = load_index(union_dir, m)
    ef = kwargs.get("ef", 64)
    k = kwargs.get("k", 15)
    dataset_ids = kwargs.get("dataset_ids")
    overfetch = kwargs.get("overfetch", 5)
    idx.set_ef(ef)
    allow = None
    ds_codes = None
    if dataset_ids:
        allow = {m.dataset_index(d) for d in dataset_ids}
        ds_codes = np.load(Path(union_dir) / "dataset_ids.npy")
    want = k if not allow else max(k * overfetch, k + 50)
    want = min(want, m.n_total)
    labels, dists = idx.knn_query(q, k=want)
    out = []
    for qi, qgid in enumerate(query_global_ids):
        hits = []
        for gid, dist in zip(labels[qi].tolist(), dists[qi].tolist()):
            gid = int(gid)
            if gid == int(qgid):
                continue
            if allow is not None and ds_codes[gid] not in allow:
                continue
            hits.append((gid, float(dist)))
            if len(hits) >= k:
                break
        gids = np.array([h[0] for h in hits], dtype=np.int64)
        ds = np.array([h[1] for h in hits], dtype=np.float64)
        out.append(resolve_hits(union_dir, gids, ds))
    return out


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--union_dir", type=Path, required=True)
    ap.add_argument("--query_global_id", type=int, default=-1)
    ap.add_argument("--query_npy", type=Path, default=None, help="float32 [d] or [1,d]")
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--ef", type=int, default=64)
    ap.add_argument("--dataset_ids", nargs="*", default=None, help="optional filter")
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.query_npy:
        q = np.load(args.query_npy).astype(np.float32)
        hits = search(args.union_dir, q, k=args.k, ef=args.ef, dataset_ids=args.dataset_ids)
    elif args.query_global_id >= 0:
        hits = search_from_global_ids(
            args.union_dir,
            np.array([args.query_global_id], dtype=np.int64),
            k=args.k,
            ef=args.ef,
            dataset_ids=args.dataset_ids,
        )[0]
    else:
        raise SystemExit("need --query_global_id or --query_npy")

    text = json.dumps(hits, indent=2)
    print(text)
    if args.out_json:
        args.out_json.write_text(text)


if __name__ == "__main__":
    main()
