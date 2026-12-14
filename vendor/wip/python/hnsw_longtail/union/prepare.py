#!/usr/bin/env python3
"""Prepare a single-dataset shard (X_pca, default 50-d) for union ingest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .manifest import DEFAULT_DIM


def load_x_pca(h5ad: Path, rep: str, dim: int, chunk: int = 50000) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import scanpy as sc

    ad = sc.read_h5ad(h5ad, backed="r")
    if rep not in ad.obsm:
        raise KeyError(f"{h5ad} missing obsm['{rep}']. keys={list(ad.obsm.keys())}")
    X = ad.obsm[rep]
    n, d = int(X.shape[0]), int(X.shape[1])
    if d != dim:
        raise ValueError(
            f"{h5ad} {rep} has dim={d}, union requires dim={dim}. "
            "Align embeddings first (same PCA / model)."
        )
    Z = np.empty((n, dim), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Z[s:e] = np.asarray(X[s:e], dtype=np.float32)

    label_key = "cell_type" if "cell_type" in ad.obs else ad.obs.columns[0]
    raw = np.asarray(ad.obs[label_key].astype(str))
    names, codes = np.unique(raw, return_inverse=True)
    return Z, codes.astype(np.int32), [str(x) for x in names]


def prepare_from_npy(z_npy: Path, labels_npy: Path | None, dim: int) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    Z = np.load(z_npy).astype(np.float32, copy=False)
    if Z.ndim != 2 or Z.shape[1] != dim:
        raise ValueError(f"{z_npy} shape {Z.shape}, expect [n,{dim}]")
    labels = None
    names: list[str] = []
    if labels_npy and Path(labels_npy).exists():
        labels = np.load(labels_npy).astype(np.int32)
        names = [str(i) for i in range(int(labels.max()) + 1)]
    return Z, labels, names


def write_shard(out_dir: Path, dataset_id: str, Z: np.ndarray, labels: np.ndarray | None, names: list[str], source: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "Z.npy", Z)
    if labels is not None:
        np.save(out_dir / "labels.npy", labels)
        (out_dir / "label_names.json").write_text(json.dumps(names, indent=2))
    meta = {
        "dataset_id": dataset_id,
        "source": source,
        "n": int(Z.shape[0]),
        "dim": int(Z.shape[1]),
        "rep": "X_pca",
    }
    (out_dir / "shard_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote shard {out_dir} n={Z.shape[0]} dim={Z.shape[1]} id={dataset_id}", flush=True)


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset_id", required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--h5ad", type=Path, default=None)
    ap.add_argument("--z_npy", type=Path, default=None)
    ap.add_argument("--labels_npy", type=Path, default=None)
    ap.add_argument("--rep", default="X_pca")
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM)
    ap.add_argument("--max_rows", type=int, default=0, help="optional subsample for smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--row_start", type=int, default=0, help="slice start (inclusive)")
    ap.add_argument("--row_end", type=int, default=0, help="slice end exclusive; 0=all")
    args = ap.parse_args(argv)

    if args.h5ad:
        Z, labels, names = load_x_pca(args.h5ad, args.rep, args.dim)
        source = str(args.h5ad)
    elif args.z_npy:
        Z, labels, names = prepare_from_npy(args.z_npy, args.labels_npy, args.dim)
        source = str(args.z_npy)
    else:
        raise SystemExit("need --h5ad or --z_npy")

    s = args.row_start
    e = args.row_end if args.row_end > 0 else Z.shape[0]
    Z = Z[s:e]
    if labels is not None:
        labels = labels[s:e]

    if args.max_rows > 0 and Z.shape[0] > args.max_rows:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(Z.shape[0], size=args.max_rows, replace=False))
        Z = Z[idx]
        if labels is not None:
            labels = labels[idx]

    write_shard(args.out_dir, args.dataset_id, Z, labels, names, source)


if __name__ == "__main__":
    main()
