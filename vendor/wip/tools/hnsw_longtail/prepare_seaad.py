#!/usr/bin/env python3
"""Extract full SEA-AD X_scVI + labels (backed read, chunked)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default="/home/lk/wip/SEA-AD.h5ad")
    ap.add_argument("--out_dir", default="/home/lk/wip/outputs/seaad_full")
    ap.add_argument("--rep", default="X_scVI")
    ap.add_argument("--chunk", type=int, default=50000)
    args = ap.parse_args()

    import scanpy as sc

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.h5ad} backed...", flush=True)
    ad = sc.read_h5ad(args.h5ad, backed="r")
    n = ad.n_obs
    X = ad.obsm[args.rep]
    # may be ndarray or lazy
    if hasattr(X, "shape"):
        dim = int(X.shape[1])
    else:
        dim = int(np.asarray(X[:1]).shape[1])
    print(f"n={n} dim={dim} rep={args.rep}", flush=True)

    Z = np.empty((n, dim), dtype=np.float32)
    for s in range(0, n, args.chunk):
        e = min(s + args.chunk, n)
        block = np.asarray(X[s:e], dtype=np.float32)
        if block.ndim == 1:
            block = block.reshape(-1, dim)
        Z[s:e] = block
        if (s // args.chunk) % 5 == 0:
            print(f"  embed {e}/{n}", flush=True)

    ct = np.asarray(ad.obs["cell_type"].astype(str))
    names, labels = np.unique(ct, return_inverse=True)
    labels = labels.astype(np.int32)
    subclass = np.asarray(ad.obs["Subclass"].astype(str)) if "Subclass" in ad.obs else ct
    disease = np.asarray(ad.obs["disease"].astype(str)) if "disease" in ad.obs else np.array(["na"] * n)
    donor = np.asarray(ad.obs["donor_id"].astype(str)) if "donor_id" in ad.obs else np.array(["na"] * n)

    np.save(out / "Z.npy", Z)
    np.save(out / "labels.npy", labels)
    np.save(out / "label_names.npy", names)
    np.save(out / "subclass.npy", subclass)
    np.save(out / "disease.npy", disease)
    np.save(out / "donor.npy", donor)

    counts = Counter(labels.tolist())
    meta = {
        "n": int(n),
        "dim": int(dim),
        "n_classes": int(len(names)),
        "rep": args.rep,
        "source": str(args.h5ad),
        "class_counts": {str(names[i]): int(counts[i]) for i in range(len(names))},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out, "meta", meta["n"], meta["n_classes"], flush=True)


if __name__ == "__main__":
    main()
