#!/usr/bin/env python3
"""Build a shared query id set (mix of random / weak / rare)."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n_all", type=int, default=3000)
    ap.add_argument("--n_weak", type=int, default=2000)
    ap.add_argument("--n_rare", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    y = np.load(args.data_dir / "labels.npy")
    weak = np.load(args.run_dir / "weak_mask.npy").astype(bool)
    n = y.shape[0]
    counts = Counter(y.tolist())
    thr = float(np.quantile(list(counts.values()), 0.25))
    rare = np.array([counts[int(c)] <= thr for c in y])

    parts = [rng.choice(n, size=min(args.n_all, n), replace=False)]
    widx = np.where(weak)[0]
    ridx = np.where(rare)[0]
    if widx.size:
        parts.append(rng.choice(widx, size=min(args.n_weak, widx.size), replace=False))
    if ridx.size:
        parts.append(rng.choice(ridx, size=min(args.n_rare, ridx.size), replace=False))
    q = np.unique(np.concatenate(parts)).astype(np.int32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, q)
    print(
        f"wrote {args.out} nq={q.size} weak_in_q={weak[q].mean():.3f} "
        f"rare_in_q={rare[q].mean():.3f} rare_thr={thr:.0f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
