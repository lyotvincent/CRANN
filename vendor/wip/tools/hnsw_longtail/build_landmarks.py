#!/usr/bin/env python3
"""Build landmarks for multi-entry (uses weak_mask/score from patch stage)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def class_medoids(Z: np.ndarray, y: np.ndarray, per_class: int) -> np.ndarray:
    ids = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if idx.size == 0:
            continue
        mu = Z[idx].mean(axis=0)
        d2 = np.sum((Z[idx] - mu) ** 2, axis=1)
        take = min(per_class, idx.size)
        pick = idx[np.argpartition(d2, take - 1)[:take]]
        ids.append(pick)
    return np.unique(np.concatenate(ids)).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="dir with Z.npy labels.npy")
    ap.add_argument("--run_dir", required=True, help="dir with weak_mask.npy weak_score.npy")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data_dir)
    run = Path(args.run_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    Z = np.load(data / "Z.npy", mmap_mode="r")
    y = np.load(data / "labels.npy")
    weak = np.load(run / "weak_mask.npy").astype(bool)
    score = np.load(run / "weak_score.npy")

    n_classes = int(y.max()) + 1
    per = max(1, args.n // (2 * max(n_classes, 1)))
    strat = class_medoids(np.asarray(Z), y, per)

    weak_idx = np.where(weak)[0]
    if weak_idx.size == 0:
        weak_idx = np.argsort(-score)[: args.n]
    else:
        # prefer high weak_score among weak
        ord_ = weak_idx[np.argsort(-score[weak_idx])]
        weak_pick = ord_[: min(args.n, ord_.size)]
        if weak_pick.size < args.n // 2:
            extra = np.argsort(-score)[: args.n]
            weak_pick = np.unique(np.concatenate([weak_pick, extra]))[: args.n]
        weak_idx = weak_pick.astype(np.int32)

    hybrid = np.unique(np.concatenate([strat, weak_idx.astype(np.int32)]))
    if hybrid.size > args.n:
        # keep all strat, fill rest from weak by score
        rest = [i for i in hybrid if i not in set(strat.tolist())]
        rest = sorted(rest, key=lambda i: -float(score[i]))
        need = args.n - strat.size
        hybrid = np.unique(np.concatenate([strat, np.array(rest[: max(0, need)], dtype=np.int32)]))

    random = rng.choice(Z.shape[0], size=min(args.n, Z.shape[0]), replace=False).astype(np.int32)

    np.save(out / "landmarks_stratified.npy", strat.astype(np.int32))
    np.save(out / "landmarks_weak.npy", weak_idx.astype(np.int32))
    np.save(out / "landmarks_hybrid.npy", hybrid.astype(np.int32))
    np.save(out / "landmarks_random.npy", random)
    print(
        f"wrote landmarks -> {out} strat={strat.size} weak={weak_idx.size} "
        f"hybrid={hybrid.size} random={random.size}",
        flush=True,
    )


if __name__ == "__main__":
    main()
