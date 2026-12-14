#!/usr/bin/env python3
"""
Rich combined evaluation: patch × multi-entry on a prepared dataset.

Metrics (per config):
  recall_all / recall_rare / recall_weak
  find_rare / find_weak
  purity_celltype (+ macro) / subclass / disease / donor
  purity on rare & weak query slices
  neighbor_label_entropy
  hard_rate / qps (if present)
  deltas vs (baseline, single)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np


def exact_topk(Z, q_idx, k, batch=32):
    X = np.asarray(Z, dtype=np.float32)
    nq = len(q_idx)
    out = np.empty((nq, k), dtype=np.int32)
    x2 = np.sum(X * X, axis=1)
    for s in range(0, nq, batch):
        e = min(s + batch, nq)
        Q = X[q_idx[s:e]]
        d2 = np.sum(Q * Q, axis=1, keepdims=True) + x2[None, :] - 2.0 * (Q @ X.T)
        for t, qi in enumerate(q_idx[s:e]):
            d2[t, qi] = np.inf
        part = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(e - s)[:, None]
        out[s:e] = part[rows, np.argsort(d2[rows, part], axis=1)]
        if s % (batch * 20) == 0:
            print(f"  exact {e}/{nq}", flush=True)
    return out


def recall_at(approx, exact):
    k = exact.shape[1]
    return float(
        np.mean([len(set(approx[i].tolist()) & set(exact[i].tolist())) / k for i in range(len(exact))])
    )


def findability(approx, exact, mask):
    hit = tot = 0
    for i in range(len(exact)):
        et = [int(x) for x in exact[i] if mask[int(x)]]
        if not et:
            continue
        a = set(int(x) for x in approx[i])
        tot += len(et)
        hit += sum(1 for x in et if x in a)
    return (float(hit / tot) if tot else None), tot


def purity(nbrs, attr, q_idx):
    out = np.zeros(len(q_idx))
    for i, qi in enumerate(q_idx):
        v = nbrs[i][nbrs[i] >= 0]
        if v.size:
            out[i] = (attr[v] == attr[qi]).mean()
    return out


def macro_purity(pur, y, q_idx):
    vals = []
    yq = y[q_idx]
    for c in np.unique(yq):
        m = yq == c
        if m.any():
            vals.append(pur[m].mean())
    return float(np.mean(vals)) if vals else None


def neighbor_entropy(nbrs, y, q_idx, n_classes):
    log_c = np.log(max(n_classes, 2))
    out = np.zeros(len(q_idx))
    for i in range(len(q_idx)):
        v = nbrs[i][nbrs[i] >= 0]
        if v.size == 0:
            continue
        _, cnt = np.unique(y[v], return_counts=True)
        p = cnt / v.size
        out[i] = -np.sum(p * np.log(p + 1e-12)) / log_c
    return out


def score_config(nbrs, exact, q_idx, y, subclass, disease, donor, weak, rare, n_classes):
    wm, rm = weak[q_idx], rare[q_idx]
    pur_ct = purity(nbrs, y, q_idx)
    return {
        "recall_all": recall_at(nbrs, exact),
        "recall_weak": recall_at(nbrs[wm], exact[wm]) if wm.any() else None,
        "recall_rare": recall_at(nbrs[rm], exact[rm]) if rm.any() else None,
        "find_weak": findability(nbrs, exact, weak)[0],
        "find_rare": findability(nbrs, exact, rare)[0],
        "purity_celltype": float(pur_ct.mean()),
        "purity_celltype_macro": macro_purity(pur_ct, y, q_idx),
        "purity_subclass": float(purity(nbrs, subclass, q_idx).mean()),
        "purity_disease": float(purity(nbrs, disease, q_idx).mean()),
        "purity_donor": float(purity(nbrs, donor, q_idx).mean()),
        "purity_weak_queries": float(purity(nbrs[wm], y, q_idx[wm]).mean()) if wm.any() else None,
        "purity_rare_queries": float(purity(nbrs[rm], y, q_idx[rm]).mean()) if rm.any() else None,
        "neighbor_label_entropy": float(neighbor_entropy(nbrs, y, q_idx, n_classes).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--search_dir", type=Path, required=True, help="dir with *_multi_neighbors.npy")
    ap.add_argument("--out_json", type=Path, required=True)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--n_query", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    data, run, sdir = args.data_dir, args.run_dir, args.search_dir
    rng = np.random.default_rng(args.seed)

    print("loading arrays...", flush=True)
    Z = np.load(data / "Z.npy", mmap_mode="r")
    # materialize for exact (need dense matmul) — 1.38M×20 ≈ 110MB
    Z = np.asarray(Z, dtype=np.float32)
    y = np.load(data / "labels.npy")
    subclass = np.load(data / "subclass.npy", allow_pickle=True).astype(str)
    disease = np.load(data / "disease.npy", allow_pickle=True).astype(str)
    donor = np.load(data / "donor.npy", allow_pickle=True).astype(str)
    weak = np.load(run / "weak_mask.npy").astype(bool)
    n = Z.shape[0]
    n_classes = int(y.max()) + 1

    counts = Counter(y.tolist())
    thr = float(np.quantile(list(counts.values()), 0.25))
    rare = np.array([counts[int(c)] <= thr for c in y])

    # Prefer shared query ids if present
    q_files = sorted(sdir.glob("*_query_ids.npy"))
    if q_files:
        q_idx = np.load(q_files[0])
        print(f"using query ids from {q_files[0].name} nq={len(q_idx)}", flush=True)
    else:
        # stratified-ish: mix all / weak / rare
        q_all = rng.choice(n, size=min(args.n_query, n), replace=False)
        q_w = rng.choice(np.where(weak)[0], size=min(args.n_query // 3, int(weak.sum())), replace=False)
        q_r = rng.choice(np.where(rare)[0], size=min(args.n_query // 3, int(rare.sum())), replace=False)
        q_idx = np.unique(np.concatenate([q_all, q_w, q_r])).astype(np.int32)
        print(f"built query set nq={len(q_idx)}", flush=True)

    t0 = time.time()
    exact = exact_topk(Z, q_idx, args.k)
    print(f"exact done in {time.time() - t0:.1f}s", flush=True)

    results = {
        "dataset": data.name,
        "n": int(n),
        "dim": int(Z.shape[1]),
        "k": args.k,
        "n_queries": int(len(q_idx)),
        "weak_frac": float(weak.mean()),
        "n_rare": int(rare.sum()),
        "rare_freq_threshold": thr,
        "n_classes": n_classes,
        "configs": {},
    }

    for mp in sorted(sdir.glob("*_multi_neighbors.npy")):
        name = mp.name[: -len("_multi_neighbors.npy")]
        nbrs = np.load(mp)
        if nbrs.shape[0] != len(q_idx):
            print(f"skip size mismatch {name}: {nbrs.shape[0]} vs {len(q_idx)}", flush=True)
            continue
        meta_p = sdir / f"{name}_search_meta.json"
        hard_p = sdir / f"{name}_hard_mask.npy"
        row = score_config(nbrs, exact, q_idx, y, subclass, disease, donor, weak, rare, n_classes)
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            row["recipe"] = meta.get("recipe")
            row["index"] = meta.get("index")
            row["ef"] = meta.get("ef")
            row["qps"] = meta.get("qps")
            row["ms_per_query"] = meta.get("ms_per_query")
            row["hard_rate"] = meta.get("hard_rate")
        if hard_p.exists():
            hard = np.load(hard_p).astype(bool)
            row["hard_rate"] = float(hard.mean())
            row["n_hard"] = int(hard.sum())
        results["configs"][name] = row
        print(name, {k: row[k] for k in ("recall_all", "recall_weak", "recall_rare", "hard_rate", "qps")}, flush=True)

    # deltas vs baseline_single if present
    base_key = None
    for cand in ("baseline_single_ef16", "baseline__single", "hnsw_single"):
        if cand in results["configs"]:
            base_key = cand
            break
    if base_key is None:
        for k in results["configs"]:
            if "baseline" in k and "single" in k:
                base_key = k
                break
    if base_key:
        base = results["configs"][base_key]
        deltas = {}
        for name, row in results["configs"].items():
            if name == base_key:
                continue
            deltas[name] = {
                f"d_{m}": (row.get(m) or 0) - (base.get(m) or 0)
                for m in (
                    "recall_all",
                    "recall_weak",
                    "recall_rare",
                    "find_weak",
                    "find_rare",
                    "purity_celltype",
                    "purity_subclass",
                )
            }
        results["delta_vs_" + base_key] = deltas
        results["baseline_key"] = base_key

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    print("wrote", args.out_json, flush=True)

    # printable table
    print(f"\n{'config':40s} {'hard%':>6} {'QPS':>9} {'all':>7} {'weak':>7} {'rare':>7} {'pur_ct':>7} {'find_r':>7}")
    for name, row in sorted(results["configs"].items()):
        hr = row.get("hard_rate")
        hr_s = f"{100 * hr:.1f}" if hr is not None else "—"
        qps = row.get("qps")
        qps_s = f"{qps:.0f}" if qps else "—"
        print(
            f"{name:40s} {hr_s:>6} {qps_s:>9} {row['recall_all']:.4f} {row['recall_weak']:.4f} "
            f"{row['recall_rare']:.4f} {row['purity_celltype']:.4f} {row['find_rare'] or 0:.4f}"
        )


if __name__ == "__main__":
    main()
