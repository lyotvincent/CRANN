#!/usr/bin/env python3
"""
Unified search interface: (baseline | patched) × (single | adaptive | always).

Wraps cpp/build/hnsw_multi_entry_query. Leaves a stable CLI/API for experiments.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_BIN = Path("/home/lk/wip/cpp/build/hnsw_multi_entry_query")

# Named recipes — stable interface for eval / ablation
RECIPES = {
    "single": {
        "policy": "never",
        "hard_signal": "density",
        "select_per_query": 0,
    },
    "always_m4": {
        "policy": "always",
        "hard_signal": "density",
        "select_per_query": 4,
    },
    "always_m8": {
        "policy": "always",
        "hard_signal": "density",
        "select_per_query": 8,
    },
    "adapt_density_m4": {
        "policy": "adaptive",
        "hard_signal": "density",
        "hard_quantile": 0.70,
        "select_per_query": 4,
    },
    "adapt_probe_m4": {
        "policy": "adaptive",
        "hard_signal": "probe",
        "hard_jaccard": 0.85,
        "select_per_query": 4,
    },
    "adapt_combo_m4": {
        "policy": "adaptive",
        "hard_signal": "combo",
        "hard_margin": 2.5,
        "hard_quantile": 0.70,
        "hard_jaccard": 0.85,
        "select_per_query": 4,
    },
}


def run_search(
    *,
    bin_path: Path,
    index: Path,
    z_npy: Path,
    landmarks: Path,
    queries: Path,
    out_prefix: Path,
    recipe: str,
    k: int = 15,
    ef: int = 16,
    ef_landmark: int = 0,
    threads: int = 8,
    warmup: int = 0,
    repeats: int = 1,
    extra: list[str] | None = None,
) -> dict:
    if recipe not in RECIPES:
        raise KeyError(f"unknown recipe {recipe}; choose from {list(RECIPES)}")
    r = RECIPES[recipe]
    cmd = [
        str(bin_path),
        "--index",
        str(index),
        "--z_npy",
        str(z_npy),
        "--landmarks",
        str(landmarks),
        "--queries",
        str(queries),
        "--out_prefix",
        str(out_prefix),
        "--k",
        str(k),
        "--ef",
        str(ef),
        "--policy",
        r["policy"],
        "--hard_signal",
        r["hard_signal"],
        "--select_per_query",
        str(r.get("select_per_query", 4)),
        "--threads",
        str(threads),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--no_single",
    ]
    if ef_landmark > 0:
        cmd += ["--ef_landmark", str(ef_landmark)]
    if "hard_quantile" in r:
        cmd += ["--hard_quantile", str(r["hard_quantile"])]
    if "hard_jaccard" in r:
        cmd += ["--hard_jaccard", str(r["hard_jaccard"])]
    if "hard_margin" in r:
        cmd += ["--hard_margin", str(r["hard_margin"])]
    if extra:
        cmd += extra

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    print("RUN", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)

    meta = {
        "recipe": recipe,
        "index": str(index),
        "out_prefix": str(out_prefix),
        "k": k,
        "ef": ef,
        "stdout_tail": proc.stdout.strip().splitlines()[-5:],
    }
    # parse qps
    for line in proc.stdout.splitlines():
        if line.startswith("qps="):
            parts = dict(
                p.split("=", 1) for p in line.split() if "=" in p and p.count("=") == 1
            )
            meta["qps"] = float(parts.get("qps", "nan"))
            meta["ms_per_query"] = float(parts.get("ms_per_query", "nan"))
        if "hard_rate=" in line:
            for tok in line.split():
                if tok.startswith("hard_rate="):
                    meta["hard_rate"] = float(tok.split("=", 1)[1])
    (Path(str(out_prefix) + "_search_meta.json")).write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--z_npy", type=Path, required=True)
    ap.add_argument("--landmarks", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--out_prefix", type=Path, required=True)
    ap.add_argument("--recipe", choices=sorted(RECIPES), required=True)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--ef", type=int, default=16)
    ap.add_argument("--ef_landmark", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--list_recipes", action="store_true")
    args = ap.parse_args()
    if args.list_recipes:
        print(json.dumps(RECIPES, indent=2))
        return
    run_search(
        bin_path=args.bin,
        index=args.index,
        z_npy=args.z_npy,
        landmarks=args.landmarks,
        queries=args.queries,
        out_prefix=args.out_prefix,
        recipe=args.recipe,
        k=args.k,
        ef=args.ef,
        ef_landmark=args.ef_landmark,
        threads=args.threads,
        warmup=args.warmup,
        repeats=args.repeats,
    )


if __name__ == "__main__":
    main()
