#!/usr/bin/env python3
"""
hnsw_union — cross-dataset HNSW (shared X_pca) with dynamic ingest.

Examples:
  python -m tools.hnsw_longtail.union.cli prepare --dataset_id lung --h5ad Lung.h5ad --out_dir shards/lung
  python -m tools.hnsw_longtail.union.cli init --union_dir union --dim 50 --headroom 2000000
  python -m tools.hnsw_longtail.union.cli add --union_dir union --shard_dir shards/lung
  python -m tools.hnsw_longtail.union.cli add --union_dir union --shard_dir shards/liver
  python -m tools.hnsw_longtail.union.cli search --union_dir union --query_global_id 0 --k 10
  python -m tools.hnsw_longtail.union.cli search --union_dir union --query_global_id 0 --dataset_ids lung
  python -m tools.hnsw_longtail.union.cli export_z --union_dir union
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="hnsw_union", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="h5ad/npy -> shard")
    p.add_argument("--dataset_id", required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--h5ad", type=Path, default=None)
    p.add_argument("--z_npy", type=Path, default=None)
    p.add_argument("--labels_npy", type=Path, default=None)
    p.add_argument("--rep", default="X_pca")
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--row_start", type=int, default=0)
    p.add_argument("--row_end", type=int, default=0)

    p = sub.add_parser("init")
    p.add_argument("--union_dir", type=Path, required=True)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--ef_construction", type=int, default=100)
    p.add_argument("--headroom", type=int, default=1_000_000)

    p = sub.add_parser("add")
    p.add_argument("--union_dir", type=Path, required=True)
    p.add_argument("--shard_dir", type=Path, required=True)
    p.add_argument("--dataset_id", default=None)

    p = sub.add_parser("search")
    p.add_argument("--union_dir", type=Path, required=True)
    p.add_argument("--query_global_id", type=int, default=-1)
    p.add_argument("--query_npy", type=Path, default=None)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--ef", type=int, default=64)
    p.add_argument("--dataset_ids", nargs="*", default=None)
    p.add_argument("--out_json", type=Path, default=None)

    p = sub.add_parser("export_z", help="write Z.npy for C++ multi-entry / pipeline_bio")
    p.add_argument("--union_dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)

    p = sub.add_parser("status")
    p.add_argument("--union_dir", type=Path, required=True)

    args = ap.parse_args(argv)

    if args.cmd == "prepare":
        from . import prepare as prep

        prep.main(
            [
                "--dataset_id",
                args.dataset_id,
                "--out_dir",
                str(args.out_dir),
                *(["--h5ad", str(args.h5ad)] if args.h5ad else []),
                *(["--z_npy", str(args.z_npy)] if args.z_npy else []),
                *(["--labels_npy", str(args.labels_npy)] if args.labels_npy else []),
                "--rep",
                args.rep,
                "--dim",
                str(args.dim),
                "--max_rows",
                str(args.max_rows),
                "--seed",
                str(args.seed),
                "--row_start",
                str(args.row_start),
                "--row_end",
                str(args.row_end),
            ]
        )
    elif args.cmd == "init":
        from .build import init_union

        init_union(
            args.union_dir,
            dim=args.dim,
            M=args.M,
            ef_construction=args.ef_construction,
            headroom=args.headroom,
        )
    elif args.cmd == "add":
        from .build import init_union, ingest_shard, json_load

        if not (args.union_dir / "manifest.json").exists():
            meta = json_load(args.shard_dir / "shard_meta.json")
            init_union(args.union_dir, dim=int(meta["dim"]))
        ingest_shard(args.union_dir, args.shard_dir, dataset_id=args.dataset_id)
    elif args.cmd == "search":
        from . import search as search_mod

        search_mod.main(
            [
                "--union_dir",
                str(args.union_dir),
                "--query_global_id",
                str(args.query_global_id),
                *(["--query_npy", str(args.query_npy)] if args.query_npy else []),
                "--k",
                str(args.k),
                "--ef",
                str(args.ef),
                *(["--dataset_ids", *args.dataset_ids] if args.dataset_ids else []),
                *(["--out_json", str(args.out_json)] if args.out_json else []),
            ]
        )
    elif args.cmd == "export_z":
        from .store import export_dense_Z_npy

        out = export_dense_Z_npy(args.union_dir, args.out)
        print("wrote", out)
    elif args.cmd == "status":
        from .manifest import load_manifest

        m = load_manifest(args.union_dir)
        print(f"n_total={m.n_total} dim={m.dim} max_elements={m.max_elements}")
        for d in m.datasets:
            print(
                f"  {d.dataset_id}: n={d.n} global=[{d.global_start},{d.global_end}) src={d.source}"
            )


if __name__ == "__main__":
    main()
