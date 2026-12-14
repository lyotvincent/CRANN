#!/usr/bin/env python3
"""Build cross-dataset Union HNSW (X_pca 50d) from processed h5ad files.

Usage:
  conda activate web_mvp
  python scripts/build_union.py
  python scripts/build_union.py --only lung hearts   # subset
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SHARDS = ROOT / "data" / "ann" / "shards"
UNION = ROOT / "data" / "ann" / "union_pca50"

# catalog id -> processed filename / display title
DATASETS = [
    ("sea-ad", "SEA-AD.h5ad", "SEA-AD (Human Brain MTG)"),
    ("tabula", "Tabula.h5ad", "Tabula Sapiens (All Cells)"),
    ("hbcanon", "HBCAnon.h5ad", "Human Brain Atlas 1.0 (非神经元)"),
    ("lung", "Lung.h5ad", "Human Lung Cell Atlas (HLCA)"),
    ("immune", "immune.h5ad", "Immune Cell Atlas"),
    ("hbc", "HBC.h5ad", "Human Breast Cancer Single Cell Atlas"),
    ("hearts", "Hearts.h5ad", "Cells of the adult human heart"),
    ("thymic", "thymic.h5ad", "A cell atlas of human thymic development"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None, help="subset of dataset ids")
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--headroom", type=int, default=6_000_000)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=100)
    ap.add_argument("--force-prepare", action="store_true")
    ap.add_argument("--reset-union", action="store_true", help="delete existing union dir first")
    ap.add_argument("--union-dir", type=Path, default=UNION)
    ap.add_argument("--shards-dir", type=Path, default=SHARDS)
    args = ap.parse_args()

    shards_dir = args.shards_dir
    union_dir = args.union_dir

    wanted = {x.lower() for x in args.only} if args.only else None
    items = [d for d in DATASETS if wanted is None or d[0] in wanted]
    if not items:
        raise SystemExit("no datasets selected")

    from hnsw_longtail import init_union, ingest_shard, load_manifest
    from hnsw_longtail.union.prepare import load_x_pca, write_shard

    shards_dir.mkdir(parents=True, exist_ok=True)

    def prepare_one(ds_id: str, filename: str, title: str) -> Path:
        h5ad = PROCESSED / filename
        if not h5ad.is_file():
            raise FileNotFoundError(h5ad)
        out = shards_dir / ds_id
        meta_path = out / "shard_meta.json"
        if meta_path.is_file() and not args.force_prepare:
            print(f"skip prepare {ds_id} (exists)", flush=True)
            return out
        print(f"\n== prepare {ds_id} from {h5ad} ==", flush=True)
        t0 = time.time()
        Z, labels, names = load_x_pca(h5ad, "X_pca", args.dim)
        write_shard(out, ds_id, Z, labels, names, str(h5ad))
        meta = json.loads(meta_path.read_text())
        meta["title"] = title
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        print(f"  done in {time.time() - t0:.1f}s", flush=True)
        return out

    shard_dirs: list[tuple[str, Path]] = []
    for ds_id, filename, title in items:
        shard_dirs.append((ds_id, prepare_one(ds_id, filename, title)))

    if args.reset_union and union_dir.exists():
        print(f"removing {union_dir}", flush=True)
        shutil.rmtree(union_dir)

    if not (union_dir / "manifest.json").exists():
        print(f"\n== init union {union_dir} ==", flush=True)
        init_union(
            union_dir,
            dim=args.dim,
            M=args.M,
            ef_construction=args.ef_construction,
            headroom=args.headroom,
        )
    else:
        print(f"union exists: {union_dir}", flush=True)

    m = load_manifest(union_dir)
    for ds_id, shard in shard_dirs:
        if m.has_dataset(ds_id):
            print(f"skip ingest {ds_id} (already in union)", flush=True)
            continue
        print(f"\n== ingest {ds_id} ==", flush=True)
        t0 = time.time()
        m = ingest_shard(union_dir, shard, dataset_id=ds_id)
        print(f"  ingest wall {time.time() - t0:.1f}s  n_total={m.n_total}", flush=True)

    pointer = ROOT / "data" / "ann" / "union.json"
    titles = {d[0]: d[2] for d in DATASETS}
    payload = {
        "union_dir": str(union_dir),
        "dim": args.dim,
        "rep": "X_pca",
        "datasets": [
            {
                "id": e.dataset_id,
                "title": titles.get(e.dataset_id, e.dataset_id),
                "n": e.n,
                "global_start": e.global_start,
                "global_end": e.global_end,
                "shard_dir": str(shards_dir / e.dataset_id),
            }
            for e in m.datasets
        ],
        "n_total": m.n_total,
    }
    pointer.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {pointer}")
    print("status:", json.dumps({"n_total": m.n_total, "datasets": [e.dataset_id for e in m.datasets]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
