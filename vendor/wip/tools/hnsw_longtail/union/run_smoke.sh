#!/usr/bin/env bash
# Smoke: Lung X_pca(50) split into two datasets → init → add → dynamic add → search
set -euo pipefail
export PYTHONPATH=/home/lk/wip
ROOT=/home/lk/wip
OUT=$ROOT/outputs/union_pca50_smoke
rm -rf "$OUT"
mkdir -p "$OUT/shards"

python -m tools.hnsw_longtail.union.cli prepare \
  --dataset_id lung_a --h5ad "$ROOT/Lung.h5ad" --dim 50 \
  --row_start 0 --row_end 20000 --out_dir "$OUT/shards/lung_a"
python -m tools.hnsw_longtail.union.cli prepare \
  --dataset_id lung_b --h5ad "$ROOT/Lung.h5ad" --dim 50 \
  --row_start 20000 --row_end 35000 --out_dir "$OUT/shards/lung_b"

python -m tools.hnsw_longtail.union.cli init --union_dir "$OUT/union" --dim 50 --headroom 100000
python -m tools.hnsw_longtail.union.cli add --union_dir "$OUT/union" --shard_dir "$OUT/shards/lung_a"
python -m tools.hnsw_longtail.union.cli add --union_dir "$OUT/union" --shard_dir "$OUT/shards/lung_b"
python -m tools.hnsw_longtail.union.cli status --union_dir "$OUT/union"
python -m tools.hnsw_longtail.union.cli search --union_dir "$OUT/union" --query_global_id 0 --k 8 --ef 50
python -m tools.hnsw_longtail.union.cli export_z --union_dir "$OUT/union"
echo OK "$OUT/union"
