# 跨数据集 Union HNSW（假定统一 `X_pca`，默认 50 维）

动态追加数据集：`init`（预留 `max_elements`）→ 多次 `add`（`add_items`）。

包内路径：`hnsw_longtail.union`（`pip install -e ".[union]"`）。  
调用说明见 [`../USAGE.md`](../USAGE.md) §5、[`docs/hnsw_longtail_跨项目调用说明.md`](../../../docs/hnsw_longtail_跨项目调用说明.md) §4.5。

## 目录结构

```
union_dir/
  manifest.json       # 数据集列表、global 偏移、HNSW 超参
  Z.memmap            # float32 [n_total, 50]
  global_ids.npy
  dataset_ids.npy
  local_ids.npy
  labels.npy          # 可选
  hnsw.index          # external label == global_id
```

## 命令

```bash
cd /home/lk/wip
pip install -e ".[union]"

python -m hnsw_longtail.union.cli prepare \
  --dataset_id lung --h5ad Lung.h5ad --out_dir outputs/union_shards/lung --dim 50

python -m hnsw_longtail.union.cli init \
  --union_dir outputs/union_pca50 --dim 50 --headroom 2000000 --M 16

python -m hnsw_longtail.union.cli add \
  --union_dir outputs/union_pca50 --shard_dir outputs/union_shards/lung
python -m hnsw_longtail.union.cli add \
  --union_dir outputs/union_pca50 --shard_dir outputs/union_shards/other

python -m hnsw_longtail.union.cli search \
  --union_dir outputs/union_pca50 --query_global_id 0 --k 15 --ef 64
python -m hnsw_longtail.union.cli search \
  --union_dir outputs/union_pca50 --query_global_id 0 --dataset_ids lung

python -m hnsw_longtail.union.cli export_z --union_dir outputs/union_pca50
```

兼容旧入口：`python -m tools.hnsw_longtail.union.cli ...`（shim）。

## Python API

```python
from hnsw_longtail import init_union, ingest_shard, union_search, load_manifest
```

## 与修边 / 多入口

- **检索期多入口**：`export_z` 后对 `hnsw.index` 跑 `search_with_recipe` / `multi_entry_search`。
- **L0 修边**：可对导出的 `Z.npy` + index 跑 `run_pipeline`；动态加库后建议异步批量刷新。
- **landmarks**：按 `dataset_id` 各采一批再并集。

## 约束

- 所有 shard 的 `dim` 必须与 union 一致（默认 50）。
- `dataset_id` 不可重复。
- 容量不足时自动 `resize_index`（1.5×）。
