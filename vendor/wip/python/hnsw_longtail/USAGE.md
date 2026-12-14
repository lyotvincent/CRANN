# hnsw_longtail 调用说明

> **跨项目完整版（可下载）**：[`docs/hnsw_longtail_跨项目调用说明.md`](../../docs/hnsw_longtail_跨项目调用说明.md)

Python 包封装了 C++ 的 **建索引 / L0 修边 / 多入口查询 / bio pipeline**，以及 **跨数据集 Union 大图（统一 X_pca，可动态加库）**。可在后端进程内直接 `import` 调用（前端通过 HTTP/RPC 调后端即可）。

## 安装

需本机有 **CMake ≥ 3.15、C++17 编译器、zlib**。

在本仓库：

```bash
cd /home/lk/wip
pip install -e .
# 跨数据集 Union 还需 hnswlib：
pip install -e ".[union]"
```

在**另一个项目**的 venv 里：

```bash
pip install /home/lk/wip
pip install "hnsw-longtail[union] @ file:///home/lk/wip"   # 若需 Union
# 或（Python 版本一致时）
pip install /home/lk/wip/dist/hnsw_longtail-0.1.0-cp313-cp313-linux-x86_64.whl
```

验证：

```bash
python -c "from hnsw_longtail import Index, multi_entry_search, run_pipeline, init_union; print('ok')"
```

## 核心 API

| 符号 | 作用 |
|------|------|
| `Index.build` / `Index.load` | 构建或加载 hnswlib 索引 |
| `Index.search` | 单入口 kNN |
| `Index.save` / `set_ef` | 落盘 / 设置查询 ef |
| `patch_index` | 对弱节点做 L0 双向修边 |
| `multi_entry_search` | 查询期多入口（不改图） |
| `search_with_recipe` | 用命名 recipe 调多入口 |
| `run_pipeline` | 一站式 bio 修复 + 可选写出 index |
| `RECIPES` | 与 `tools/hnsw_longtail` 对齐的稳定配方 |
| `init_union` / `ingest_shard` | 跨数据集大图：初始化 / 动态加库 |
| `union_search` / `union_search_by_ids` | 跨库检索（可按 `dataset_ids` 过滤） |
| `load_manifest` | 读取 union 的 `manifest.json` |

数组约定：`Z` / 查询向量为 **float32、C-contiguous、形状 `[n, d]`**；邻居为 **int32**；`weak_mask` 为 bool / uint8 / int。  
**Union 默认假定各库 `X_pca` 同为 50 维**（入库时校验）。

---

### 1. 建索引与普通查询

```python
import numpy as np
from hnsw_longtail import Index

Z = np.random.randn(1000, 32).astype(np.float32)

idx = Index.build(Z, M=16, ef_construction=200, ef=50)
idx.save("hnsw.index")

# 之后可重新加载（需知道 dim 与 max_elements）
idx = Index.load("hnsw.index", dim=Z.shape[1], max_elements=Z.shape[0])
idx.set_ef(50)

queries = Z[:8]
ids, dists = idx.search(queries, k=10)  # ids/dists: [8, 10]
```

### 2. 多入口查询（服务端常用）

两种用法二选一：

- **库内行号查询**：传 `Z` + `query_ids`（会排除自身）
- **任意查询向量**：传 `query_vectors`（`[nq, d]`，不需要 `Z`）

```python
import numpy as np
from hnsw_longtail import Index, multi_entry_search, search_with_recipe

Z = np.load("Z.npy")  # float32 [n, d]
landmarks = np.load("landmarks.npy").astype(np.int32)
idx = Index.load("patched.index", dim=Z.shape[1], max_elements=Z.shape[0])
idx.set_ef(16)

# A) 按 cell id 查
qids = np.array([0, 10, 20], dtype=np.int32)
out = multi_entry_search(
    idx,
    Z=Z,
    landmarks=landmarks,
    query_ids=qids,
    k=15,
    ef=16,
    policy="adaptive",
    hard_signal="density",
    hard_quantile=0.70,
    select_per_query=4,
    threads=8,
)
# out["neighbors"], out["distances"], out["hard_mask"], out["hard_score"]

# B) 任意向量（前后端 online 查询）
qvec = np.random.randn(4, Z.shape[1]).astype(np.float32)
out = multi_entry_search(
    idx,
    landmarks=landmarks,
    query_vectors=qvec,
    k=15,
    ef=16,
    policy="always",
    select_per_query=4,
    threads=4,
)

# C) 命名 recipe（推荐）
out = search_with_recipe(
    idx,
    Z=Z,
    landmarks=landmarks,
    query_ids=qids,
    recipe="adapt_density_m4",
    k=15,
    ef=16,
    threads=8,
)
```

可用 recipe：`single` | `always_m4` | `always_m8` | `adapt_density_m4` | `adapt_probe_m4` | `adapt_combo_m4`。

### 3. L0 修边（已有邻居与 weak_mask）

```python
from hnsw_longtail import Index, patch_index

idx = Index.load("hnsw.index", dim=d, max_elements=n)
neighbors = np.load("neighbors.npy")   # int32 [n, k]
weak_mask = np.load("weak_mask.npy")   # [n]

patch_index(idx, neighbors, weak_mask, mode="bidir")  # 或 "tail"
idx.save("patched.index")
```

### 4. 一站式 pipeline（建图 + bio 修复 + patch）

```python
import numpy as np
from hnsw_longtail import run_pipeline, Index

Z = np.load("Z.npy").astype(np.float32)

art = run_pipeline(
    Z,
    out_dir="run_out",   # 非空则写出 hnsw.index / patched.index / *.npy
    patch_mode="bidir",
    k=50,
    M=48,
    ef_construction=500,
    ef_query=400,
    weak_q=0.8,
)
# art["neighbors"], art["distances"], art["weak_mask"], art["weak_score"]
# art["baseline_index_path"], art["patched_index_path"]

idx = Index.load(art["patched_index_path"], dim=Z.shape[1], max_elements=Z.shape[0])
```

`out_dir=""` 时只返回内存中的 neighbors/weak 数组，**不写 index 文件**（若还要索引，请设 `out_dir`）。

### 5. 跨数据集 Union（统一 X_pca 50 维 + 动态加库）

前提：每个数据集的 `X_pca` **维度一致**（默认 50）。先打成 shard，再 `init` / 多次 `add`。

#### 5.1 CLI

```bash
# 也可：python -m hnsw_longtail.union.cli ...
python -m tools.hnsw_longtail.union.cli prepare \
  --dataset_id lung --h5ad Lung.h5ad --dim 50 --out_dir shards/lung

python -m tools.hnsw_longtail.union.cli init \
  --union_dir union_pca50 --dim 50 --headroom 2000000

python -m tools.hnsw_longtail.union.cli add \
  --union_dir union_pca50 --shard_dir shards/lung
# 动态加第二个库：prepare → add 即可

python -m tools.hnsw_longtail.union.cli search \
  --union_dir union_pca50 --query_global_id 0 --k 15 --ef 64
python -m tools.hnsw_longtail.union.cli search \
  --union_dir union_pca50 --query_global_id 0 --dataset_ids lung

python -m tools.hnsw_longtail.union.cli export_z --union_dir union_pca50
python -m tools.hnsw_longtail.union.cli status --union_dir union_pca50
```

#### 5.2 Python API

```python
from pathlib import Path
import numpy as np
from hnsw_longtail import init_union, ingest_shard, union_search, union_search_by_ids, load_manifest
from hnsw_longtail.union.prepare import write_shard

union_dir = Path("union_pca50")
init_union(union_dir, dim=50, headroom=2_000_000, M=16)

# 准备 shard：从已对齐的 float32 Z（n, 50）
Z_a = np.load("lung_Z.npy").astype(np.float32)          # [n, 50]
write_shard(Path("shards/lung"), "lung", Z_a, labels=None, names=[], source="lung")
ingest_shard(union_dir, Path("shards/lung"))

# 动态加库
Z_b = np.load("other_Z.npy").astype(np.float32)
write_shard(Path("shards/other"), "other", Z_b, labels=None, names=[], source="other")
ingest_shard(union_dir, Path("shards/other"))

m = load_manifest(union_dir)
print(m.n_total, [d.dataset_id for d in m.datasets])

# 跨库检索（返回含 dataset_id / local_id / global_id）
q = Z_a[0]
hits = union_search(union_dir, q, k=15, ef=64)
hits_b_only = union_search(union_dir, q, k=15, ef=64, dataset_ids=["other"])

# 按 global_id 查（库内点）
hits2 = union_search_by_ids(union_dir, np.array([0], dtype=np.int64), k=10, ef=64)[0]
```

`union_dir` 布局：`manifest.json`、`Z.memmap`、`hnsw.index`、`dataset_ids.npy`、`local_ids.npy`、`global_ids.npy`。  
`external label == global_id == 行号`（追加时单调递增）。容量不足会自动 `resize_index`。

与修边 / 多入口衔接：`export_z` 得到 `Z.npy` 后，可对同一 `hnsw.index` 跑 `run_pipeline` / `multi_entry_search`；**动态加库后建议异步批量刷新 patch/landmarks**，不要每个 `add` 全量 refine。

---

## 后端接入示例（FastAPI）

```python
from fastapi import FastAPI
import numpy as np
from hnsw_longtail import Index, multi_entry_search

app = FastAPI()
Z = np.load("Z.npy").astype(np.float32)
LANDMARKS = np.load("landmarks.npy").astype(np.int32)
INDEX = Index.load("patched.index", dim=Z.shape[1], max_elements=Z.shape[0])
INDEX.set_ef(16)

@app.post("/search")
def search(body: dict):
    q = np.asarray(body["vector"], dtype=np.float32).reshape(1, -1)
    out = multi_entry_search(
        INDEX,
        landmarks=LANDMARKS,
        query_vectors=q,
        k=int(body.get("k", 15)),
        ef=16,
        policy="adaptive",
        hard_signal="density",
        hard_quantile=0.70,
        select_per_query=4,
        threads=1,
    )
    return {
        "neighbors": out["neighbors"][0].tolist(),
        "distances": out["distances"][0].tolist(),
        "hard": bool(out["hard_mask"][0]),
    }
```

跨库服务可在启动时 `load_manifest(union_dir)`，请求里调 `union_search(..., dataset_ids=body.get("datasets"))`。

索引对象请放在进程全局（或 worker 启动时加载一次），避免每次请求 `Index.load`。

---

## 与旧 CLI / tools 的关系

| 原 C++ / 脚本 | Python 包 |
|---------------|-----------|
| `pipeline_bio` | `run_pipeline` |
| `hnsw_patch_index` | `patch_index` |
| `hnsw_multi_entry_query` | `multi_entry_search` / `search_with_recipe` |
| `tools/.../search_unified.py` recipes | `RECIPES` / `search_with_recipe` |
| `tools/.../union.cli` | `init_union` / `ingest_shard` / `union_search` / `python -m hnsw_longtail.union.cli` |

CLI 仍可通过 `cpp/` 单独编译：

```bash
cd cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

## 注意

- 距离为 **L2 平方**（与 hnswlib 一致）。
- `multi_entry_search` 可多线程；同一 `Index` 上并发查询是安全的，**不要**并发 `patch_index` / `save`。
- Union 的 `ingest_shard` / `init_union` 会改图与 memmap，**不要**与查询并发写同一 `union_dir`。
- 依赖本机 hnswlib（C++ 头）：默认找 `../third_party/NGFix/...` 或 `/home/lk/AnnSearch/...`；都没有时 CMake 会 `FetchContent` 拉取。
- Union 额外依赖 Python 包 `hnswlib`（`pip install "hnsw-longtail[union]"`）。
