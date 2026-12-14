# Tail-aware HNSW（C++）

单细胞 ANN 长尾改进：**L0 边修补** 与 **查询期多入口** 正交组合。

```
Z.npy ──► pipeline_bio ──► hnsw.index ──► (可选) patched.index
                │                              │
                └─ weak_mask / weak_score       │
                         │                     │
                         ▼                     ▼
                  landmarks_*.npy    hnsw_multi_entry_query
                         │           policy=never|adaptive|always
                         └─────────► neighbors + hard_mask
                                         │
                                         ▼
                              eval_combined（丰富指标）
```

编排与稳定 recipe 接口：`tools/hnsw_longtail/`（见该目录 README）。
跨数据集大图 + 动态加库：`tools/hnsw_longtail/union/`（统一 `X_pca` 50 维）。
接口说明头文件：`src/hnsw_longtail_iface.hpp`。

**Python 包**（推荐在前后端中调用）：仓库根目录 `pip install -e .`，说明见 `python/hnsw_longtail/USAGE.md`。

## 编译

```bash
cd cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
# build/pipeline_bio
# build/hnsw_patch_index
# build/hnsw_multi_entry_query
```

依赖：CMake ≥ 3.14、C++17、Zlib、pthread；hnswlib 见 `CMakeLists.txt` 的 `HNSWLIB_ROOT`。

## 可执行文件

| 工具 | 作用 |
|------|------|
| `pipeline_bio` | 建索引 + bio 修复 + `patched.index` |
| `hnsw_patch_index` | 对已有索引做 L0 patch |
| `hnsw_multi_entry_query` | 查询期多入口（只读；可叠在 baseline 或 patched 上） |

## 与多入口组合

```bash
./build/pipeline_bio --z_npy Z.npy --out_dir run/ --patch_mode bidir ...
python3 tools/hnsw_longtail/build_landmarks.py --data_dir . --run_dir run --out_dir landmarks
python3 tools/hnsw_longtail/search_unified.py \
  --index run/patched.index --z_npy Z.npy \
  --landmarks landmarks/landmarks_hybrid.npy \
  --queries query_ids.npy --out_prefix out/patched_adapt \
  --recipe adapt_density_m4 --ef 16
bash tools/hnsw_longtail/run_seaad_full.sh
```

`pipeline_bio` / `hnsw_patch_index` 详细参数见下文原说明；多入口 recipe 见 `tools/hnsw_longtail/search_unified.py`。

---

## `pipeline_bio` 输入 / 输出

| 参数 | 必填 | 默认 | 作用 |
|------|------|------|------|
| `--z_npy PATH` | 是 | — | `float32` `[n,d]` |
| `--out_dir DIR` | 否 | `out_bio` | 产物目录 |
| `--load_index PATH` | 否 | — | 加载已有 HNSW |
| `--patch_mode bidir\|tail` | 否 | `bidir` | L0 写回 |
| `--k` / `--M` / `--ef_construction` / `--ef_query` / `--weak_q` | 否 | 50/48/500/400/0.8 | 主旋钮 |

输出：`hnsw.index`、`patched.index`、`neighbors.npy`、`distances.npy`、`weak_mask.npy`、`weak_score.npy`。

---

## `hnsw_patch_index`

`--in` `--out` `--z_npy` `--neighbors` `--weak_mask` `--mode bidir|tail`。

---

## 说明

- 仅 `.npy` float32；不读 h5ad（用 `tools/hnsw_longtail/prepare_seaad.py`）。
- 多入口与 patch **不互相 `#include`**，组合在编排层完成。
