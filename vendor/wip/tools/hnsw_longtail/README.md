# HNSW 长尾工具包（修边 ⊕ 多入口）

两套正交手段，统一编排、可单独开关：

| 阶段 | 模块 | 是否改图 | 产物 |
|------|------|----------|------|
| A 准备 | `prepare_seaad.py` | — | `Z.npy` / labels |
| B 修边 | `pipeline_bio`（C++） | 是（L0） | `hnsw.index` + `patched.index` + weak_* |
| C 地标 | `build_landmarks.py` | 否 | `landmarks_*.npy` |
| D 查询 | `search_unified.py` → `hnsw_multi_entry_query` | 否 | neighbors / hard_mask |
| E 评估 | `eval_combined.py` | — | 丰富指标 JSON |

**组合接口**：`(index ∈ {baseline, patched}) × (policy ∈ {single, adaptive, always})`。

```bash
# 全量 SEA-AD 一键（见 run_seaad_full.sh）
bash tools/hnsw_longtail/run_seaad_full.sh
```

C++ 二进制默认：`cpp/build/{pipeline_bio,hnsw_multi_entry_query,hnsw_patch_index}`。

跨数据集（统一 X_pca 50d）+ 动态加库：见 [`union/README.md`](union/README.md)（实现位于 `python/hnsw_longtail/union/`）。

进程内 Python API（推荐前后端使用）：仓库根目录 `pip install -e ".[union]"`，见 [`python/hnsw_longtail/USAGE.md`](../../python/hnsw_longtail/USAGE.md)（含 §5 Union）与 [`docs/hnsw_longtail_跨项目调用说明.md`](../../docs/hnsw_longtail_跨项目调用说明.md)（§4.5）。
