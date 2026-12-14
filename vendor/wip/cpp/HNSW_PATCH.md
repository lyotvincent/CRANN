# HNSW L0 patch（长尾）

推荐用 `pipeline_bio` 一站式完成。若已有基线索引与 bio 邻居，再用：

```bash
./build/hnsw_patch_index \
  --in hnsw.index --out patched.index \
  --z_npy Z.npy \
  --neighbors neighbors.npy --weak_mask weak_mask.npy \
  [--mode bidir|tail]
```

- `bidir`（默认）：弱节点出边 ← bio，并补反向边；满则按 L2 驱逐最远边  
- `tail`：在 `bidir` 上合并原 L0 出边  

旧工具 `hnsw_tail_improve` 已并入 `--mode tail`，不再单独编译。详见 `README.md`。
