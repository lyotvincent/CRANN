# pipeline_bio 命令行使用指南

主程序：`cpp/build/pipeline_bio`。完成建索引（或加载已有索引）、弱节点检测、局部邻居改善、SNN 排序，以及可选的 HNSW L0 修边。
以下参数依据 `cpp/src/pipeline_bio.cpp`、`cpp/src/lib/pipeline_bio_api.hpp` 和 `cpp/src/lib/pipeline_bio_lib.cpp` 核对。

## 快速使用

在项目根目录执行：



# 查看帮助
./cpp/build/pipeline_bio --help

# 使用默认参数建图并修边
./cpp/build/pipeline_bio --z_npy Z.npy --out_dir outputs/my_run

# 复用已有索引，使用 tail 修边，并额外导出 NPZ
./cpp/build/pipeline_bio --z_npy Z.npy --load_index outputs/my_run/hnsw.index \
  --out_dir outputs/my_tail --patch_mode tail --save_npz

# 只生成改善后的邻居及弱节点数组，跳过修边和基线索引输出
./cpp/build/pipeline_bio --z_npy Z.npy --out_dir outputs/my_neighbors \
  --no_baseline --no_patched
```

如需从源码构建 CLI：

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DHNSW_LONGTAIL_BUILD_CLI=ON
cmake --build cpp/build -j
```

## 输入与输出控制

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--z_npy PATH` | 必填 | 二维 `float32` 的 NumPy 文件，形状 `[n,d]`；每行是一个细胞/节点的表示向量。应保存为 C 连续、行优先布局；不直接读取 h5ad。 |
| `--out_dir DIR` | `out_bio` | 输出目录，自动创建。**可选**，尽管当前帮助文本将其列在 Required 下。 |
| `--load_index PATH` | 不加载 | 加载已有 hnswlib L2 索引，跳过建索引。必须与 Z 的向量、维度、行顺序和节点编号一致（编号为 `0..n-1`）。 |
| `--patch_mode bidir\|tail` | `bidir` | `bidir`：替换弱节点 L0 出边并补反向边，容量满时按距离淘汰最远边；`tail`：另外合并原 L0 出边，仍受容量限制。 |
| `--no_baseline` | 关闭 | 不保存 `hnsw.index`；仍会建索引或加载索引。 |
| `--no_patched` | 关闭 | 跳过 L0 修边，不保存 `patched.index`；仍计算邻居及弱节点数组。 |
| `--save_npz` | 关闭 | 额外保存 `final_index.npz`，包含邻居、距离、弱节点信息、CSR 邻接图及元数据。 |
| `--save_rann` | 关闭 | 额外保存 `repaired.rann`，为包含向量及改善后邻居的 ANRG 图格式。 |
| `-h / --help` | — | 打印帮助并退出。 |

无值开关直接写参数名，例如 `--save_npz`；其他参数采用 `--参数 值`，不使用 `--参数=值`。
路径相对于当前工作目录。已有输出目录中的同名文件会被覆盖，建议每次使用新目录。
显式传入 `--out_dir ""` 时不写文件；CLI 只完成计算，不返回可供调用者使用的数组。

## 主要算法参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--k INT` | `50` | 每个节点输出的邻居数量。修边最多采用前 `min(k,maxM0)` 个邻居。 |
| `--M INT` | `48` | HNSW 建图连接参数，影响图容量与内存；加载已有索引时不改变它。 |
| `--ef_construction INT` | `500` | 建图搜索宽度；加载已有索引时不生效。 |
| `--ef_query INT` | `400` | 离线生成种子及局部邻居时的搜索宽度，并非独立在线查询命令。 |
| `--weak_q FLOAT` | `0.8` | 弱节点评分分位数阈值，分数大于等于阈值的节点被选中；默认约选最高 20%，并列分数可能增大比例。 |

## 高级参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--seed_multiplier INT` | `8` | 种子邻居数为 `k × seed_multiplier`。 |
| `--local_k INT` | `64` | 用于局部扩展的邻接图邻居数。 |
| `--hops INT` | `2` | 弱节点沿局部图扩展的最大跳数。 |
| `--budget INT` | `1500` | 每个弱节点的候选数量上限，包含种子候选。 |
| `--lambda_base FLOAT` | `1.1` | 扩展半径系数的基础值。 |
| `--lambda_gain FLOAT` | `0.2` | 随归一化弱节点评分增加的半径系数；平方距离阈值为种子最远平方距离乘以该系数。 |
| `--snn_weight FLOAT` | `0.15` | SNN 排序权重；排序分数为 `L2平方距离 - 权重 × 共享近邻Jaccard`。目前仅调整已选邻居顺序。 |
| `--rerank_only_weak` | 关闭 | 只对弱节点做 SNN 排序；默认对所有节点排序。 |

数值参数应完整提供合法值；当前 CLI 没有完善的范围校验。整数规模参数取正值，`weak_q` 取 `[0,1]`。
建议保证 `k × seed_multiplier < n`、`local_k < n`，避免种子邻居不足产生无穷距离。

## 输出文件

默认写入 `--out_dir`：

| 文件 | 类型 / 形状 | 内容 |
|---|---|---|
| `hnsw.index` | hnswlib 二进制 | 修边前索引；加载已有索引时也会保存一份，除非指定 `--no_baseline`。 |
| `patched.index` | hnswlib 二进制 | L0 修边后的索引；指定 `--no_patched` 时不生成。 |
| `neighbors.npy` | `int32 [n,k]` | 改善并经 SNN 排序的邻居行号，不是修边后再次搜索的结果。 |
| `distances.npy` | `float32 [n,k]` | 对应邻居的 L2 平方距离；因为按 SNN 分数排序，距离不保证递增。 |
| `weak_mask.npy` | `uint8 [n]` | 1 表示弱节点，0 表示其他节点。 |
| `weak_score.npy` | `float32 [n]` | 弱节点评分，越高越弱。 |
| `final_index.npz` | 可选 | `--save_npz` 开启；为改善后的 kNN 图数据，不能当作 hnswlib 索引加载。 |
| `repaired.rann` | 可选 | `--save_rann` 开启；ANRG 图文件。 |

邻居不足时用 `-1` 和 `inf` 填充。正常结束返回 0，参数/加载/执行错误通常返回 1。
多入口在线查询是另一个程序 `hnsw_multi_entry_query`，不属于本主程序参数。
