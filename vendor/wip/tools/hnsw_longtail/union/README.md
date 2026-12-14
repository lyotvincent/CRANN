# 跨数据集 Union HNSW

实现已迁入可安装包：`hnsw_longtail.union`。

- 说明：[`python/hnsw_longtail/union/README.md`](../../../python/hnsw_longtail/union/README.md)
- 调用说明：[`python/hnsw_longtail/USAGE.md`](../../../python/hnsw_longtail/USAGE.md) §5
- 跨项目：[`docs/hnsw_longtail_跨项目调用说明.md`](../../../docs/hnsw_longtail_跨项目调用说明.md) §4.5

```bash
pip install -e ".[union]"
python -m hnsw_longtail.union.cli --help
# 兼容：
python -m tools.hnsw_longtail.union.cli --help
```
