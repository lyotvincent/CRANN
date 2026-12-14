"""
Cross-dataset union index: shared X_pca (default 50-d) + dynamic ingest.

Layout under --union_dir:
  manifest.json
  Z.memmap / Z.npy          float32 [n, d]
  global_ids.npy            int64 [n]  (usually 0..n-1, stable)
  dataset_ids.npy           int32 [n]  (index into manifest.datasets)
  local_ids.npy             int64 [n]  (row within source dataset)
  labels.npy                int32 [n]  optional global label codes
  label_names.json          optional
  hnsw.index                hnswlib index (external label = global_id)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_DIM = 50
DEFAULT_HEADROOM = 1_000_000


@dataclass
class DatasetEntry:
    dataset_id: str
    source: str
    n: int
    global_start: int
    global_end: int  # exclusive
    label_key: str = "cell_type"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Manifest:
    dim: int = DEFAULT_DIM
    space: str = "l2"
    M: int = 16
    ef_construction: int = 100
    max_elements: int = 0
    n_total: int = 0
    next_global_id: int = 0
    datasets: list[DatasetEntry] = field(default_factory=list)
    z_path: str = "Z.memmap"
    index_path: str = "hnsw.index"
    notes: str = "X_pca union; external hnsw label == global_id"

    def dataset_index(self, dataset_id: str) -> int:
        for i, d in enumerate(self.datasets):
            if d.dataset_id == dataset_id:
                return i
        raise KeyError(dataset_id)

    def has_dataset(self, dataset_id: str) -> bool:
        return any(d.dataset_id == dataset_id for d in self.datasets)

    def to_dict(self) -> dict:
        return {
            "dim": self.dim,
            "space": self.space,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "max_elements": self.max_elements,
            "n_total": self.n_total,
            "next_global_id": self.next_global_id,
            "z_path": self.z_path,
            "index_path": self.index_path,
            "notes": self.notes,
            "datasets": [asdict(d) for d in self.datasets],
        }

    @staticmethod
    def from_dict(d: dict) -> "Manifest":
        ds = [DatasetEntry(**x) for x in d.get("datasets", [])]
        return Manifest(
            dim=int(d.get("dim", DEFAULT_DIM)),
            space=d.get("space", "l2"),
            M=int(d.get("M", 16)),
            ef_construction=int(d.get("ef_construction", 100)),
            max_elements=int(d.get("max_elements", 0)),
            n_total=int(d.get("n_total", 0)),
            next_global_id=int(d.get("next_global_id", 0)),
            z_path=d.get("z_path", "Z.memmap"),
            index_path=d.get("index_path", "hnsw.index"),
            notes=d.get("notes", ""),
            datasets=ds,
        )


def load_manifest(union_dir: Path) -> Manifest:
    path = Path(union_dir) / "manifest.json"
    return Manifest.from_dict(json.loads(path.read_text()))


def save_manifest(union_dir: Path, m: Manifest) -> None:
    union_dir = Path(union_dir)
    union_dir.mkdir(parents=True, exist_ok=True)
    (union_dir / "manifest.json").write_text(json.dumps(m.to_dict(), indent=2))
