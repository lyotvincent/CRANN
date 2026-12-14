from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from app import storage
from app.reference_visibility import HIDDEN_ATLAS_IDS

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "data" / "catalog"


class CatalogError(Exception):
    def __init__(self, message: str, status_code: int = 404):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def catalog_ready() -> bool:
    return (CATALOG_DIR / "index.json").is_file()


@lru_cache(maxsize=1)
def load_index() -> list[dict]:
    path = CATALOG_DIR / "index.json"
    if not path.is_file():
        raise CatalogError(
            "Catalog not found. Run: python scripts/export_catalog.py",
            status_code=503,
        )
    repo=storage.for_root(ROOT)
    repo.sync_catalog(CATALOG_DIR)
    return [entry for entry in repo.catalog() if entry["id"] not in HIDDEN_ATLAS_IDS]


@lru_cache(maxsize=32)
def load_meta(dataset_id: str) -> dict:
    if dataset_id in HIDDEN_ATLAS_IDS:
        raise CatalogError(f"Dataset not found: {dataset_id}")
    repo=storage.for_root(ROOT)
    if (CATALOG_DIR/'index.json').is_file():
        repo.sync_catalog(CATALOG_DIR)
        meta=repo.metadata(dataset_id)
        if meta is None:raise CatalogError(f"Dataset not found: {dataset_id}")
        return meta
    path=CATALOG_DIR/dataset_id/'meta.json'
    if not path.is_file():raise CatalogError(f"Dataset not found: {dataset_id}")
    return json.loads(path.read_text(encoding='utf-8'))



@lru_cache(maxsize=32)
def _full_cell_types(path: str, mtime_ns: int) -> list[dict]:
    import h5py
    from anndata.io import read_elem

    # Only read the annotation column; never load the expression matrix.
    with h5py.File(path, "r") as handle:
        if "cell_type" not in handle["obs"]:
            return []
        labels = pd.Series(read_elem(handle["obs"]["cell_type"])).astype("string").fillna("Unannotated")
    return [{"label": str(label), "count": int(count)} for label, count in labels.value_counts().items()]


def load_cell_types(dataset_id: str) -> dict:
    meta = load_meta(dataset_id)
    rows = meta.get("distributions", {}).get("cell_type", [])
    if any(row["label"] == "__other__" for row in rows):
        path = ROOT / "data" / "processed" / Path(meta["file"]).name
        if not path.is_file():
            raise CatalogError("Full cell-type annotations are unavailable for this atlas.", 503)
        rows = _full_cell_types(str(path), path.stat().st_mtime_ns)
    return {"id": dataset_id, "n_cells": meta["n_cells"], "distributions": {"cell_type": rows}}


@lru_cache(maxsize=16)
def _load_umap_df(dataset_id: str) -> pd.DataFrame:
    path = CATALOG_DIR / dataset_id / "umap.parquet"
    if not path.is_file():
        raise CatalogError(f"UMAP not available for: {dataset_id}")
    return pd.read_parquet(path)


def load_umap(dataset_id: str, color: str | None = None, max_points: int = 50_000) -> dict:
    meta = load_meta(dataset_id)
    df = _load_umap_df(dataset_id)
    if len(df) > max_points:
        df = df.sample(n=max_points, random_state=0)

    color_fields = meta.get("color_fields") or []
    if color is None:
        color = color_fields[0] if color_fields else None
    elif color not in df.columns:
        raise CatalogError(f"Color field not available: {color}", status_code=400)

    payload = {
        "id": dataset_id,
        "n": int(len(df)),
        "umap_1": df["umap_1"].astype(float).tolist(),
        "umap_2": df["umap_2"].astype(float).tolist(),
        "color_field": color,
        "color_fields": [c for c in color_fields if c in df.columns],
    }
    if color and color in df.columns:
        payload["colors"] = df[color].astype(str).tolist()
    else:
        payload["colors"] = None
    return payload


def clear_cache() -> None:
    storage.for_root(ROOT).sync_catalog(CATALOG_DIR)
    load_index.cache_clear()
    load_meta.cache_clear()
    _full_cell_types.cache_clear()
    _load_umap_df.cache_clear()
