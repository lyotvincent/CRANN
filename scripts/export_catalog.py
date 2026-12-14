#!/usr/bin/env python3
"""Export lightweight catalog JSON + sampled UMAP from processed h5ad files."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED = ROOT / "data" / "processed"
DEFAULT_OUT = ROOT / "data" / "catalog"

DIST_COLS = [
    "cell_type",
    "tissue",
    "assay",
    "disease",
    "sex",
    "development_stage",
    "donor_id",
    "organism",
]
COLOR_COLS = ["cell_type", "tissue", "assay", "disease", "sex", "development_stage"]
QC_COLS = [
    "n_genes_by_counts",
    "total_counts",
    "pct_counts_mt",
    "n_genes",
    "n_counts",
    "percent_mito",
]
MAX_CATEGORIES = 40
UMAP_SAMPLE = 50_000

# Display names shown in the web UI (keyed by processed filename).
DISPLAY_TITLES: dict[str, str] = {
    "SEA-AD.h5ad": "SEA-AD (Human Brain MTG)",
    "Tabula.h5ad": "Tabula Sapiens (All Cells)",
    "HBCAnon.h5ad": "Human Brain Atlas 1.0 (非神经元)",
    "Lung.h5ad": "Human Lung Cell Atlas (HLCA)",
    "immune.h5ad": "Immune Cell Atlas",
    "HBC.h5ad": "Human Breast Cancer Single Cell Atlas",
    "Tabula_Muris.h5ad": "Tabula Muris Senis (10x)",
    "Hearts.h5ad": "Cells of the adult human heart",
    "thymic.h5ad": "A cell atlas of human thymic development",
}


def slug_id(filename: str) -> str:
    stem = Path(filename).stem
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-").lower()
    return slug or "dataset"


def value_counts_dict(series: pd.Series, top_n: int | None = MAX_CATEGORIES) -> list[dict]:
    vc = series.astype(str).fillna("NA").value_counts()
    items = [{"label": str(k), "count": int(v)} for k, v in (vc if top_n is None else vc.head(top_n)).items()]
    if top_n is not None and len(vc) > top_n:
        other = int(vc.iloc[top_n:].sum())
        items.append({"label": "__other__", "count": other})
    return items


def qc_summary(obs: pd.DataFrame) -> dict:
    out: dict = {}
    for col in QC_COLS:
        if col not in obs.columns:
            continue
        s = pd.to_numeric(obs[col], errors="coerce")
        if s.notna().sum() == 0:
            continue
        out[col] = {
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "p05": round(float(s.quantile(0.05)), 4),
            "p95": round(float(s.quantile(0.95)), 4),
        }
    return out


def safe_uns(adata: ad.AnnData, key: str, default=None):
    try:
        if key in adata.uns:
            val = adata.uns[key]
            if isinstance(val, (np.ndarray,)):
                return val.tolist()
            if hasattr(val, "item") and np.ndim(val) == 0:
                return val.item()
            if isinstance(val, dict):
                return {str(k): (v.item() if hasattr(v, "item") and np.ndim(v) == 0 else v) for k, v in val.items()}
            return val if isinstance(val, (str, int, float, bool, list, dict)) else str(val)
    except Exception:
        pass
    return default


def find_umap_key(obsm_keys: list[str]) -> str | None:
    """Accept common UMAP key spellings (e.g. X_umap vs X_UMAP)."""
    lower_map = {k.lower(): k for k in obsm_keys}
    for cand in ("x_umap", "x_umap_"):
        if cand in lower_map:
            return lower_map[cand]
    for k in obsm_keys:
        if "umap" in k.lower():
            return k
    return None


def export_one(path: Path, out_dir: Path, max_umap: int, seed: int) -> dict:
    t0 = time.time()
    ds_id = slug_id(path.name)
    ds_dir = out_dir / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    print(f"==> {path.name} -> {ds_id}", flush=True)
    adata = ad.read_h5ad(path, backed="r")
    n_cells, n_genes = map(int, adata.shape)

    title = DISPLAY_TITLES.get(path.name) or safe_uns(adata, "title") or path.stem
    organism = safe_uns(adata, "organism")
    if organism is None and "organism" in adata.obs.columns:
        organism = str(adata.obs["organism"].astype(str).mode().iloc[0])
    citation = safe_uns(adata, "citation")
    if isinstance(citation, str) and len(citation) > 500:
        citation = citation[:497] + "..."
    schema_version = safe_uns(adata, "schema_version")
    preprocess = safe_uns(adata, "preprocess", {})

    n_hvg = 0
    if "highly_variable" in adata.var.columns:
        try:
            n_hvg = int(np.asarray(adata.var["highly_variable"]).sum())
        except Exception:
            n_hvg = 0

    obsm_keys = list(adata.obsm.keys()) if adata.obsm is not None else []
    umap_key = find_umap_key(obsm_keys)
    distributions: dict[str, list[dict]] = {}
    for col in DIST_COLS:
        if col in adata.obs.columns:
            distributions[col] = value_counts_dict(adata.obs[col], None if col == "cell_type" else MAX_CATEGORIES)

    meta = {
        "id": ds_id,
        "file": path.name,
        "title": title,
        "organism": organism,
        "citation": citation,
        "schema_version": schema_version,
        "n_cells": n_cells,
        "n_genes": n_genes,
        "n_hvg": n_hvg,
        "size_bytes": path.stat().st_size,
        "obsm_keys": obsm_keys,
        "obs_columns": list(adata.obs.columns),
        "distributions": distributions,
        "qc": qc_summary(adata.obs),
        "preprocess": preprocess if isinstance(preprocess, dict) else {},
        "color_fields": [c for c in COLOR_COLS if c in adata.obs.columns],
        "has_umap": umap_key is not None,
        "umap_key": umap_key,
    }

    umap_n = 0
    if umap_key is not None:
        rng = np.random.default_rng(seed)
        n_sample = min(max_umap, n_cells)
        idx = rng.choice(n_cells, size=n_sample, replace=False)
        idx.sort()
        # Backed AnnData: slice then materialize
        umap = np.asarray(adata.obsm[umap_key][idx])
        cols = {"umap_1": umap[:, 0].astype(np.float32), "umap_2": umap[:, 1].astype(np.float32)}
        for col in COLOR_COLS:
            if col in adata.obs.columns:
                cols[col] = adata.obs[col].iloc[idx].astype(str).to_numpy()
        df = pd.DataFrame(cols)
        umap_path = ds_dir / "umap.parquet"
        df.to_parquet(umap_path, index=False)
        umap_n = len(df)
        meta["umap_n"] = umap_n
        print(f"  umap sample: {umap_n} (key={umap_key})", flush=True)
    else:
        meta["umap_n"] = 0
        print("  no UMAP embedding key found", flush=True)

    meta_path = ds_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        adata.file.close()
    except Exception:
        pass

    elapsed = round(time.time() - t0, 1)
    print(f"  done {n_cells} cells, {n_genes} genes, {elapsed}s", flush=True)

    return {
        "id": ds_id,
        "file": path.name,
        "title": title,
        "organism": organism,
        "n_cells": n_cells,
        "n_genes": n_genes,
        "n_hvg": n_hvg,
        "size_bytes": path.stat().st_size,
        "has_umap": meta["has_umap"],
        "umap_n": umap_n,
        "citation": citation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export catalog from processed h5ad")
    parser.add_argument("-i", "--input-dir", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("-o", "--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("-f", "--files", nargs="*", default=None, help="Specific filenames")
    parser.add_argument("--max-umap", type=int, default=UMAP_SAMPLE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"input dir not found: {args.input_dir}")

    if args.files:
        paths = [args.input_dir / name for name in args.files]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing: {', '.join(str(p) for p in missing)}")
    else:
        paths = sorted(p for p in args.input_dir.glob("*.h5ad") if p.is_file())

    if not paths:
        raise SystemExit(f"no .h5ad in {args.input_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"export {len(paths)} dataset(s) -> {args.out_dir}", flush=True)

    index: list[dict] = []
    failures: list[str] = []
    for path in paths:
        try:
            index.append(export_one(path, args.out_dir, args.max_umap, args.seed))
        except Exception as e:
            print(f"  FAILED {path.name}: {e}", file=sys.stderr, flush=True)
            failures.append(path.name)

    index_path = args.out_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nindex: {index_path} ({len(index)} datasets)", flush=True)

    if failures:
        raise SystemExit(f"failed: {', '.join(failures)}")
    print("done.", flush=True)


if __name__ == "__main__":
    main()
