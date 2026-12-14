#!/usr/bin/env python3
"""Preprocess .h5ad files under ./data with a standard scanpy QC pipeline.

Never modifies originals: all outputs go to data/processed/.
Tabula_Muris.h5ad is skipped by default (not needed for now).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "data" / "processed"
# Skipped unless explicitly passed via --files.
SKIP_BY_DEFAULT = {"Tabula_Muris.h5ad"}

sc.settings.verbosity = 1


def list_h5ads(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.glob("*.h5ad") if p.is_file())


def has_counts_like(X, sample_rows: int = 50) -> bool:
    """Heuristic: raw counts are mostly integers; log-norm data is not."""
    n = min(sample_rows, X.shape[0])
    block = X[:n]
    if hasattr(block, "toarray"):
        block = block.toarray()
    vals = np.asarray(block).ravel()
    vals = vals[vals > 0]
    if vals.size == 0:
        return False
    frac_int = np.mean(np.isclose(vals, np.round(vals), atol=1e-3))
    return bool(frac_int > 0.9 and vals.max() > 20)


def load_counts(path: Path) -> ad.AnnData:
    """Load AnnData, preferring raw counts when available."""
    print(f"  loading {path.name} ...", flush=True)
    adata = ad.read_h5ad(path)

    if adata.raw is not None:
        print("  using .raw as count matrix", flush=True)
        counts = adata.raw.to_adata()
        counts.obs = adata.obs.copy()
        # Keep useful embeddings/meta if present (not used for QC math).
        for key in ("X_umap", "X_pca"):
            if key in adata.obsm:
                counts.obsm[key] = adata.obsm[key].copy()
        for key in ("title", "organism", "citation", "schema_version"):
            if key in adata.uns:
                counts.uns[key] = adata.uns[key]
        adata = counts
    elif not has_counts_like(adata.X):
        print(
            "  warning: X does not look like counts and .raw is missing; "
            "continuing with X as-is",
            flush=True,
        )
    return adata


def detect_mito(adata: ad.AnnData) -> None:
    """Mark mitochondrial genes for human (MT-) and mouse (mt-)."""
    names = adata.var_names.astype(str)
    if "feature_name" in adata.var.columns:
        symbols = adata.var["feature_name"].astype(str)
    elif "gene_symbols" in adata.var.columns:
        symbols = adata.var["gene_symbols"].astype(str)
    else:
        symbols = names

    mito = (
        names.str.upper().str.startswith("MT-")
        | symbols.str.upper().str.startswith("MT-")
        | names.str.lower().str.startswith("mt-")
        | symbols.str.lower().str.startswith("mt-")
    )
    if hasattr(mito, "to_numpy"):
        mito = mito.to_numpy()
    adata.var["mt"] = np.asarray(mito, dtype=bool)


def preprocess_one(
    path: Path,
    out_dir: Path,
    *,
    min_genes: int,
    min_cells: int,
    max_mito: float,
    n_top_genes: int,
    n_pcs: int,
    max_cells: int | None,
) -> dict:
    t0 = time.time()
    adata = load_counts(path)
    n_cells_in, n_genes_in = map(int, adata.shape)

    if max_cells is not None and adata.n_obs > max_cells:
        print(f"  subsample {adata.n_obs} -> {max_cells} cells", flush=True)
        rng = np.random.default_rng(0)
        idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
        idx.sort()
        adata = adata[idx].copy()

    detect_mito(adata)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

    mito_before = float(np.nanmedian(adata.obs["pct_counts_mt"]))
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    if max_mito < 100:
        adata = adata[adata.obs["pct_counts_mt"] < max_mito].copy()

    n_after_filter = int(adata.n_obs)

    # Ensure numeric matrix
    if hasattr(adata.X, "astype"):
        adata.X = adata.X.astype(np.float32)

    # HVG on counts when possible (seurat_v3); otherwise after log1p (seurat).
    hvg_ok = False
    try:
        sc.pp.highly_variable_genes(
            adata, n_top_genes=n_top_genes, flavor="seurat_v3", subset=False
        )
        hvg_ok = "highly_variable" in adata.var.columns and bool(adata.var["highly_variable"].any())
    except Exception as e:
        print(f"  seurat_v3 HVG unavailable ({e}); will use seurat after log1p", flush=True)

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata

    if not hvg_ok:
        sc.pp.highly_variable_genes(
            adata, n_top_genes=n_top_genes, flavor="seurat", subset=False
        )

    n_hvg = int(adata.var["highly_variable"].sum())
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, n_comps=min(n_pcs, adata_hvg.n_vars - 1, adata_hvg.n_obs - 1))

    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]
    adata.uns["pca"] = adata_hvg.uns.get("pca", {})
    adata.uns["preprocess"] = {
        "source": path.name,
        "min_genes": min_genes,
        "min_cells": min_cells,
        "max_mito": max_mito,
        "n_top_genes": n_top_genes,
        "n_pcs": n_pcs,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / path.name
    print(f"  writing: {out_path}", flush=True)
    adata.write_h5ad(out_path, compression="gzip")

    elapsed = time.time() - t0
    summary = {
        "file": path.name,
        "output": str(out_path),
        "n_cells_in": n_cells_in,
        "n_genes_in": n_genes_in,
        "n_cells_out": int(adata.n_obs),
        "n_genes_out": int(adata.n_vars),
        "n_cells_after_filter": n_after_filter,
        "n_hvg": n_hvg,
        "median_pct_mt_before_filter": round(mito_before, 3),
        "elapsed_sec": round(elapsed, 1),
    }
    print(
        f"  done: {summary['n_cells_in']} -> {summary['n_cells_out']} cells, "
        f"{summary['n_genes_in']} -> {summary['n_genes_out']} genes, "
        f"HVG={n_hvg}, {elapsed:.1f}s",
        flush=True,
    )
    return summary


def write_report(summaries: list[dict], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Preprocess summary",
        "=" * 60,
        "",
    ]
    for s in summaries:
        lines.extend(
            [
                f"[{s['file']}]",
                f"  output          : {s['output']}",
                f"  cells           : {s['n_cells_in']} -> {s['n_cells_out']}",
                f"  genes           : {s['n_genes_in']} -> {s['n_genes_out']}",
                f"  highly variable : {s['n_hvg']}",
                f"  median %MT      : {s['median_pct_mt_before_filter']}",
                f"  elapsed (s)     : {s['elapsed_sec']}",
                "",
            ]
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path = report_path.with_suffix(".json")
    json_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nreport: {report_path}", flush=True)
    print(f"json  : {json_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess h5ad under ./data; writes only to data/processed/ (never overwrites originals)."
    )
    parser.add_argument("-i", "--input-dir", type=Path, default=DEFAULT_DATA, help="Input data dir")
    parser.add_argument("-o", "--out-dir", type=Path, default=DEFAULT_OUT, help="Output dir (default: data/processed)")
    parser.add_argument(
        "-f",
        "--files",
        nargs="*",
        default=None,
        help="Specific filenames (default: all *.h5ad except Tabula_Muris.h5ad)",
    )
    parser.add_argument("--min-genes", type=int, default=200, help="Min genes per cell")
    parser.add_argument("--min-cells", type=int, default=3, help="Min cells per gene")
    parser.add_argument("--max-mito", type=float, default=20.0, help="Max %% mitochondrial counts")
    parser.add_argument("--n-top-genes", type=int, default=2000, help="Number of HVGs")
    parser.add_argument("--n-pcs", type=int, default=50, help="PCA components")
    parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Optional subsample size (useful for huge datasets like SEA-AD/Tabula)",
    )
    parser.add_argument(
        "--skip-large-gb",
        type=float,
        default=15.0,
        help="Skip files larger than this many GiB unless listed in --files (0=never skip)",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"input dir not found: {args.input_dir}")

    if args.files:
        paths = [args.input_dir / name for name in args.files]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing: {', '.join(str(p) for p in missing)}")
    else:
        paths = list_h5ads(args.input_dir)
        if not paths:
            raise SystemExit(f"no .h5ad files in {args.input_dir}")
        skipped = [p for p in paths if p.name in SKIP_BY_DEFAULT]
        paths = [p for p in paths if p.name not in SKIP_BY_DEFAULT]
        for p in skipped:
            print(f"skip (deferred): {p.name}", flush=True)
        if args.skip_large_gb > 0:
            kept: list[Path] = []
            for p in paths:
                size_gb = p.stat().st_size / (1024**3)
                if size_gb > args.skip_large_gb:
                    print(f"skip large ({size_gb:.1f} GiB): {p.name}  (pass -f {p.name} to force)", flush=True)
                    continue
                kept.append(p)
            paths = kept

    print(f"preprocess {len(paths)} file(s)", flush=True)
    summaries: list[dict] = []
    failures: list[str] = []
    for path in paths:
        print(f"\n==> {path.name}", flush=True)
        try:
            summaries.append(
                preprocess_one(
                    path,
                    args.out_dir,
                    min_genes=args.min_genes,
                    min_cells=args.min_cells,
                    max_mito=args.max_mito,
                    n_top_genes=args.n_top_genes,
                    n_pcs=args.n_pcs,
                    max_cells=args.max_cells,
                )
            )
        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr, flush=True)
            failures.append(path.name)

    if summaries:
        write_report(summaries, args.out_dir / "preprocess_summary.txt")
        print("\n" + (args.out_dir / "preprocess_summary.txt").read_text(encoding="utf-8"))

    if failures:
        raise SystemExit(f"failed: {', '.join(failures)}")
    print("done.", flush=True)


if __name__ == "__main__":
    main()
