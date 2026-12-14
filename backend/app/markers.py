"""Marker-gene scoring for a selected cell set (server-side only)."""
from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np

from . import ann_service

# Keep backed AnnData open — reopening multi-GB h5ads is ~10–20s each call.
_adata_cache: dict[str, Any] = {}
_adata_lock = threading.Lock()


_EXCLUDED_SYMBOL = re.compile(
    r"^MT-|^(?:MRP[LS]\d+[A-Z]*|RP[LS]\d+[A-Z]*(?:P\d+)?|RPLP[012](?:P\d+)?|RPSA(?:P\d+)?"
    r"|RNA(?:5S|5-8S|18S|28S|45S|47S)(?:[A-Z0-9-]*)|FAU|UBA52)$"
)


def marker_gene_mask(names, symbols):
    return np.fromiter(
        (not (_EXCLUDED_SYMBOL.search(str(name).strip().upper())
              or _EXCLUDED_SYMBOL.search(str(symbol).strip().upper()))
         for name, symbol in zip(names, symbols)),
        dtype=bool,
        count=len(names),
    )


def _benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.)
    return adjusted


def _get_backed_adata(ds: ann_service.DatasetInfo):
    assert ds.processed_path is not None
    with _adata_lock:
        cached = _adata_cache.get(ds.id)
        if cached is not None:
            return cached
        import anndata as ad

        cached = ad.read_h5ad(ds.processed_path, backed="r")
        _adata_cache[ds.id] = cached
        return cached


def _sample_background(n_cells: int, selected: np.ndarray, take: int, rng: np.random.Generator) -> np.ndarray:
    """Rejection-sample background ids without building a full boolean mask."""
    selected_set = set(int(i) for i in selected.tolist())
    out: list[int] = []
    # draw in batches
    while len(out) < take:
        need = take - len(out)
        cand = rng.integers(0, n_cells, size=max(need * 3, 64), endpoint=False)
        for c in cand.tolist():
            if c in selected_set:
                continue
            out.append(int(c))
            selected_set.add(int(c))  # avoid duplicates in background
            if len(out) >= take:
                break
    return np.asarray(out[:take], dtype=np.int64)


def compute_markers(
    *,
    dataset_id: str,
    local_ids: list[int],
    contrast: str = "rest_subsample",
    n_genes: int = 40,
    background_n: int = 800,
    seed: int = 0,
) -> dict[str, Any]:
    """Rank genes for selected cells vs a background set within one atlas.

    Fast path notes (CSR-backed h5ad):
      - Always read full rows with *sorted* indices: adata[rows, :].X
      - Exclude ribosomal and mitochondrial genes before testing in memory
      - Use Welch t-stat ranking (marker-like) instead of full scanpy Wilcoxon
    """
    if contrast != "rest_subsample":
        raise ann_service.AnnError(f"Unsupported contrast: {contrast}", status_code=400)

    st = ann_service._ensure_state()
    if dataset_id not in st.datasets:
        raise ann_service.AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    ds = st.datasets[dataset_id]
    if ds.processed_path is None or not ds.processed_path.is_file():
        raise ann_service.AnnError(
            "Processed h5ad not available for this atlas — cannot compute markers.",
            status_code=404,
        )

    ids = sorted({int(i) for i in local_ids if isinstance(i, (int, np.integer))})
    ids = [i for i in ids if 0 <= i < ds.n]
    if len(ids) < 3:
        raise ann_service.AnnError("Select at least 3 cells for marker genes.", status_code=400)
    if len(ids) > 400:
        # Cap for responsiveness; still representative for a box selection sample
        rng_cap = np.random.default_rng(seed)
        ids = sorted(rng_cap.choice(ids, size=400, replace=False).tolist())

    from scipy import sparse

    rng = np.random.default_rng(seed)
    selected = np.asarray(ids, dtype=np.int64)
    take_bg = min(int(background_n), 2000, max(ds.n - len(selected), 0))
    if take_bg < 20:
        raise ann_service.AnnError("Not enough background cells for contrast.", status_code=400)

    background = _sample_background(ds.n, selected, take_bg, rng)

    # Sort rows for sequential CSR reads; remember which are selected.
    row_idx = np.concatenate([selected, background])
    order = np.argsort(row_idx, kind="mergesort")
    rows_sorted = row_idx[order]
    is_selected = np.concatenate(
        [np.ones(len(selected), dtype=bool), np.zeros(len(background), dtype=bool)]
    )[order]

    adata = _get_backed_adata(ds)

    var_names = np.asarray(adata.var_names, dtype=str)
    symbols = np.asarray(adata.var["feature_name"], dtype=str) if "feature_name" in adata.var else var_names
    keep = marker_gene_mask(var_names, symbols)
    gene_idx = np.flatnonzero(keep)
    if not gene_idx.size:
        raise ann_service.AnnError("No genes remain after filtering ribosomal and mitochondrial genes.")
    var_names, symbols = var_names[keep], symbols[keep]

    # Critical: load ALL genes for sorted rows (CSR-friendly), then column-slice in RAM.
    with _adata_lock:
        X = adata[rows_sorted, :].X
    if sparse.issparse(X):
        X = X[:, gene_idx]
        X = X.toarray().astype(np.float32, copy=False)
    else:
        X = np.asarray(X, dtype=np.float32)[:, gene_idx]

    a = X[is_selected].astype(np.float64)
    b = X[~is_selected].astype(np.float64)
    na = max(int(a.shape[0]), 1)
    nb = max(int(b.shape[0]), 1)
    ma = a.mean(axis=0)
    mb = b.mean(axis=0)
    va = a.var(axis=0, ddof=1) / na
    vb = b.var(axis=0, ddof=1) / nb
    variance = va + vb
    tstat = np.divide(ma - mb, np.sqrt(variance), out=np.zeros_like(ma), where=variance > 0)
    df = np.divide(variance ** 2, va ** 2 / (na - 1) + vb ** 2 / (nb - 1), out=np.ones_like(ma), where=variance > 0)
    from scipy.stats import t
    p_all = np.where(variance > 0, 2 * t.sf(np.abs(tstat), df), np.where(ma == mb, 1., 0.))
    # Constant but different groups have an infinite statistic; keep JSON finite.
    tstat = np.where((variance == 0) & (ma != mb), np.sign(ma - mb) * 1e12, tstat)
    p_adjusted = _benjamini_hochberg(p_all)
    logfc = ma - mb  # difference of mean log1p expression, not log2 fold change

    # One-sided-ish enrichment: prefer genes higher in selected
    top_k = min(int(n_genes), int(tstat.size))
    top_idx = np.argpartition(-tstat, top_k - 1)[:top_k]
    top_idx = top_idx[np.argsort(-tstat[top_idx])]

    pvals = p_all[top_idx]
    pvals_adj = p_adjusted[top_idx]

    genes_out: list[dict] = []
    for j, gi in enumerate(top_idx.tolist()):
        col_a = a[:, gi]
        col_b = b[:, gi]
        genes_out.append(
            {
                "gene": str(var_names[gi]),
                "symbol": str(symbols[gi]),
                "score": float(tstat[gi]),
                "logfoldchange": float(logfc[gi]),
                "pval": float(pvals[j]),
                "pval_adj": float(pvals_adj[j]),
                "mean_selected": float(ma[gi]),
                "mean_background": float(mb[gi]),
                "pct_selected": float(np.mean(col_a > 0) * 100.0),
                "pct_background": float(np.mean(col_b > 0) * 100.0),
            }
        )

    # Compact heatmap payload: subsample cells × top genes, gene-wise z-score
    heat_n_sel = min(40, int(a.shape[0]))
    heat_n_bg = min(40, int(b.shape[0]))
    heat_genes = top_idx[: min(25, len(top_idx))]
    rng_h = np.random.default_rng(seed + 1)
    sel_pick = (
        np.sort(rng_h.choice(a.shape[0], size=heat_n_sel, replace=False))
        if a.shape[0] > heat_n_sel
        else np.arange(a.shape[0])
    )
    bg_pick = (
        np.sort(rng_h.choice(b.shape[0], size=heat_n_bg, replace=False))
        if b.shape[0] > heat_n_bg
        else np.arange(b.shape[0])
    )
    heat_mat = np.vstack([a[sel_pick][:, heat_genes], b[bg_pick][:, heat_genes]]).astype(np.float32)
    # z-score per gene (column)
    mu = heat_mat.mean(axis=0, keepdims=True)
    sd = heat_mat.std(axis=0, keepdims=True) + 1e-6
    heat_z = ((heat_mat - mu) / sd).clip(-2.5, 2.5)
    heat_groups = (["selected"] * len(sel_pick)) + (["background"] * len(bg_pick))
    heat_labels = [str(symbols[gi]) for gi in heat_genes.tolist()]

    return {
        "dataset_id": dataset_id,
        "contrast": contrast,
        "n_selected": int(len(selected)),
        "n_background": int(len(background)),
        "n_genes_tested": int(len(gene_idx)),
        "method": "welch_t_bh",
        "n_requested": len(set(local_ids)),
        "seed": seed,
        "selected_local_ids": selected.tolist(),
        "background_local_ids": background.tolist(),
        "source_signature": {"file": ds.processed_path.name, "bytes": ds.processed_path.stat().st_size, "mtime_ns": ds.processed_path.stat().st_mtime_ns},
        "gene_scope": "available genes excluding ribosomal and mitochondrial genes",
        "interpretation": "Exploratory cell-level Welch test with BH correction across tested genes. Neighbors are selected using expression and cells are not independent donor replicates; this is not a confirmatory disease comparison.",
        "genes": genes_out,
        "heatmap": {
            "genes": heat_labels,
            "groups": heat_groups,
            "z": heat_z.T.tolist(),  # genes × cells for Plotly heatmap
            "n_selected_shown": int(len(sel_pick)),
            "n_background_shown": int(len(bg_pick)),
        },
        "means": {
            "genes": [str(symbols[gi]) for gi in top_idx.tolist()],
            "selected": [float(ma[gi]) for gi in top_idx.tolist()],
            "background": [float(mb[gi]) for gi in top_idx.tolist()],
        },
    }
