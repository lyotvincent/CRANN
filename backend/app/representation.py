"""Versioned, frozen RNA projection shared by atlas ingestion and file queries."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from . import ann_service as ann

ROOT = Path(__file__).resolve().parents[2]
PREPROCESS_VERSION = "panel-relative-log1p-1e4-v1"
MIN_COVERAGE = .98
QUERY_COVERAGE_WARNING_THRESHOLD = .80


def gene_key(value):
    value = str(value).strip()
    return re.sub(r"\.[0-9]+$", "", value) if re.match(r"^ENS[A-Z]*G[0-9]+\.[0-9]+$", value) else value


def gene_positions(var, genes, aliases=None):
    """Canonical IDs first; never silently resolve ambiguous/duplicate symbols."""
    lookup = {}
    for position, name in enumerate(var.index):
        key = gene_key(name)
        if key in lookup:
            raise ann.AnnError(f"Duplicate canonical gene ID: {key}")
        lookup[key] = position
    symbols = {}
    for column in ("feature_name", "gene_symbols"):
        if column in var:
            for position, value in enumerate(var[column].astype(str)):
                symbols.setdefault(value, set()).add(position)
    for symbol, canonical in (aliases or {}).items():
        if symbol != canonical and symbol in lookup and canonical in lookup and lookup[symbol] != lookup[canonical]:
            raise ann.AnnError(f"Both symbol and canonical ID were supplied for {canonical}; merge duplicate gene columns first.")
        if symbol in lookup and canonical not in lookup:
            lookup[canonical] = lookup[symbol]
    positions = []
    for gene in genes:
        position = lookup.get(gene)
        if position is None:
            candidates = symbols.get(gene, set())
            if len(candidates) == 1:
                position = next(iter(candidates))
        positions.append(-1 if position is None else position)
    used = [p for p in positions if p >= 0]
    if len(used) != len(set(used)):
        raise ann.AnnError("Multiple model genes map to one input column.")
    return np.asarray(positions, dtype=np.int64)


def normalize_panel(values, positions, input_scale, *, min_coverage=MIN_COVERAGE):
    if input_scale not in {"counts", "log1p_total_1e4"}:
        raise ann.AnnError("Declare counts or log1p_total_1e4 expression input.")
    coverage = float(np.mean(positions >= 0))
    if coverage < min_coverage:
        raise ann.AnnError(f"Unified model gene coverage {coverage:.1%}; requires {min_coverage:.0%}. Upload a full gene expression matrix.")
    selected = positions >= 0
    block = values[:, positions[selected]]
    block = block.toarray() if sparse.issparse(block) else np.asarray(block)
    block = np.asarray(block, dtype=np.float64)
    if not np.isfinite(block).all() or (block < 0).any():
        raise ann.AnnError("Expression must be finite and nonnegative; scaled/residual matrices are unsupported.")
    if input_scale == "log1p_total_1e4":
        if block.size and block.max() > 30:
            raise ann.AnnError("Log-expression values exceed the supported range.")
        block = np.expm1(block)
    panel = np.zeros((block.shape[0], len(positions)), dtype=np.float64)
    panel[:, selected] = block
    totals = panel.sum(axis=1)
    detected = (panel > 0).sum(axis=1)
    valid = (totals > 0) & (detected >= 5)
    panel *= np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)[:, None]
    return np.log1p(panel).astype(np.float32), valid, detected, coverage


def transform(normalized, arrays):
    from threadpoolctl import threadpool_limits
    scaled = np.clip((normalized - arrays["mean"]) / arrays["scale"], -10, 10)
    with threadpool_limits(limits=8):
        return ((scaled - arrays["pca_mean"]) @ arrays["components"].T).astype(np.float32)


@lru_cache(maxsize=3)
def load_model(folder_string, metadata_stamp):
    folder = Path(folder_string)
    metadata = json.loads((folder / "metadata.json").read_text())
    if metadata.get('genes'):
        panel = hashlib.sha256('\n'.join(metadata['genes']).encode()).hexdigest()[:20]
        if panel != metadata.get('gene_panel_id'):
            raise ann.AnnError('Unified gene panel checksum mismatch.', 503)
    actual = hashlib.sha256((folder / "projection.npz").read_bytes()).hexdigest()
    if actual != metadata["projection_sha256"]:
        raise ann.AnnError("Unified projection checksum mismatch.", 503)
    with np.load(folder / "projection.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    if metadata.get('genes'):
        n = len(metadata['genes'])
        if arrays['components'].shape != (metadata['dimension'], n) or any(arrays[key].shape != (n,) for key in ['mean', 'scale', 'pca_mean']):
            raise ann.AnnError('Unified model dimensions disagree with its gene panel.', 503)
        if not all(np.isfinite(value).all() for value in arrays.values()) or (arrays['scale'] <= 0).any():
            raise ann.AnnError('Unified projection parameters are invalid.', 503)
    if metadata.get('representation_kind') == 'harmony_symphony':
        k = arrays['symphony_centroids'].shape[0]
        if (arrays['symphony_centroids'].shape != (k,metadata['dimension']) or arrays['symphony_n_ref'].shape != (k,)
            or arrays['symphony_c_ref'].shape != (k,metadata['dimension']) or arrays['symphony_sigma'].shape != (1,)
            or np.any(arrays['symphony_n_ref']<=0) or arrays['symphony_sigma'][0]<=0):
            raise ann.AnnError('Invalid compressed Symphony reference dimensions or weights.',503)
    return {"metadata": metadata, "arrays": arrays}


def active_model():
    pointer = ROOT / "data/ann/union.json"
    if not pointer.is_file():
        return None
    info = json.loads(pointer.read_text())
    if not info.get("model_dir"):
        return None
    folder = Path(info["model_dir"])
    model = load_model(str(folder), (folder / "metadata.json").stat().st_mtime_ns)
    if model["metadata"]["model_id"] != info.get("model_id"):
        raise ann.AnnError("Index and projection model IDs disagree.", 503)
    return model


def project(values, var, input_scale, model=None, batch_ids=None, apply_mapping=True):
    model = model or active_model()
    if model is None:
        raise ann.AnnError("Unified projection model is not installed.", 503)
    meta, arrays = model["metadata"], model["arrays"]
    positions = gene_positions(var, meta["genes"], meta.get("symbol_to_gene"))
    normalized, valid, detected, coverage = normalize_panel(
        values, positions, input_scale, min_coverage=0,
    )
    vectors = transform(normalized, arrays)
    mapping = None
    if apply_mapping and meta.get('representation_kind') == 'harmony_symphony' and valid.any():
        from . import symphony
        labels = np.asarray(batch_ids, dtype=str)[valid] if batch_ids is not None else None
        vectors[valid], mapping = symphony.map_query(vectors[valid], arrays, labels)
    return vectors, valid, detected, {"mapping": mapping, "model_id": meta["model_id"], "gene_panel_id": meta["gene_panel_id"],
        "preprocess_version": meta["preprocess_version"], "gene_coverage": coverage,
        "matched_model_genes": int((positions >= 0).sum()), "model_genes": len(positions),
        "extra_input_columns_ignored": len(var) - int((positions >= 0).sum()),
        "normalization": meta["normalization"], "input_scale": input_scale,
        "missing_gene_policy": "Absent panel genes are filled with zero abundance."}
