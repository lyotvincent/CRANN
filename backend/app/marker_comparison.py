"""Expression contrasts from reference cohorts and private query groups."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from pathlib import Path
import threading

import numpy as np
from scipy import sparse
from scipy.stats import t

from . import ann_service, marker_pseudobulk, markers, query_upload

AnnError = ann_service.AnnError
UNION_BACKGROUND_LIMIT = 12000
_full_scan_lock = threading.Lock()


@dataclass
class Stats:
    n: int
    total: np.ndarray
    square: np.ndarray
    detected: np.ndarray

    def columns(self, idx):
        return Stats(self.n, self.total[idx], self.square[idx], self.detected[idx])

    def without(self, other):
        return Stats(self.n - other.n, self.total - other.total,
                     self.square - other.square, self.detected - other.detected)


_full_atlas_stats: dict[Path, tuple[int, Stats]] = {}


@dataclass
class Cohort:
    key: str
    title: str
    names: np.ndarray
    symbols: np.ndarray
    stats: Stats
    preview: np.ndarray
    ids: np.ndarray | None = None
    parts: dict[str, "Cohort"] | None = None
    eligible_n: int | None = None


def _summarize(matrix):
    matrix = matrix.astype(np.float64, copy=False)
    if sparse.issparse(matrix):
        total = np.asarray(matrix.sum(axis=0)).ravel()
        square = np.asarray(matrix.power(2).sum(axis=0)).ravel()
        detected = np.asarray((matrix > 0).sum(axis=0)).ravel()
    else:
        total = matrix.sum(axis=0)
        square = np.einsum("ij,ij->j", matrix, matrix)
        detected = np.count_nonzero(matrix > 0, axis=0)
    return Stats(matrix.shape[0], total, square, detected)


def _atlas_rows(adata, rows):
    with markers._adata_lock:
        return adata.X[rows, :]


def _atlas_totals(adata, path, stamp):
    cached = _full_atlas_stats.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    fingerprint = sha256(f"v1:{path.resolve()}:{stamp}:{path.stat().st_size}".encode()).hexdigest()
    cache = path.parent / ".marker-expression-stats" / (fingerprint + ".npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            stats = Stats(adata.n_obs, saved["total"], saved["square"], saved["detected"])
        _full_atlas_stats[path] = (stamp, stats)
        return stats
    total = np.zeros(adata.n_vars)
    square = np.zeros(adata.n_vars)
    detected = np.zeros(adata.n_vars, dtype=np.int64)
    with markers._adata_lock:
        matrix = adata.X
    for start in range(0, adata.n_obs, 2048):
        with markers._adata_lock:
            rows = matrix[start:start + 2048, :]
        part = _summarize(rows)
        total += part.total
        square += part.square
        detected += part.detected
    stats = Stats(adata.n_obs, total, square, detected)
    cache.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as temporary:
        name = Path(temporary.name)
        try:
            np.savez(temporary, total=total, square=square, detected=detected)
            temporary.flush()
            os.replace(name, cache)
        finally:
            name.unlink(missing_ok=True)
    _full_atlas_stats[path] = (stamp, stats)
    return stats


def _dense(matrix):
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def _preview(matrix, rng):
    indices = rng.choice(matrix.shape[0], min(40, matrix.shape[0]), replace=False)
    return _dense(matrix[indices, :])


def _input_cohort(job, query_index, rng, minimum):
    opts = job["options"]
    if opts["kind"] != "expression":
        raise AnnError("An expression file is required for input-cell comparisons.")
    report = query_upload.report(job["id"], query_index)
    members = set(report["query"].get("member_cell_ids", ()))
    if not members:
        raise AnnError("The saved report does not contain input group membership.")
    max_cells = query_upload.MAX_CUSTOM_CELLS if opts.get('query_source') == 'custom_umap' else query_upload.MAX_CELLS
    ids, genes, values = query_upload.parse_upload(Path(job["path"]), "expression", 0, max_cells=max_cells)
    selected = np.flatnonzero([cell in members for cell in ids])
    if len(selected) < minimum:
        raise AnnError(f"At least {minimum} input cells are required.")
    sampled = rng.choice(len(selected), min(40, len(selected)), replace=False)
    previews = np.empty((len(sampled), len(genes)), dtype=np.float64)
    total = np.zeros(len(genes))
    square = np.zeros(len(genes))
    detected = np.zeros(len(genes), dtype=np.int64)
    for start in range(0, len(selected), query_upload.QUERY_READ_ROWS):
        stop = min(start + query_upload.QUERY_READ_ROWS, len(selected))
        block = values[selected[start:stop]].astype(np.float64)
        if opts["expression_scale"] == "counts":
            totals = block.sum(axis=1)
            block *= np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)[:, None]
            np.log1p(block, out=block)
        part = _summarize(block)
        total += part.total
        square += part.square
        detected += part.detected
        in_block = (sampled >= start) & (sampled < stop)
        previews[in_block] = block[sampled[in_block] - start]
    stats = Stats(len(selected), total, square, detected)
    genes = np.asarray(genes, dtype=str)
    return Cohort("input", "Input cells", genes, genes, stats, previews)



@contextmanager
def _open_reference(ds, lightweight):
    if not lightweight:
        yield markers._get_backed_adata(ds)
        return
    # Union backgrounds only need expression and gene metadata. Avoid loading
    # millions of observation annotations or caching eight backed AnnData objects.
    import h5py
    from anndata.io import read_elem, sparse_dataset

    with h5py.File(ds.processed_path) as handle:
        storage = handle["X"]
        matrix = sparse_dataset(storage) if isinstance(storage, h5py.Group) else storage
        var = read_elem(handle["var"])
        yield SimpleNamespace(X=matrix, var=var, var_names=var.index,
                              n_obs=matrix.shape[0], n_vars=matrix.shape[1])


def _atlas_cohort(spec, rng, *, target=None, minimum=2, lightweight=False):
    ds = ann_service._ensure_state().datasets.get(spec.dataset_id)
    if ds is None or ds.processed_path is None or not ds.processed_path.is_file():
        raise AnnError("Expression data are unavailable for this reference atlas.", 404)
    with _open_reference(ds, lightweight) as adata:
        return _reference_stats(spec, rng, target, minimum, ds, adata)


def _reference_stats(spec, rng, target, minimum, ds, adata):
    names = np.asarray(adata.var_names, dtype=str)
    symbols = np.asarray(adata.var["feature_name"], dtype=str) if "feature_name" in adata.var else names
    matching = target.parts.get(ds.id) if target and target.parts else target
    matching = matching if matching and matching.key == ds.id else None
    excluded = matching.ids if matching is not None else np.empty(0, dtype=np.int64)
    if spec.kind == "atlas_cells":
        ids = np.asarray(sorted(set(spec.local_ids)), dtype=np.int64)
        if ids.size and (ids[0] < 0 or ids[-1] >= adata.n_obs):
            raise AnnError("The comparison includes an unknown reference cell.")
        ids = np.setdiff1d(ids, excluded, assume_unique=True)
        if ids.size == 0 and minimum == 1:
            return None
        if ids.size < minimum:
            raise AnnError("Select at least 3 calculation cells and 2 background cells after excluding overlaps.")
        matrix = _atlas_rows(adata, ids)
        return Cohort(ds.id, ds.title, names, symbols, _summarize(matrix), _preview(matrix, rng), ids)
    count = adata.n_obs - excluded.size
    if count == 0 and minimum == 1:
        return None
    if count < minimum:
        raise AnnError("At least 2 background cells must remain after excluding overlaps.")
    if spec.kind == "atlas_sample":
        take = min(spec.sample_n, count)
        if take == count:
            ids = np.setdiff1d(np.arange(adata.n_obs, dtype=np.int64), excluded, assume_unique=True)
        else:
            ids = np.sort(markers._sample_background(adata.n_obs, excluded, take, rng))
        matrix = _atlas_rows(adata, ids)
        return Cohort(ds.id, ds.title, names, symbols, _summarize(matrix), _preview(matrix, rng), ids)
    if not _full_scan_lock.acquire(blocking=False):
        raise AnnError("A full-atlas background is being prepared. Try again shortly.", 503)
    try:
        stats = _atlas_totals(adata, ds.processed_path, ds.processed_path.stat().st_mtime_ns)
    finally:
        _full_scan_lock.release()
    if excluded.size:
        stats = stats.without(matching.stats)
    ids = np.sort(markers._sample_background(adata.n_obs, excluded, min(count, 40), rng))
    return Cohort(ds.id, ds.title, names, symbols, stats, _dense(_atlas_rows(adata, ids)))


def _align(a, b):
    def unique(values):
        counts = Counter(values)
        return {value: i for i, value in enumerate(values) if counts[value] == 1 and value}
    keys_a = [query_upload.gene_key(name) for name in a.names]
    keys_b = [query_upload.gene_key(name) for name in b.names]
    a_ids, b_ids = unique(keys_a), unique(keys_b)
    matched = [(i, b_ids[key]) for key, i in a_ids.items() if key in b_ids]
    used_a, used_b = ({i for i, _ in matched}, {j for _, j in matched})
    b_symbols = unique(b.symbols)
    for symbol, i in unique(a.symbols).items():
        j = b_symbols.get(symbol)
        if j is None or i in used_a or j in used_b:
            continue
        if keys_a[i].startswith("ENS") and keys_b[j].startswith("ENS"):
            continue
        matched.append((i, j))
    if not matched:
        raise AnnError("These cell groups have no unambiguously shared genes.")
    return np.asarray(matched, dtype=np.int64).T


def _combine_cohorts(parts, title, rng, minimum):
    if not parts or sum(part.stats.n for part in parts) < minimum:
        raise AnnError("Select at least 3 calculation cells and 2 background cells after excluding overlaps.")
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    alignments = [dict(zip(*_align(first, part))) for part in parts[1:]]
    shared = sorted(set(range(len(first.names))).intersection(*(set(match) for match in alignments)))
    if not shared:
        raise AnnError("The contributing atlases have no unambiguously shared genes.")
    columns = [np.asarray(shared, dtype=np.int64)] + [
        np.asarray([match[i] for i in shared], dtype=np.int64) for match in alignments
    ]
    counts = np.array([part.stats.n for part in parts])
    total = int(counts.sum())
    endpoints = counts.cumsum()
    indices = rng.choice(total, min(40, total), replace=False)
    allocation = np.bincount(np.searchsorted(endpoints, indices, side="right"), minlength=len(parts))
    preview = np.vstack([part.preview[:size, cols] for part, cols, size in zip(parts, columns, allocation)])
    stats = Stats(
        total,
        sum(part.stats.total[cols] for part, cols in zip(parts, columns)),
        sum(part.stats.square[cols] for part, cols in zip(parts, columns)),
        sum(part.stats.detected[cols] for part, cols in zip(parts, columns)),
    )
    return Cohort("pooled", title, first.names[shared], first.symbols[shared], stats, preview,
                  parts={part.key: part for part in parts})


def _cohort(spec, rng, *, job=None, query_index=None, target=None):
    minimum = 2 if target else 3
    if spec.kind == "input":
        if job is None or query_index is None:
            raise AnnError("Open the original private query to compare input cells.", 403)
        if target and target.key == "input":
            raise AnnError("Choose different calculation and background cells.")
        return _input_cohort(job, query_index, rng, minimum)
    if spec.kind == "pooled_cells":
        parts = [_atlas_cohort(SimpleNamespace(kind="atlas_cells", **group.model_dump()),
                               rng, target=target, minimum=1, lightweight=True) for group in spec.atlas_groups]
        return _combine_cohorts([part for part in parts if part], "All returned cells", rng, minimum)
    if spec.kind in ("union_all", "atlas_selection"):
        atlas_ids = spec.dataset_ids if spec.kind == "atlas_selection" else None
        return _union_background(rng, target, minimum, spec.sample_n, atlas_ids)
    return _atlas_cohort(spec, rng, target=target, minimum=minimum)


def _union_background(rng, target, minimum, sample_n, atlas_ids):
    selected = target.parts if target and target.parts else ({target.key: target} if target else {})
    eligible = []
    datasets = ann_service._ensure_state().datasets
    if atlas_ids is not None and any(id not in datasets for id in atlas_ids):
        raise AnnError("The background includes an unknown reference atlas.", 404)
    selected_atlases = set(atlas_ids) if atlas_ids is not None else None
    for ds in datasets.values():
        if selected_atlases is not None and ds.id not in selected_atlases:
            continue
        if ds.processed_path is None or not ds.processed_path.is_file():
            if selected_atlases is not None:
                raise AnnError("Expression data are unavailable for one of the selected atlases.", 404)
            continue
        excluded = selected.get(ds.id)
        count = ds.n - (len(excluded.ids) if excluded is not None else 0)
        if count > 0:
            eligible.append((ds.id, count))
    total = sum(count for _, count in eligible)
    limit = min(sample_n, UNION_BACKGROUND_LIMIT, total)
    if limit < minimum:
        raise AnnError("Too few eligible reference cells remain for comparison.")
    # Reserve one cell per atlas, then apportion the remaining quota by population.
    counts = np.array([count for _, count in eligible], dtype=np.int64)
    if limit == total:
        sizes = counts
    else:
        minimum_per_atlas = 1 if limit >= len(counts) else 0
        reserved = minimum_per_atlas * len(counts)
        quota = (counts - minimum_per_atlas) * ((limit - reserved) / (total - reserved))
        sizes = minimum_per_atlas + np.floor(quota).astype(np.int64)
        remaining = limit - int(sizes.sum())
        sizes[np.argsort(-(quota % 1), kind="stable")[:remaining]] += 1
    parts = []
    for (dataset_id, _), size in zip(eligible, sizes):
        if not size:
            continue
        part = _atlas_cohort(SimpleNamespace(kind="atlas_sample", dataset_id=dataset_id, sample_n=int(size)),
                             rng, target=target, minimum=1, lightweight=True)
        parts.append(part)
    title = "All reference atlases" if atlas_ids is None else "Selected reference atlases"
    combined = _combine_cohorts(parts, title, rng, minimum)
    combined.eligible_n = total
    return combined


def _welch(a, b, delta):
    va = np.maximum(a.square - a.total ** 2 / a.n, 0) / (a.n * (a.n - 1))
    vb = np.maximum(b.square - b.total ** 2 / b.n, 0) / (b.n * (b.n - 1))
    variance = va + vb
    score = np.divide(delta, np.sqrt(variance), out=np.sign(delta) * 1e12, where=variance > 0)
    denom = va ** 2 / (a.n - 1) + vb ** 2 / (b.n - 1)
    df = np.divide(variance ** 2, denom, out=np.ones_like(denom), where=denom > 0)
    pval = np.where(variance > 0, 2 * t.sf(np.abs(score), df), np.where(delta == 0, 1., 0.))
    return score, pval, markers._benjamini_hochberg(pval)


def _paired_reference_test(a, b, selected_columns, n_genes):
    a_parts = a.parts or {a.key: a}
    b_parts = b.parts or {b.key: b}
    overlap = sorted(key for key in a_parts.keys() & b_parts.keys()
                     if a_parts[key].ids is not None and b_parts[key].ids is not None)
    if len(overlap) < 2:
        return None
    datasets = ann_service._ensure_state().datasets
    atlas_inputs = []
    for key in overlap:
        ds = datasets.get(key)
        if ds is None or ds.processed_path is None:
            continue
        target, background = a_parts[key], b_parts[key]
        if a is target:
            columns = selected_columns
        else:
            mapping = dict(zip(*_align(a, target)))
            if not all(idx in mapping for idx in selected_columns):
                continue
            columns = np.asarray([mapping[idx] for idx in selected_columns])
        atlas_inputs.append((ds.processed_path, target.ids, background.ids, columns))
    if len(atlas_inputs) < 2:
        return None
    return marker_pseudobulk.fit(atlas_inputs, n_genes)


def compute(body, *, job=None, query_index=None):
    rng = np.random.default_rng(body.seed)
    a = _cohort(body.target, rng, job=job, query_index=query_index)
    b = _cohort(body.background, rng, job=job, query_index=query_index, target=a)
    same_atlas = a.key == b.key and not a.parts and not b.parts
    ia, ib = (np.arange(len(a.names)),) * 2 if same_atlas else _align(a, b)
    keep = markers.marker_gene_mask(a.names[ia], a.symbols[ia]) & markers.marker_gene_mask(b.names[ib], b.symbols[ib])
    ia, ib = ia[keep], ib[keep]
    if not len(ia):
        raise AnnError("No shared genes remain after filtering ribosomal and mitochondrial genes.")
    ma, mb = a.stats.total[ia] / a.stats.n, b.stats.total[ib] / b.stats.n
    pa = a.stats.detected[ia] * 100. / a.stats.n
    pb = b.stats.detected[ib] * 100. / b.stats.n
    paired = None if same_atlas else _paired_reference_test(a, b, ia, body.n_genes)
    if same_atlas:
        score, pval, qval = _welch(a.stats.columns(ia), b.stats.columns(ib), ma - mb)
        order = np.argsort(-score, kind="stable")[:body.n_genes]
    elif paired is not None:
        tested, effect, score, pval, ranked, donor_pairs, atlas_count = paired
        qval = markers._benjamini_hochberg(pval)
        order = tested[ranked]
        ranking = dict(zip(order, ranked))
    else:
        order = np.argsort(-np.abs(pa - pb), kind="stable")[:body.n_genes]
    genes = []
    for idx in order:
        gene = {
            "gene": str(a.names[ia[idx]]), "symbol": str(a.symbols[ia[idx]]),
            "mean_selected": float(ma[idx]), "mean_background": float(mb[idx]),
            "pct_selected": float(pa[idx]), "pct_background": float(pb[idx]),
        }
        if same_atlas:
            gene.update(score=float(score[idx]), logfoldchange=float(ma[idx] - mb[idx]),
                        pval=float(pval[idx]), pval_adj=float(qval[idx]))
        elif paired is not None:
            row = ranking[idx]
            gene.update(score=float(score[row]), logfoldchange=float(effect[row]),
                        pval=float(pval[row]), pval_adj=float(qval[row]))
        genes.append(gene)
    result = {
        "dataset_id": a.key, "contrast": body.background.kind,
        "method": "welch_t_bh" if same_atlas else "descriptive",
        "target_atlas": a.title, "background_atlas": b.title, "cross_atlas": not same_atlas,
        "n_selected": a.stats.n, "n_background": b.stats.n, "n_genes_tested": len(ia),
        "seed": body.seed, "genes": genes,
    }
    if paired is not None:
        result.update(method=marker_pseudobulk.METHOD, n_genes_tested=len(tested),
                      donor_pairs=donor_pairs, statistical_atlases=atlas_count)
    if b.eligible_n is not None:
        result["background_eligible"] = b.eligible_n
    heat = np.vstack([a.preview[:, ia[order]], b.preview[:, ib[order]]])
    heat = (heat - heat.mean(axis=0)) / (heat.std(axis=0) + 1e-6)
    result["heatmap"] = {
        "genes": a.symbols[ia[order]].tolist(),
        "groups": ["selected"] * len(a.preview) + ["background"] * len(b.preview),
        "z": heat.clip(-2.5, 2.5).T.tolist(),
        "n_selected_shown": len(a.preview),
        "n_background_shown": len(b.preview),
    }
    if same_atlas or paired is not None:
        result["means"] = {"genes": a.symbols[ia[order]].tolist(),
                           "selected": ma[order].tolist(), "background": mb[order].tolist()}
    return result
