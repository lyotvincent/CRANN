"""Shared upregulation of query and retrieved cells against one atlas background."""
from types import SimpleNamespace

import numpy as np

from . import marker_comparison as comparison, markers, query_upload
from .ann_service import AnnError

BACKGROUND_N = 2000


def _common_columns(query, returned, background):
    q_to_h = dict(zip(*comparison._align(query, returned)))
    h_to_b = dict(zip(*comparison._align(returned, background)))
    pairs = [(q, h, h_to_b[h]) for q, h in q_to_h.items() if h in h_to_b]
    if not pairs:
        raise AnnError("No genes are shared by the query, returned cells and background.")
    q, h, b = np.asarray(pairs, dtype=np.int64).T
    keep = (markers.marker_gene_mask(query.names[q], query.symbols[q])
            & markers.marker_gene_mask(returned.names[h], returned.symbols[h]))
    return q[keep], h[keep], b[keep]


def _upregulated(group, background):
    mean = group.total / group.n
    baseline = background.total / background.n
    _, _, fdr = comparison._welch(group, background, mean - baseline)
    effect = np.log2((np.expm1(mean) + 1e-9) / (np.expm1(baseline) + 1e-9))
    return mean, (fdr < .05) & (effect > .25)


def score(query, returned, background):
    q, h, b = _common_columns(query, returned, background)
    if not len(q):
        raise AnnError("No shared genes remain after filtering ribosomal and mitochondrial genes.")
    bg = background.stats.columns(b)
    q_mean, q_up = _upregulated(query.stats.columns(q), bg)
    h_mean, h_up = _upregulated(returned.stats.columns(h), bg)
    shared = np.flatnonzero(q_up & h_up)
    x, y = q_mean[shared], h_mean[shared]
    r = None
    if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        r = float(np.clip(np.corrcoef(x, y)[0, 1], -1, 1))
    return {
        "n_query": query.stats.n, "n_returned": returned.stats.n, "n_background": background.stats.n,
        "n_genes_tested": len(q), "pearson_r": r,
        "points": [{"id": str(returned.names[h[i]]), "gene": str(returned.symbols[h[i]]),
                    "query_mean": float(q_mean[i]), "returned_mean": float(h_mean[i])} for i in shared],
    }


def _atlas_cells(dataset_id, cell_ids, rng, target=None):
    return comparison._atlas_cohort(
        SimpleNamespace(kind="atlas_cells", dataset_id=dataset_id, local_ids=cell_ids),
        rng, target=target, minimum=3, lightweight=True,
    )


def _against_atlas(query, atlas_id, ids, rng):
    # Remove source cells that overlap hits and exclude both from the background.
    hits = _atlas_cells(atlas_id, ids, rng, target=query)
    excluded = hits.ids
    if query.key == atlas_id:
        excluded = np.union1d(query.ids, hits.ids)
    background = comparison._atlas_cohort(
        SimpleNamespace(kind="atlas_sample", dataset_id=atlas_id, sample_n=BACKGROUND_N),
        rng, target=SimpleNamespace(key=atlas_id, ids=excluded, parts=None), lightweight=True,
    )
    return score(query, hits, background)


def builtin(query, returned):
    rng = np.random.default_rng(0)
    query_cohort = _atlas_cells(query.dataset_id, query.local_ids, rng)
    return _against_atlas(query_cohort, returned.dataset_id, returned.local_ids, rng)


def uploaded(job, index, atlas_id):
    result = query_upload.report(job["id"], index)
    ids = [hit["local_id"] for hit in result["neighbors"] if hit["dataset_id"] == atlas_id]
    if len(set(ids)) < 3:
        raise AnnError("Select an atlas with at least 3 returned cells.")
    rng = np.random.default_rng(0)
    query = comparison._input_cohort(job, index, rng, minimum=3)
    return _against_atlas(query, atlas_id, ids, rng)
