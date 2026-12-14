"""Evidence-aware ANN retrieval using the existing Union HNSW artifacts.

Annotations describe retrieved neighbors; they are not calibrated predictions.
Cross-atlas PCA distances are explicitly treated as unvalidated.
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import ann_service as ann, representation, group_query

_index_lock = threading.RLock()
_cached_index: Any = None
_index_signature: tuple | None = None
ALIASES = {
    "disease": ("disease", "condition"),
    "donor": ("donor_id", "donor", "subject_id"),
    "tissue": ("tissue", "tissue_in_publication"),
    "subclass": ("Subclass", "subclass", "cell_subclass"),
    "assay": ("assay",),
    "sex": ("sex",),
    "age": ("Age at death", "age", "age_or_mean_of_age_range", "age_range"),
    "region": ("Region", "ROIGroupFine", "roi", "anatomical_region"),
    "sample": ("sample_id", "sample", "Sample", "Specimen ID"),
    "study": ("study",),
    "development_stage": ("development_stage",),
    "cell_type_ontology_term_id": ("cell_type_ontology_term_id",),
}
MISSING = {"", "unknown", "nan", "none", "na", "n/a", "not reported"}


MAX_SELECTION_CELLS = 3000


def clean(value) -> str | None:
    if pd.isna(value):
        return None
    value = str(value)
    return None if value.lower().strip() in MISSING else value


@lru_cache(maxsize=8)
def _read_obs(path: str, stamp: int) -> pd.DataFrame:
    import h5py
    from anndata.io import read_elem

    # Read annotation columns directly, never the multi-GB expression matrix.
    with h5py.File(path, "r") as file:
        obs = file["obs"]
        out = {}
        for canonical, aliases in ALIASES.items():
            field = next((name for name in aliases if name in obs), None)
            if field:
                out[canonical] = pd.Series(read_elem(obs[field])).reset_index(drop=True)
        return pd.DataFrame(out)


def obs_for(ds: ann.DatasetInfo) -> pd.DataFrame:
    if ds.processed_path is None or not ds.processed_path.is_file():
        return pd.DataFrame()
    frame = _read_obs(str(ds.processed_path), ds.processed_path.stat().st_mtime_ns)
    if not frame.empty and len(frame) != ds.n:
        raise ann.AnnError("Annotation rows do not match the indexed cells.", 503)
    return frame


def metadata(ds: ann.DatasetInfo, ids: list[int]) -> list[dict]:
    frame = obs_for(ds)
    if frame.empty:
        return [{field: None for field in ALIASES} for _ in ids]
    return [{field: clean(frame[field].iloc[i]) if field in frame else None for field in ALIASES} for i in ids]


def cell_profile(dataset_id: str, local_id: int) -> dict:
    profile = ann.cell_profile(dataset_id, local_id)
    profile.update(metadata(ann._ensure_state().datasets[dataset_id], [local_id])[0])
    return profile


def query_options(dataset_id: str) -> dict:
    st = ann._ensure_state()
    if dataset_id not in st.datasets:
        raise ann.AnnError("Unknown source atlas.", 404)
    ds = st.datasets[dataset_id]
    frame = obs_for(ds)
    def options(field):
        if field not in frame:
            return []
        return [{"label": str(label), "count": int(count)} for label, count in frame[field].value_counts().items() if count and clean(label)]
    return {
        "dataset_id": dataset_id,
        "cell_types": ann.list_cell_types(dataset_id)["cell_types"],
        "diseases": options("disease"), "tissues": options("tissue"),
        "donor_available": "donor" in frame,
        "n_donors": int(frame["donor"].map(clean).nunique()) if "donor" in frame else 0,
        "representation": ((f"Harmony reference + Symphony mapping: {ds.representation_group}" if getattr(ds,"representation_kind",None)=="harmony_symphony" else f"Shared reference PCA: {ds.representation_group}; batch effects are not corrected.") if getattr(ds, "representation_group", None) else "Independent per-atlas PCA; cross-atlas alignment has not been validated."),
        "model_id": getattr(ds, "model_id", None),
    }


def _validated_scope(st, dataset_ids):
    if dataset_ids is None:
        return list(st.datasets)
    if not dataset_ids:
        raise ann.AnnError("Select at least one reference atlas.")
    ids = list(dict.fromkeys(dataset_ids))
    if any(d not in st.datasets for d in ids):
        raise ann.AnnError("The reference scope contains an unknown atlas.")
    return ids


def _resolve_scope(st, source_id, reference_scope, dataset_ids):
    if reference_scope is None:
        return _validated_scope(st, dataset_ids if dataset_ids is not None else ([source_id] if source_id else None))
    if reference_scope == "all":
        return list(st.datasets)
    if reference_scope == "custom":
        return _validated_scope(st, dataset_ids or [])
    if reference_scope not in ("within", "cross") or source_id not in st.datasets:
        raise ann.AnnError("A valid source atlas is required for this reference scope.")
    return _validated_scope(st, [source_id] if reference_scope == "within" else [did for did in st.datasets if did != source_id])


def _sample_ids(ds, ids, count: int, seed: int) -> list[int]:
    """Round-robin over randomized donors, then random cells within donors."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) <= count:
        return sorted(ids.tolist())
    frame = obs_for(ds)
    if "donor" not in frame:
        return sorted(rng.choice(ids, count, replace=False).tolist())
    donors = frame["donor"].iloc[ids].map(lambda x: clean(x) or "unreported").to_numpy()
    groups = [rng.permutation(ids[donors == donor]).tolist() for donor in rng.permutation(pd.unique(donors))]
    selected = []
    while len(selected) < count:
        for group in groups:
            if group and len(selected) < count:
                selected.append(group.pop())
    return sorted(selected)


def _reference(st, scope, disease, tissue, exclude_ids, excluded_donors):
    mask = np.zeros(st.n_total, dtype=bool)
    baseline = Counter()
    unavailable = []
    for did in scope:
        ds = st.datasets[did]
        local = np.ones(ds.n, dtype=bool)
        frame = obs_for(ds) if disease or tissue or excluded_donors else pd.DataFrame()
        missing_filter = False
        for field, value in (("disease", disease), ("tissue", tissue)):
            if value:
                if field not in frame:
                    unavailable.append(did)
                    missing_filter = True
                    break
                local &= frame[field].eq(value).to_numpy()
        if missing_filter:
            continue
        if excluded_donors:
            if "donor" not in frame:
                raise ann.AnnError(f"Donor exclusion cannot be applied to {did}: donor annotations are unavailable.")
            local &= ~frame["donor"].isin(excluded_donors).to_numpy()
        mask[ds.global_start:ds.global_end] = local
    if exclude_ids:
        mask[np.asarray(exclude_ids, dtype=np.int64)] = False
    for did in scope:
        ds = st.datasets[did]
        local = mask[ds.global_start:ds.global_end]
        if ds.labels is not None:
            codes, counts = np.unique(ds.labels[local], return_counts=True)
            for code, count in zip(codes.tolist(), counts.tolist()):
                label = ds.label_names[code] if 0 <= code < len(ds.label_names) else "Unannotated"
                baseline[clean(label) or "Unannotated"] += int(count)
        else:
            baseline["Unannotated"] += int(local.sum())
    if not mask.any():
        raise ann.AnnError("No reference cells remain after the selected condition and exclusions. Change the reference scope or filters.")
    return mask, baseline, unavailable


def _exact_filtered_knn(st, vectors, reference, k, chunk_size=32768, *, checkpoint=None):
    """Complete a restricted search without a global ANN candidate cutoff.

    Scan only eligible rows, in bounded chunks. scipy computes squared distances
    directly in float64, avoiding cancellation for very close/high-norm vectors.
    """
    from scipy.spatial.distance import cdist

    queries = np.asarray(vectors, dtype=np.float64)
    best = [[] for _ in queries]
    for start in range(0, st.n_total, chunk_size):
        if checkpoint is not None:
            checkpoint()
        ids = np.flatnonzero(reference[start:start + chunk_size]) + start
        if not len(ids):
            continue
        distances = cdist(np.asarray(st.Z[ids], dtype=np.float64), queries, metric="sqeuclidean")
        for index, column in enumerate(distances.T):
            valid = np.flatnonzero(np.isfinite(column))
            if len(valid) > k:
                cutoff = np.partition(column[valid], k - 1)[k - 1]
                below = valid[column[valid] < cutoff]
                tied = valid[column[valid] == cutoff][:k - len(below)]
                valid = np.concatenate([below, tied])
            candidates = best[index] + [(int(ids[i]), float(column[i])) for i in valid]
            best[index] = sorted(candidates, key=lambda item: (item[1], item[0]))[:k]
    return best


def _knn(st, vectors, reference, k, ef, excluded, *, checkpoint=None):
    global _cached_index, _index_signature
    from hnsw_longtail import load_manifest
    from hnsw_longtail.union.build import load_index

    manifest = load_manifest(st.union_dir)
    path = st.union_dir / manifest.index_path
    selected_datasets = [d for d in st.datasets.values() if reference[d.global_start:d.global_end].any()]
    paths = {str(getattr(d, "search_index", "")) for d in selected_datasets}
    groups = {getattr(d, "representation_group", None) for d in selected_datasets}
    group_index = bool(selected_datasets) and len(paths) == 1 and len(groups) == 1 and None not in groups
    if group_index:
        path = Path(next(iter(paths)))
        if not path.is_file():
            raise ann.AnnError("Shared-model search index is unavailable.", 503)
    stat = path.stat()
    signature = (str(path), stat.st_size, stat.st_mtime_ns, st.n_total)
    total = int(reference.sum())
    wanted = min(k, total)
    budget = min(int(selected_datasets[0].group_cells) if group_index else st.n_total, 5000)
    candidates = min(budget, max(k * 5 + min(len(excluded), 2000), 64))
    start = time.perf_counter()
    with _index_lock:
        if signature != _index_signature:
            _cached_index = None  # release previous graph before opening a replacement
            if group_index:
                import hnswlib
                _cached_index = hnswlib.Index(space="l2", dim=st.dim)
                _cached_index.load_index(str(path))
            else:
                _cached_index = load_index(st.union_dir, manifest)
            _index_signature = signature
        while True:
            effective_ef = max(ef, candidates)
            _cached_index.set_ef(effective_ef)
            batches = []
            step = len(vectors) if checkpoint is None else 24
            for offset in range(0, len(vectors), step):
                if checkpoint is not None:
                    checkpoint()
                labels, distances = _cached_index.knn_query(
                    np.ascontiguousarray(vectors[offset:offset + step], dtype=np.float32),
                    k=candidates, num_threads=1,
                )
                for gids, dists in zip(labels, distances):
                    batches.append([(int(gid), float(dist)) for gid, dist in zip(gids, dists)
                                    if reference[int(gid)] and np.isfinite(dist)][:wanted])
            if all(len(batch) >= wanted for batch in batches) or candidates >= budget:
                break
            candidates = min(budget, candidates * 2)
    # A global nearest-neighbor shortlist can contain zero eligible target cells
    # even when the reference has hundreds of thousands. Complete those queries
    # over the actual reference instead of reporting an artificial empty result.
    short = [i for i, batch in enumerate(batches) if len(batch) < wanted]
    if short:
        completed = _exact_filtered_knn(st, np.asarray(vectors)[short], reference, wanted, checkpoint=checkpoint)
        for index, batch in zip(short, completed):
            batches[index] = batch
    return batches, {"candidate_count_per_query": candidates, "candidate_limit": budget, "effective_ef": effective_ef,
                     "search_method": "ANN with exact reference-restricted fallback" if short else "ANN",
                     "filtered_exact_fallback_queries": len(short), "filtered_exact_reference_cells": total if short else 0,
                     "search_ms": round((time.perf_counter() - start) * 1000, 2), "short_queries": sum(len(b) < wanted for b in batches),
                     "index_signature": {"size":stat.st_size,"mtime_ns":str(stat.st_mtime_ns),"scope":("shared model" if getattr(st, 'rep', None) == 'X_unified' else "compatible benchmark") if group_index else "union"}}


def _knn_per_atlas(st, vectors, reference, scope, k, ef, excluded, *, checkpoint=None):
    by_atlas = {}
    diagnostics = []
    mask = np.zeros_like(reference)
    for did in scope:
        if checkpoint is not None:
            checkpoint()
        ds = st.datasets[did]
        section = slice(ds.global_start, ds.global_end)
        mask[section] = reference[section]
        if mask[section].any():
            by_atlas[did], info = _knn(st, vectors, mask, k, ef, excluded, checkpoint=checkpoint)
            diagnostics.append(info)
        else:
            by_atlas[did] = [[] for _ in vectors]
        mask[section] = False
    combined = [
        sorted((hit for batch in by_atlas.values() for hit in batch[i]), key=lambda hit: (hit[1], hit[0]))
        for i in range(len(vectors))
    ]
    totals = dict(diagnostics[0])
    for field in ("candidate_count_per_query", "candidate_limit", "effective_ef"):
        totals[field] = max(info[field] for info in diagnostics)
    for field in ("filtered_exact_fallback_queries", "filtered_exact_reference_cells", "search_ms", "short_queries"):
        totals[field] = sum(info[field] for info in diagnostics)
    totals["search_method"] = ("Per-atlas ANN with exact fallback" if totals["filtered_exact_fallback_queries"] else "Per-atlas ANN")
    return combined, totals, by_atlas


def _enrich(st, rows):
    by_atlas = {}
    for row in rows:
        gid = row["global_id"]
        ds = next(d for d in st.datasets.values() if d.global_start <= gid < d.global_end)
        row.update(dataset_id=ds.id, dataset_title=ds.title, local_id=gid - ds.global_start, id=gid - ds.global_start)
        row["cell_type"] = clean(ann._cell_type(ds, row["local_id"]))
        # Backward compatibility only; never presented as a biological probability.
        row["similarity"] = 1.0 / (1.0 + row["distance"])
        by_atlas.setdefault(ds.id, []).append(row)
    for did, items in by_atlas.items():
        metas = metadata(st.datasets[did], [h["local_id"] for h in items])
        umap = ann._ensure_umap(st.datasets[did])
        for row, meta in zip(items, metas):
            row.update(meta)
            # Each point belongs to its own atlas's coordinates. Never overlay
            # independently fitted atlas UMAPs in one coordinate system.
            if umap is not None:
                xy = np.asarray(umap[row["local_id"]], dtype=float)
                if len(xy) >= 2 and np.isfinite(xy[:2]).all():
                    row.update(umap_1=float(xy[0]), umap_2=float(xy[1]))
    return rows


def _distribution(neighbors, field):
    counts = Counter(h.get(field) or "Unreported" for h in neighbors)
    return [{"label": label, "count": count, "fraction": count / len(neighbors)} for label, count in counts.most_common()] if neighbors else []


def build_evidence(neighbors, query_meta, baseline, scope, reference_n, diagnostics, per_query, requested_k):
    known = [h for h in neighbors if h.get("cell_type")]
    counts = Counter(h["cell_type"] for h in known)
    n = len(neighbors)
    top = counts.most_common(1)
    top_label, top_count = top[0] if top else (None, 0)
    fraction = top_count / len(known) if known else None
    margin = (top_count - counts.most_common(2)[1][1]) / len(known) if len(counts) > 1 else (1.0 if known else None)
    same_atlas = bool(query_meta.get("dataset_id")) and scope == [query_meta["dataset_id"]]
    shared_basis = bool(diagnostics.get("shared_reference_basis"))
    integrated = shared_basis and diagnostics.get("reference_batch_correction",False)
    basis_description = "in the frozen Harmony reference" if integrated else "in the shared reference PCA" if shared_basis else "within this atlas"
    comparable_basis = (same_atlas or shared_basis) and query_meta.get("mode") != "vector"
    warnings = []
    if not same_atlas and not shared_basis:
        warnings.append("Independent PCA bases have not been aligned across atlases. Cross-atlas distance and label agreement do not establish biological correspondence.")
    if shared_basis:
        warnings.append("These datasets use a frozen Harmony reference with Symphony mapping. Integration may remove biological variation when technical batches and biology are confounded; RNA-derived labels are not independent ground truth." if diagnostics.get('reference_batch_correction') else "These datasets share a reference-fitted PCA and gene panel. Batch effects are not corrected; existing RNA-derived labels are imperfect evaluation annotations, not independent ground truth.")
    if diagnostics["short_queries"] or n < requested_k:
        warnings.append("Filtered ANN candidate search returned fewer neighbors than requested. Missing matches are not evidence that a cell population is absent.")
    if len(known) < n:
        warnings.append("Some returned cells have no usable cell-type annotation; label agreement is calculated only over annotated neighbors.")
    if n < 15:
        warnings.append("This small neighborhood is sensitive to the requested neighbor count. Inspect results at another search depth.")
    if query_meta.get("n_query_cells", 1) > 1:
        warnings.append("Group matches use representative cells separately, not a single averaged search vector. Representative cells and returned neighbors are not independent biological replicates.")
    if query_meta.get("cohort_cell_type"):
        warnings.append("The source population was selected using its existing label. Neighbor label agreement is descriptive, not independent validation of that label.")
    if len(query_meta.get("type_composition") or []) > 1:
        warnings.append("The query selection contains multiple cell-type annotations. Inspect per-query matches rather than assigning one label to the entire group.")
    if query_meta.get("mode") == "vector":
        warnings.append("The origin of the supplied vector is unverified. It must have been projected into the exact active reference coordinate system; matching dimension alone is insufficient.")
    donor_counts = Counter(h.get("donor") for h in neighbors if h.get("donor"))
    donors_known = sum(donor_counts.values())
    query_donors = set(query_meta.get("donors") or [])
    same_donor = sum(h.get("donor") in query_donors for h in neighbors if h.get("donor"))
    if donors_known and len(donor_counts) == 1:
        warnings.append("All neighbors with donor annotations come from one donor. This is a local match, not evidence of generalization across donors.")
    if donors_known < n:
        warnings.append("Donor metadata is incomplete; donor diversity is based only on reported values.")
    composition = []
    for label, count in counts.most_common():
        base = baseline.get(label, 0) / reference_n if reference_n else 0
        observed = count / n if n else 0
        composition.append({"label": label, "count": count, "fraction": observed, "annotated_fraction": count / len(known), "reference_fraction": base, "frequency_ratio": observed / base if base else None})
    matched_queries = sum(q["n_neighbors"] > 0 for q in per_query)
    query_coverage = matched_queries / len(per_query) if per_query else 0
    agreeing_queries = sum(q.get("dominant_type") == top_label for q in per_query if q["n_neighbors"] > 0) if top_label else 0
    query_agreement = agreeing_queries / matched_queries if matched_queries else None
    consistent = fraction is not None and fraction >= .8 and n >= 15 and len(known) / max(n, 1) >= .8 and query_coverage >= .8 and (query_agreement or 0) >= .8
    if not known:
        conclusion = "No usable cell-type labels are available for this neighborhood. Inspect metadata before assigning an interpretation."
    elif not comparable_basis:
        reason = "The declared model is compatible, but the vector origin and biological identity are unverified" if query_meta.get("mode") == "vector" else "Cross-atlas alignment is unvalidated"
        conclusion = f"{top_label} is the most frequent returned annotation ({top_count}/{len(known)} annotated neighbors). {reason}, so this is a hypothesis to investigate."
    elif consistent:
        conclusion = f"The retrieved neighborhood is predominantly annotated as {top_label} ({top_count}/{len(known)} annotated neighbors). This describes annotation agreement {basis_description}."
    else:
        conclusion = f"The retrieved neighborhood has mixed or limited annotation support. {top_label} is most frequent ({top_count}/{len(known)} annotated neighbors); inspect alternative types and individual query cells."
    if len(per_query) > 1:
        conclusion += f" {matched_queries}/{len(per_query)} representatives returned matches; {agreeing_queries}/{matched_queries} matched representatives had this as their leading label."
    return {
        "conclusion": conclusion, "assessment": ("external vector neighborhood" if query_meta.get("mode") == "vector" else "cross-atlas hypothesis") if not comparable_basis else (("Harmony reference annotation agreement" if integrated else "shared PCA annotation agreement" if shared_basis else "local annotation agreement") if consistent else "mixed or limited support"),
        "alignment_validated": comparable_basis, "shared_reference_basis": shared_basis, "dominant_type": top_label, "dominant_fraction": fraction,
        "label_margin": margin, "annotated_neighbors": len(known), "annotation_coverage": len(known) / n if n else 0,
        "unique_donors": len(donor_counts), "donor_annotation_coverage": donors_known / n if n else 0,
        "same_donor_count": same_donor, "reference_cells": reference_n, "type_composition": composition,
        "matched_queries": matched_queries, "query_coverage": query_coverage, "query_label_agreement": query_agreement,
        "disease_composition": _distribution(neighbors, "disease"), "tissue_composition": _distribution(neighbors, "tissue"),
        "assay_composition": _distribution(neighbors, "assay"),
        "donor_composition": _distribution(neighbors, "donor"), "per_query": per_query,
        "warnings": warnings,
        "interpretation_note": "Neighbor annotations describe this retrieval only. They are not disease enrichment tests, calibrated annotation probabilities, or causal conclusions. Frequency ratios compare returned labels with eligible reference cells; they are descriptive, not statistical enrichment.",
    }


def retrieve(*, dataset_id=None, query_id=None, global_id=None, vector=None, model_id=None, reference_scope=None,
             local_ids=None, filter_dataset_ids=None, target_disease=None, target_tissue=None,
             exclude_same_donor=False, exclude_query_cells=True, k=100, ef=128, seed=0, representative_n=16,
             cohort_cell_type=None, cohort_disease=None, cohort_tissue=None, cohort_size=None, selection_method="representatives", group_count=0, per_atlas=False):
    start = time.perf_counter()
    if selection_method not in {"representatives", "robust_groups"}:
        raise ann.AnnError("Unknown selection query method.")
    robust = selection_method == "robust_groups"
    if robust and (local_ids is None or vector is not None or query_id is not None or global_id is not None):
        raise ann.AnnError("Subgroup queries require selected local cell IDs.")
    subgroups, grouping = [], None
    st = ann._ensure_state()
    ann._open_arrays(st)
    if not 1 <= k <= 500 or not 1 <= ef <= 2000 or not 1 <= representative_n <= 32:
        raise ann.AnnError("Invalid search depth or representative count.")
    if global_id is not None:
        resolved = ann.resolve_global(global_id)
        dataset_id, query_id = resolved["dataset_id"], resolved["local_id"]
    ds = st.datasets.get(dataset_id) if dataset_id else None
    if dataset_id and ds is None:
        raise ann.AnnError("Unknown source atlas.", 404)
    if vector is not None:
        if local_ids is not None or query_id is not None or cohort_cell_type:
            raise ann.AnnError("Choose a single query form.")
        vectors = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if vectors.shape[1] != st.dim or not np.isfinite(vectors).all():
            raise ann.AnnError(f"Query vector must contain exactly {st.dim} finite numeric values.")
        sampled, all_ids, profiles = [], [], []
        query = {"mode": "vector", "dataset_id": dataset_id, "dim": st.dim, "n_query_cells": 1, "donors": []}
    else:
        if ds is None:
            raise ann.AnnError("Select a source atlas.")
        all_ids = list(local_ids) if local_ids is not None else ([query_id] if query_id is not None else [])
        if not all_ids or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 or i >= ds.n for i in all_ids):
            raise ann.AnnError(f"Cell IDs must be integers between 0 and {ds.n - 1}.")
        all_ids = sorted(set(int(i) for i in all_ids))
        if len(all_ids) > MAX_SELECTION_CELLS:
            raise ann.AnnError(f"Select at most {MAX_SELECTION_CELLS:,} cells.")
        sampled = [] if robust else _sample_ids(ds, all_ids, representative_n, seed)
        profiles = [cell_profile(ds.id, i) for i in sampled]
        frame = obs_for(ds)
        donor_values = [clean(d) for d in frame["donor"].iloc[all_ids]] if "donor" in frame else [None] * len(all_ids)
        if exclude_same_donor and any(not d for d in donor_values):
            raise ann.AnnError("Same-donor exclusion needs donor annotations for every selected query cell.")
        query_counts = Counter(clean(ann._cell_type(ds, i)) or "Unannotated" for i in all_ids)
        query = {"mode": "group" if len(all_ids) > 1 or cohort_cell_type else "id", "dataset_id": ds.id, "dataset_title": ds.title,
                 "n_query_cells": len(sampled), "n_selected_cells": len(all_ids), "local_ids": sampled,
                 "cell_type": profiles[0]["cell_type"] if len(profiles) == 1 else None,
                 "query_id": sampled[0] if len(profiles) == 1 else None,
                 "global_id": profiles[0]["global_id"] if len(profiles) == 1 else None,
                 "donors": sorted({d for d in donor_values if d}), "seed": seed,
                 "type_composition": [{"label": label, "count": count} for label, count in query_counts.most_common()],
                 "cohort_cell_type": cohort_cell_type, "cohort_disease": cohort_disease, "cohort_tissue": cohort_tissue, "cohort_size": cohort_size}
        if query["mode"] == "id" and not robust:
            query.update({field: profiles[0].get(field) for field in ALIASES})
        vectors = np.empty((0, st.dim), dtype=np.float32) if robust else np.asarray(st.Z[np.asarray([ds.global_start + i for i in sampled])], dtype=np.float32)
        if robust:
            selected_vectors = np.asarray(st.Z[np.asarray([ds.global_start + i for i in all_ids])], dtype=np.float64)
            try:
                subgroups, grouping = group_query.summarize_groups(selected_vectors, all_ids, group_count, seed)
            except ValueError as error:
                raise ann.AnnError(str(error)) from error
            vectors = np.asarray([group['center'] for group in subgroups], dtype=np.float32)
            sampled, profiles = [], []
            query.update(mode='robust_groups', n_query_cells=len(subgroups), local_ids=all_ids, query_id=None, global_id=None, cell_type=None, grouping=grouping)
            for group in subgroups:
                composition = Counter(clean(ann._cell_type(ds, i)) or 'Unannotated' for i in group['local_ids'])
                group['source_types'] = [{'label': label, 'count': count} for label, count in composition.most_common()]

    scope = _resolve_scope(st, query.get("dataset_id") or dataset_id, reference_scope, filter_dataset_ids)
    expected_model = None
    if st.rep == "X_unified":
        model = representation.active_model()
        if model is None:
            raise ann.AnnError("Unified index has no projection model.", 503)
        expected_model = model["metadata"]["model_id"]
        used = ([ds] if ds else []) + [st.datasets[did] for did in scope]
        if any(getattr(item, "model_id", None) != expected_model for item in used):
            raise ann.AnnError("Query and reference model versions disagree. Reproject before searching.", 409)
        for field in ('gene_panel_id', 'preprocess_version'):
            expected = model['metadata'].get(field)
            if expected and any(getattr(item, field, None) != expected for item in used):
                raise ann.AnnError(f"Unified {field} mismatch; reproject before searching.", 409)
        if vector is not None and model_id != expected_model:
            raise ann.AnnError(f"Vectors must explicitly declare model_id={expected_model}. Upload expression to project automatically.")
    if exclude_same_donor and not robust and (not profiles or any(not p.get("donor") for p in profiles)):
        raise ann.AnnError("Same-donor exclusion needs donor annotations for every representative query cell.")
    excluded = [ds.global_start + i for i in all_ids] if exclude_query_cells and ds and all_ids else []
    reference, baseline, unavailable = _reference(st, scope, target_disease, target_tissue, excluded, set(query["donors"]) if exclude_same_donor else set())
    if per_atlas:
        batches, diagnostics, by_atlas = _knn_per_atlas(st, vectors, reference, scope, k, ef, excluded)
    else:
        batches, diagnostics = _knn(st, vectors, reference, k, ef, excluded)
    pooled = {}
    per_query = []
    for index, batch in enumerate(batches):
        if robust:
            subgroups[index]['neighbors'] = _enrich(st, [{'global_id': gid, 'distance': distance, 'rank': rank + 1} for rank, (gid, distance) in enumerate(batch)])
        labels = Counter()
        for gid, distance in batch:
            row = pooled.setdefault(gid, {"global_id": gid, "distance": distance, "matched_query_count": 0, "distances": [], "group_support_fraction": 0.0, "subgroup_ids": []})
            row["distance"] = min(row["distance"], distance)
            row["matched_query_count"] += 1
            row["distances"].append(distance)
            if robust:
                row["group_support_fraction"] += subgroups[index]["fraction"]
                row["subgroup_ids"].append(subgroups[index]["id"])
            hit_ds = next(d for d in st.datasets.values() if d.global_start <= gid < d.global_end)
            label = clean(ann._cell_type(hit_ds, gid - hit_ds.global_start))
            if label:
                labels[label] += 1
        top = labels.most_common(1)
        per_query.append({"local_id": sampled[index] if sampled else None, "cell_type": profiles[index]["cell_type"] if profiles else None,
                          "donor": profiles[index].get("donor") if profiles else None, "n_neighbors": len(batch),
                          "dominant_type": top[0][0] if top else None, "dominant_fraction": top[0][1] / sum(labels.values()) if top else None})
    def select_rows(atlas_batches):
        if robust:
            return [pooled[gid] for gid in group_query.pooled_neighbor_order(
                atlas_batches, [group["fraction"] for group in subgroups], k
            )]
        ids = {gid for batch in atlas_batches for gid, _ in batch}
        return sorted((pooled[gid] for gid in ids), key=lambda h: (
            -h["matched_query_count"], h["distance"], h["global_id"]
        ))[:k]

    if per_atlas:
        rows = sorted(
            (row for atlas_batches in by_atlas.values() for row in select_rows(atlas_batches)),
            key=lambda h: (h["distance"], h["global_id"]),
        )
    else:
        rows = select_rows(batches)
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        row["mean_matched_distance"] = float(np.mean(row.pop("distances")))
        row["query_support_fraction"] = row["matched_query_count"] / len(vectors)
    neighbors = _enrich(st, rows)
    shortfall_reason = None
    requested_k = k * len(scope) if per_atlas else k
    if per_atlas and len(neighbors) < requested_k:
        counts = Counter(hit["dataset_id"] for hit in neighbors)
        shortfall_reason = "Fewer eligible matches in: " + ", ".join(
            f"{st.datasets[did].title} ({counts[did]}/{k})" for did in scope if counts[did] < k
        )
    elif len(neighbors) < k:
        eligible = int(reference.sum())
        shortfall_reason = (f"Only {eligible} eligible reference cells remain after filters and exclusions." if eligible < k
                            else f"Only {len(neighbors)} unique reference cells with finite distances were available.")
    query.update(k=k, ef=ef, per_atlas=per_atlas, policy="subgroup robust-center ANN" if robust else "per-cell ANN" if len(vectors) > 1 else "ANN", representative_count=len(vectors))
    summary = ann._summarize(neighbors, query)
    source_group = getattr(ds, "representation_group", None) if ds else (getattr(st.datasets[scope[0]], "representation_group", None) if vector is not None and expected_model and scope else None)
    diagnostics["shared_reference_basis"] = bool(source_group and all(getattr(st.datasets[did], "representation_group", None) == source_group for did in scope))
    diagnostics["reference_batch_correction"] = any(getattr(st.datasets[did],"representation_kind",None)=="harmony_symphony" for did in scope)
    diagnostics["representation_group"] = source_group if diagnostics["shared_reference_basis"] else None
    evidence = build_evidence(neighbors, query, baseline, scope, int(reference.sum()), diagnostics, per_query, requested_k)
    if robust:
        evidence['assessment'] = 'subgroup robust-center neighborhoods'
        evidence['conclusion'] = f"All {len(all_ids)} selected cells contributed to {len(subgroups)} robust subgroup centers. Inspect each subgroup separately; pooled neighbor composition is not the selected population composition."
        evidence['warnings'] = [warning for warning in evidence['warnings'] if not warning.startswith('Group matches use representative cells')]
        evidence['warnings'].append(grouping['note'])
    if not exclude_query_cells:
        evidence["warnings"].append("Query cells were allowed in the reference; self-matches are not independent evidence.")
    if unavailable:
        evidence["warnings"].append("Required filter metadata is unavailable in these reference atlases, which were excluded: " + ", ".join(unavailable))
    qmeta = profiles[0] if len(profiles) == 1 and query["mode"] == "id" else None
    viz = ann._attach_viz(st, neighbors, query=qmeta, query_vector=vectors.mean(axis=0) if qmeta is None and not robust else None)
    if ds and qmeta is None and sampled:
        umap = ann._ensure_umap(ds)
        if umap is not None:
            viz["has_umap"] = True
            viz["umap"] = [{"id": p["local_id"], "global_id": p["global_id"], "dataset_id": ds.id, "role": "query", "umap_1": float(umap[p["local_id"], 0]), "umap_2": float(umap[p["local_id"], 1]), "cell_type": p["cell_type"]} for p in profiles]
            viz["umap"] += [{"id": h["local_id"], "global_id": h["global_id"], "dataset_id": ds.id, "role": "neighbor", "umap_1": float(umap[h["local_id"], 0]), "umap_2": float(umap[h["local_id"], 1]), "cell_type": h["cell_type"], "distance": h["distance"]} for h in neighbors if h["dataset_id"] == ds.id]
    diagnostics["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return {"mode": "union", "dataset_id": "union", "title": "ANN neighborhood evidence", "rep": st.rep,
            "query": query, "subgroups": subgroups, "neighbors": neighbors, "summary": summary, "evidence": evidence, "viz": viz,
            "filter_dataset_ids": scope, "selection": {"dataset_id": dataset_id, "local_ids": all_ids, "n_cells": len(all_ids)},
            "provenance": {"timestamp": datetime.now(timezone.utc).isoformat(), "representation": st.rep, "dim": st.dim,
                           "reference_scope": reference_scope or "custom", "shortfall_reason": shortfall_reason,
                           "metric": "squared Euclidean distance", "ranking": "minimum matched distance across per-atlas selections" if per_atlas else "subgroup-size weighted interleaving; distance within subgroup; unique cells" if robust else "query support, then minimum matched distance" if len(vectors) > 1 else "distance",
                           "target_disease": target_disease, "target_tissue": target_tissue, "exclude_same_donor": exclude_same_donor, "query_cells_excluded": bool(exclude_query_cells and vector is None),
                           "index_signature": {"size": (st.union_dir / "hnsw.index").stat().st_size, "mtime_ns": str((st.union_dir / "hnsw.index").stat().st_mtime_ns)},
                           "seed": seed, "model_id": expected_model, **diagnostics}}


def search_cohort(*, dataset_id, cell_type, disease=None, tissue=None, representative_n=16, seed=0, **kwargs):
    st = ann._ensure_state()
    ds = st.datasets.get(dataset_id)
    if ds is None or not cell_type:
        raise ann.AnnError("Select a source atlas and cell type.")
    if cell_type not in ds.label_names or ds.labels is None:
        raise ann.AnnError("This cell type is not available in the source atlas.")
    mask = ds.labels == ds.label_names.index(cell_type)
    frame = obs_for(ds)
    for field, value in (("disease", disease), ("tissue", tissue)):
        if value:
            if field not in frame:
                raise ann.AnnError(f"Source {field} annotations are unavailable.")
            mask &= frame[field].eq(value).to_numpy()
    ids = np.flatnonzero(mask)
    if not len(ids):
        raise ann.AnnError("No source cells match this type, condition and tissue combination.")
    sampled = _sample_ids(ds, ids, representative_n, seed)
    return retrieve(dataset_id=dataset_id, local_ids=sampled, representative_n=representative_n, seed=seed,
                    cohort_cell_type=cell_type, cohort_disease=disease, cohort_tissue=tissue, cohort_size=len(ids), **kwargs)

