"""QC, frozen projection and copy-on-write publication of compatible atlases."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from . import representation as rep, ann_service as ann


def prepare(raw_path, output_path, options, model):
    import anndata as ad
    started = phase = time.perf_counter()
    timings = {}
    data = ad.read_h5ad(raw_path)
    timings["read_input"] = time.perf_counter()-phase
    phase = time.perf_counter()
    if not data.obs_names.is_unique:
        raise ann.AnnError("Atlas cell identifiers must be unique for reproducible batch mapping.")
    scale = options.get("expression_scale")
    if scale not in {"counts", "log1p_total_1e4"}:
        raise ann.AnnError("Declare the expression scale in X; existing X_pca is never used for unified ingestion.")
    positions = rep.gene_positions(data.var, model["metadata"]["genes"], model["metadata"].get("symbol_to_gene"))
    coverage = float(np.mean(positions >= 0))
    if coverage < rep.MIN_COVERAGE:
        raise ann.AnnError(f"Model gene coverage {coverage:.1%}; at least {rep.MIN_COVERAGE:.0%} required. The input needs full gene expression, not independent PCA vectors.")
    n_before = data.n_obs
    limit = options.get("max_cells")
    if limit and data.n_obs > int(limit):
        ids = np.sort(np.random.default_rng(0).choice(data.n_obs, int(limit), replace=False))
        data = data[ids].copy()
    abundance = data.X.astype(np.float64).copy()
    values = abundance.data if sparse.issparse(abundance) else abundance
    if not np.isfinite(values).all() or (values < 0).any():
        raise ann.AnnError("X must be finite nonnegative expression, not scaled residuals.")
    if scale == "log1p_total_1e4":
        if values.size and values.max() > 30:
            raise ann.AnnError("Declared log-expression is outside the supported range.")
        values[:] = np.expm1(values)
    elif values.size and not np.allclose(values, np.round(values), atol=1e-4):
        raise ann.AnnError("Declared counts contain fractional expression; explicitly select log expression if appropriate.")
    symbols = data.var["feature_name"].astype(str).to_numpy() if "feature_name" in data.var else data.var_names.astype(str).to_numpy()
    mitochondrial = np.array([str(name).upper().startswith("MT-") for name in symbols])
    totals = np.asarray(abundance.sum(axis=1)).ravel()
    detected = np.asarray((abundance > 0).sum(axis=1)).ravel()
    mito = np.asarray(abundance[:, mitochondrial].sum(axis=1)).ravel()
    percent = np.divide(mito*100, totals, out=np.zeros_like(totals), where=totals > 0)
    keep = (totals > 0) & (detected >= int(options.get("min_genes", 200))) & (percent < float(options.get("max_mito", 20)))
    if keep.sum() < 3:
        raise ann.AnnError("Fewer than three cells remain after QC.")
    data = data[keep].copy()
    abundance = abundance[keep]
    totals, detected, percent = totals[keep], detected[keep], percent[keep]
    timings["qc_and_validation"] = time.perf_counter()-phase
    phase = time.perf_counter()
    vectors = np.empty((data.n_obs, model['arrays']['components'].shape[0]), dtype=np.float32)
    for start in range(0, data.n_obs, 8192):
        normalized, valid, _, _ = rep.normalize_panel(abundance[start:start+8192], positions, "counts")
        if not valid.all():
            raise ann.AnnError("Some cells have fewer than five detected model genes; remove them before ingestion.")
        vectors[start:start+len(normalized)] = rep.transform(normalized, model["arrays"])
    timings["normalize_panel_and_frozen_pca"] = time.perf_counter()-phase
    phase = time.perf_counter()
    mapping = None
    if model['metadata'].get('representation_kind') == 'harmony_symphony':
        from . import symphony, batch_correction
        key = options.get('batch_key','').strip()
        if key:
            # Reuse query-upload validation: never infer technical batches from disease labels.
            all_ids = ad.read_h5ad(raw_path, backed='r')
            try:
                raw_ids = all_ids.obs_names.tolist()
            finally:
                all_ids.file.close()
            all_labels, _ = batch_correction.batch_labels(Path(raw_path), raw_ids, key)
            labels = dict(zip(raw_ids, all_labels))
            labels = np.asarray([labels[str(cell)] for cell in data.obs_names])
        else:
            labels = None
        data.obsm['X_reference_pca'] = vectors.copy()
        vectors, mapping = symphony.map_query(vectors, model['arrays'], labels)
    timings["symphony_mapping"] = time.perf_counter()-phase
    phase = time.perf_counter()
    data.obsm["X_unified"] = vectors
    # Keep a conventional PCA key for generic atlas tools, tagged with model ID.
    data.obsm["X_pca"] = vectors.copy()
    if sparse.issparse(abundance):
        logged = sparse.diags(1e4/totals) @ abundance
        logged = logged.tocsr()
        logged.data = np.log1p(logged.data)
    else:
        logged = np.log1p(abundance * (1e4/totals)[:, None])
    data.X = logged.astype(np.float32)
    # Input .raw can have a different scale; do not propagate ambiguous raw data.
    data.raw = None
    data.obs["n_genes_by_counts"] = detected
    data.obs["total_counts"] = totals
    data.obs["pct_counts_mt"] = percent
    if "cell_type" not in data.obs:
        data.obs["cell_type"] = "Unannotated"
    meta = model["metadata"]
    data.uns["log1p"] = {"base": None}
    data.uns["preprocess"] = {"method": "frozen_unified_rna_projection", "model_id": meta["model_id"],
        "gene_panel_id": meta["gene_panel_id"], "preprocess_version": meta["preprocess_version"],
        "input_scale": scale, "gene_coverage": coverage, "normalization": meta["normalization"], "batch_correction": bool(mapping), "representation_kind": meta.get("representation_kind","shared_pca")}
    if mapping:
        data.uns["preprocess"]["mapping_method"] = mapping["method"]
    timings["normalize_full_expression_and_metadata"] = time.perf_counter()-phase
    phase = time.perf_counter()
    if "X_umap" not in data.obsm and data.n_obs <= 50000:
        import scanpy as sc
        sc.pp.neighbors(data, use_rep="X_unified", n_neighbors=min(15, data.n_obs-1))
        sc.tl.umap(data, random_state=0)
    timings["dataset_neighbors_and_umap"] = time.perf_counter()-phase
    phase = time.perf_counter()
    data.write_h5ad(output_path, compression="gzip")
    timings["write_processed_h5ad"] = time.perf_counter()-phase
    timings["preprocessing_total"] = time.perf_counter()-started
    return {"n_cells_in": n_before, "n_cells_out": data.n_obs, "n_genes_out": data.n_vars,
            "model_id": meta["model_id"], "gene_coverage": coverage, "output": str(output_path), "timings_seconds": timings}


def run_pipeline(job):
    from . import upload_jobs as jobs, catalog
    from hnsw_longtail import ingest_shard, load_manifest
    from hnsw_longtail.union.prepare import write_shard
    import anndata as ad
    import pandas as pd

    started = time.perf_counter()
    timings = {}
    active_bytes = jobs.UNION_POINTER.read_bytes()
    pointer = json.loads(active_bytes)
    model = rep.active_model()
    meta = model["metadata"]
    did = job.dataset_id
    if any(item["id"] == did for item in pointer["datasets"]):
        raise ann.AnnError("This dataset ID already exists. Rename the input file.")
    jobs._set_stage(job, "preprocessing", .08, "Checking genes and QC; projecting with the frozen unified model…")
    raw = Path(job.result["raw_path"])
    processed = jobs.PROCESSED / job.filename
    if processed.exists():
        raise ann.AnnError("A processed file already exists with this name; rename the upload to preserve existing data.")
    summary = prepare(raw, processed, job.options, model)
    job.result.update(preprocess=summary, processed_path=str(processed), model_id=meta["model_id"])
    # New index version: the serving graph and its side arrays remain immutable.
    phase = time.perf_counter()
    candidate = jobs.ROOT / "data/ann/versions" / f"{meta['model_id']}-{job.id}"
    union, shards = candidate / "union", candidate / "shards"
    jobs._set_stage(job, "shard", .45, "Preparing the compatible shard and isolated index version…")
    shards.mkdir(parents=True, exist_ok=True)
    for item in pointer["datasets"]:
        source = Path(item["shard_dir"])
        target = shards / item["id"]
        # Existing arrays are immutable; only small metadata needs a fresh copy.
        shutil.copytree(source, target, copy_function=__import__("os").link)
        path = target / "shard_meta.json"
        info = json.loads(path.read_text())
        path.unlink()  # break hard link before changing metadata
        info.update(search_index=str(union / "hnsw.index"), group_cells=pointer["n_total"] + summary["n_cells_out"])
        jobs._persist(job)
        path.write_text(json.dumps(info))
    data = ad.read_h5ad(processed)
    raw_labels = data.obs["cell_type"].astype(str).fillna("Unannotated")
    names, codes = np.unique(raw_labels.to_numpy(), return_inverse=True)
    shard = shards / did
    write_shard(shard, did, data.obsm["X_unified"], codes.astype(np.int32), names.tolist(), str(processed))
    path = shard / "shard_meta.json"
    info = json.loads(path.read_text())
    info.update(title=job.title or did, model_id=meta["model_id"], gene_panel_id=meta["gene_panel_id"],
        representation_kind=meta.get("representation_kind","shared_pca"),
        preprocess_version=meta["preprocess_version"], representation_group=meta["model_id"],
        search_index=str(union / "hnsw.index"), group_cells=pointer["n_total"] + data.n_obs)
    path.write_text(json.dumps(info))
    if "X_umap" in data.obsm:
        umap = jobs.ROOT / "data/ann/umap" / f"{did}.npy"
        umap.parent.mkdir(parents=True, exist_ok=True)
        np.save(umap, data.obsm["X_umap"])
    del data
    timings["prepare_shards"] = time.perf_counter()-phase
    jobs._set_stage(job, "ingest", .65, "Copying the active index; appending unified vectors to the isolated copy…")
    phase = time.perf_counter()
    shutil.copytree(Path(pointer["union_dir"]), union)
    timings["copy_existing_index"] = time.perf_counter()-phase
    phase = time.perf_counter()
    manifest = ingest_shard(union, shard, dataset_id=did)
    timings["load_append_and_save_index"] = time.perf_counter()-phase
    if manifest.n_total != pointer["n_total"] + summary["n_cells_out"]:
        raise ann.AnnError("Candidate index count mismatch; active index preserved.", 503)
    # Export only after successful projection/ingestion; historical catalogs retained.
    phase = time.perf_counter()
    jobs._set_stage(job, "catalog", .9, "Exporting atlas metadata and checking the model version before publication…")
    cat = jobs._import_catalog()
    cat.DISPLAY_TITLES[processed.name] = job.title or did
    entry = cat.export_one(processed, jobs.CATALOG, cat.UMAP_SAMPLE, 0)
    entry["title"] = job.title or did
    next_pointer = {**pointer, "union_dir": str(union), "n_total": manifest.n_total,
        "datasets": [{"id": item.dataset_id, "title": (job.title or did) if item.dataset_id == did else next(d["title"] for d in pointer["datasets"] if d["id"] == item.dataset_id),
            "n": item.n, "global_start": item.global_start, "global_end": item.global_end,
            "shard_dir": str(shards / item.dataset_id)} for item in manifest.datasets]}
    if jobs.UNION_POINTER.read_bytes() != active_bytes:
        raise ann.AnnError("Active index changed during ingestion; candidate retained but not published. Retry against the current version.", 409)
    temporary = jobs.UNION_POINTER.with_suffix(".json.next")
    temporary.write_text(json.dumps(next_pointer, indent=2))
    temporary.replace(jobs.UNION_POINTER)
    jobs._upsert_catalog_index(entry)
    ann.init_ann()
    catalog.clear_cache()
    job.result.update(catalog=entry, n_cells=summary["n_cells_out"], union={"n_total": manifest.n_total,
        "n_datasets": len(manifest.datasets), "dataset_id": did}, union_pointer={"n_total": manifest.n_total,
        "datasets": [item.dataset_id for item in manifest.datasets]})
    timings["catalog_publish_and_reload"] = time.perf_counter()-phase
    timings["backend_total"] = time.perf_counter()-started
    job.result["timings_seconds"] = timings
    jobs._set_stage(job, "done", 1., f"Done — {did} uses {meta['model_id']}")
