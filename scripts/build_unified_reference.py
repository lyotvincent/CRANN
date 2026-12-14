#!/usr/bin/env python3
"""Build a frozen RNA model and complete, separately versioned Union index.

Never replaces the active pointer; activation is a separate validated operation.
Resume preserves completed projections and completed graph datasets.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path

import h5py
import hnswlib
import numpy as np
from anndata.io import read_elem, sparse_dataset
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app import ann_service as ann, representation as rep

IDS = ["sea-ad", "tabula", "hbcanon", "lung", "immune", "hbc", "hearts", "thymic"]
HOLDOUT = "immune"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def source_signature(path):
    info = path.stat()
    return {"path": str(path), "size": info.st_size, "mtime_ns": str(info.st_mtime_ns)}


def matrix(file):
    obj = file["X"]
    return sparse_dataset(obj) if isinstance(obj, h5py.Group) else obj


def sample_ids(ds, n, seed):
    # Label strata improve rare-population coverage; labels never enter PCA.
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(ds.labels == code)) for code in np.unique(ds.labels)]
    ids = []
    for rank in range(max(len(group) for group in groups)):
        for group in groups:
            if rank < len(group):
                ids.append(int(group[rank]))
                if len(ids) == min(n, ds.n):
                    return np.sort(ids)
    return np.sort(ids)


def project_one(task):
    did, n, source_path, old_shard, shard_path, model_folder, title = task
    folder = Path(model_folder)
    model = rep.load_model(str(folder), (folder / 'metadata.json').stat().st_mtime_ns)
    meta, arrays = model['metadata'], model['arrays']
    shard = Path(shard_path)
    stamp_path = shard / 'shard_meta.json'
    if stamp_path.is_file() and json.loads(stamp_path.read_text()).get('model_id') == meta['model_id']:
        log(f'Resume: projection complete {did}')
        return
    log(f'Project all {n:,} cells: {did}')
    shard.mkdir(parents=True, exist_ok=True)
    target = np.lib.format.open_memmap(shard / 'projection.partial.npy', mode='w+', dtype=np.float32, shape=(n, 50))
    min_detected, last_log = len(meta['genes']), time.time()
    with h5py.File(source_path, 'r', rdcc_nbytes=128*1024*1024) as file:
        var = read_elem(file['var'])
        positions = rep.gene_positions(var, meta['genes'])
        source = matrix(file)
        for start in range(0, n, 32768):
            normalized, valid, detected, _ = rep.normalize_panel(source[start:start+32768], positions, 'log1p_total_1e4')
            if not valid.all():
                raise RuntimeError(f'{did}: unusable cells at {start}; refuse silent deletion/reindexing')
            target[start:start+len(normalized)] = rep.transform(normalized, arrays)
            min_detected = min(min_detected, int(detected.min()))
            if time.time() - last_log > 20:
                log(f'  {did} projected {start+len(normalized):,}/{n:,}')
                last_log = time.time()
    target.flush()
    del target
    (shard / 'projection.partial.npy').replace(shard / 'Z.npy')
    import shutil
    shutil.copy2(Path(old_shard) / 'labels.npy', shard / 'labels.npy')
    shutil.copy2(Path(old_shard) / 'label_names.json', shard / 'label_names.json')
    write(stamp_path, {'dataset_id':did,'title':title,'source':str(source_path),'n':n,'dim':50,
        'rep':'X_unified','model_id':meta['model_id'],'gene_panel_id':meta['gene_panel_id'],
        'preprocess_version':rep.PREPROCESS_VERSION,'representation_group':meta['model_id'],
        'projection_quality':{'gene_coverage':1.,'min_detected_genes':min_detected}})
    log(f'Projection complete {did}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data/ann/unified-rna-v1")
    parser.add_argument("--sample-per-atlas", type=int, default=2000)
    parser.add_argument("--genes", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pointer_path = output / "candidate-pointer.json"
    if pointer_path.is_file():
        log("Candidate already built; run validation before activation.")
        return
    ann.init_ann()
    state = ann._ensure_state()
    datasets = [state.datasets[did] for did in IDS]
    variables = {}
    inventory = []
    for ds in datasets:
        with h5py.File(ds.processed_path, "r") as file:
            var = read_elem(file["var"])
            if "uns/preprocess" not in file or "uns/log1p" not in file:
                raise RuntimeError(f"{ds.id}: expected documented site log-expression.")
            var.index = [rep.gene_key(name) for name in var.index]
            if not var.index.is_unique:
                raise RuntimeError(f"{ds.id}: duplicated canonical genes")
            variables[ds.id] = var
            inventory.append({"id": ds.id, "cells": ds.n, "genes": len(var),
                "input_scale": "documented site log1p expression", "source": source_signature(ds.processed_path)})
    common = set.intersection(*(set(var.index) for var in variables.values()))
    scores = Counter()
    aliases = {}
    ambiguous = set()
    for ds in datasets:
        var = variables[ds.id]
        if "feature_name" in var:
            for gene, symbol in zip(var.index, var["feature_name"].astype(str)):
                if symbol in aliases and aliases[symbol] != gene:
                    ambiguous.add(symbol)
                aliases[symbol] = gene
        if ds.id == HOLDOUT:
            continue
        rank_column = next((name for name in ("highly_variable_rank", "variances_norm", "dispersions_norm") if name in var), None)
        hvg = var.loc[var["highly_variable"].astype(bool)].copy()
        if rank_column:
            hvg = hvg.sort_values(rank_column, ascending=rank_column == "highly_variable_rank")
        for rank, gene in enumerate(hvg.index):
            if gene in common:
                scores[gene] += 1 / (rank + 100)
    for symbol in ambiguous:
        aliases.pop(symbol, None)
    symbols = {gene: symbol for symbol, gene in aliases.items()}
    genes = sorted([gene for gene, score in scores.most_common()
                    if not symbols.get(gene, "").upper().startswith("MT-")][:args.genes])
    if len(genes) < 1000:
        raise RuntimeError("Insufficient shared informative genes.")
    log(f"Common genes {len(common)}; frozen panel {len(genes)}; holdout {HOLDOUT}")
    folder = output / "model"
    folder.mkdir(exist_ok=True)
    meta_path = folder / "metadata.json"
    if meta_path.is_file():
        model = rep.load_model(str(folder), meta_path.stat().st_mtime_ns)
        meta, arrays = model["metadata"], model["arrays"]
        if meta["inventory"] != inventory or meta["genes"] != genes:
            raise RuntimeError("Source data or build settings changed; use a new version directory.")
    else:
        chunks, training_ids = [], {}
        for ds in datasets:
            if ds.id == HOLDOUT:
                continue
            ids = sample_ids(ds, args.sample_per_atlas, 20261025)
            positions = rep.gene_positions(variables[ds.id], genes)
            log(f"Reading training cells {ds.id}: {len(ids)}")
            parts = []
            with h5py.File(ds.processed_path, "r") as file:
                source = matrix(file)
                for start in range(0, len(ids), 256):
                    normalized, valid, _, _ = rep.normalize_panel(source[ids[start:start+256]], positions, "log1p_total_1e4")
                    if not valid.all():
                        raise RuntimeError(f"{ds.id}: unusable reference training cells")
                    parts.append(normalized)
            chunks.extend(parts)
            training_ids[ds.id] = ids.tolist()
        expression = np.concatenate(chunks)
        mean = expression.mean(axis=0)
        scale = expression.std(axis=0, ddof=1)
        scale[scale < 1e-6] = 1
        log(f"Fit frozen PCA {expression.shape}; no {HOLDOUT} expression used")
        with threadpool_limits(limits=8):
            pca = PCA(n_components=50, svd_solver="randomized", random_state=20261025).fit(np.clip((expression-mean)/scale, -10, 10))
        arrays = {"mean": mean, "scale": scale, "pca_mean": pca.mean_, "components": pca.components_,
                  "explained_variance_ratio": pca.explained_variance_ratio_}
        np.savez_compressed(folder / "projection.npz", **arrays)
        checksum = hashlib.sha256((folder / "projection.npz").read_bytes()).hexdigest()
        panel_id = hashlib.sha256("\n".join(genes).encode()).hexdigest()[:20]
        model_id = "unified-rna-pca-v1-" + checksum[:16]
        meta = {"model_id": model_id, "gene_panel_id": panel_id, "preprocess_version": rep.PREPROCESS_VERSION,
            "genes": genes, "symbol_to_gene": aliases, "dimension": 50,
            "normalization": "log1p(10000 * abundance / total abundance on the fixed model gene panel)",
            "input_scales": ["counts", "log1p_total_1e4"], "min_gene_coverage": rep.MIN_COVERAGE,
            "scale_clip": 10, "projection_sha256": checksum, "batch_correction": False,
            "training_cells": len(expression), "training_ids": training_ids, "seed": 20261025,
            "holdout_dataset": HOLDOUT, "inventory": inventory,
            "training_label_use": "stratified reference sampling only; no label feature or target",
            "created_at": time.time(), "variance_explained": float(pca.explained_variance_ratio_.sum())}
        write(meta_path, meta)
    shards = output / "shards"
    tasks = [(ds.id, ds.n, str(ds.processed_path), str(ds.shard_dir), str(shards / ds.id), str(folder), ds.title) for ds in datasets]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(project_one, tasks))
    # Build once, checkpointing after each atlas; isolated from the serving graph.
    from hnsw_longtail import init_union, load_manifest
    from hnsw_longtail.union.manifest import DatasetEntry, save_manifest
    from hnsw_longtail.union.store import create_or_resize_Z, append_side_arrays
    from hnsw_longtail.union.build import load_index, save_index
    union = output / "union"
    total = sum(ds.n for ds in datasets)
    if not (union / "manifest.json").is_file():
        init_union(union, dim=50, M=16, ef_construction=120, headroom=max(6_000_000, total+100000))
    manifest = load_manifest(union)
    index = load_index(union, manifest)
    index.set_num_threads(args.threads)
    for ds in datasets:
        if manifest.has_dataset(ds.id):
            log(f"Resume: graph complete {ds.id}")
            continue
        vectors = np.load(shards / ds.id / "Z.npy", mmap_mode="r")
        offset = manifest.next_global_id
        mm = create_or_resize_Z(union, manifest, offset+ds.n, copy_old=True)
        mm[offset:offset+ds.n] = vectors
        mm.flush()
        del mm
        for start in range(0, ds.n, 100000):
            stop = min(ds.n, start+100000)
            index.add_items(vectors[start:stop], np.arange(offset+start, offset+stop), num_threads=args.threads)
            log(f"  graph {ds.id} {stop:,}/{ds.n:,}")
        save_index(union, index, manifest)
        append_side_arrays(union, dataset_codes=np.full(ds.n, len(manifest.datasets), dtype=np.int32),
                           local_ids=np.arange(ds.n, dtype=np.int64), global_ids=np.arange(offset, offset+ds.n, dtype=np.int64), labels=ds.labels)
        manifest.datasets.append(DatasetEntry(dataset_id=ds.id, source=str(ds.processed_path), n=ds.n, global_start=offset, global_end=offset+ds.n))
        manifest.n_total = manifest.next_global_id = offset+ds.n
        save_manifest(union, manifest)
    for ds in datasets:
        path = shards / ds.id / "shard_meta.json"
        info = json.loads(path.read_text())
        info.update(search_index=str(union / "hnsw.index"), group_cells=total)
        write(path, info)
    pointer = {"union_dir": str(union), "model_dir": str(folder), "model_id": meta["model_id"],
        "gene_panel_id": meta["gene_panel_id"], "preprocess_version": rep.PREPROCESS_VERSION,
        "dim": 50, "rep": "X_unified", "n_total": total,
        "excluded_datasets": [{"id": "uploadsmoke2", "reason": "Synthetic genes; not biological RNA data"},
            {"id": "pbmc3k-benchmark", "reason": "764-gene benchmark panel; insufficient unified model coverage"},
            {"id": "pbmc68k-benchmark", "reason": "764-gene benchmark panel; insufficient unified model coverage"}],
        "datasets": [{"id": entry.dataset_id, "title": state.datasets[entry.dataset_id].title, "n": entry.n,
            "global_start": entry.global_start, "global_end": entry.global_end,
            "shard_dir": str(shards / entry.dataset_id)} for entry in manifest.datasets]}
    write(pointer_path, pointer)
    log(f"Candidate ready: {total:,} cells, {meta['model_id']}; NOT ACTIVATED")


if __name__ == "__main__":
    main()

