"""Cross-dataset ANN via hnsw_longtail Union (shared X_pca 50d)."""
from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .reference_visibility import HIDDEN_ATLAS_IDS

ROOT = Path(__file__).resolve().parents[2]
UNION_POINTER = ROOT / "data" / "ann" / "union.json"
LEGACY_MANIFEST = ROOT / "data" / "ann" / "manifest.json"


class AnnError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class DatasetInfo:
    id: str
    title: str
    n: int
    global_start: int
    global_end: int
    shard_dir: Path
    label_names: list[str] = field(default_factory=list)
    labels: np.ndarray | None = None  # local codes
    umap: np.ndarray | None = None
    processed_path: Path | None = None
    representation_kind: str | None = None
    representation_group: str | None = None
    search_index: Path | None = None
    group_cells: int | None = None
    model_id: str | None = None
    gene_panel_id: str | None = None
    preprocess_version: str | None = None


@dataclass
class UnionState:
    union_dir: Path
    dim: int
    rep: str
    n_total: int
    datasets: dict[str, DatasetInfo]
    # side arrays (mmap)
    Z: np.ndarray | None = None
    dataset_codes: np.ndarray | None = None
    local_ids: np.ndarray | None = None
    global_ids: np.ndarray | None = None
    labels_union: np.ndarray | None = None


_state: UnionState | None = None
_lock = threading.Lock()
_ready = False
_pointer_stamp = None


def _load_pointer() -> dict:
    if not UNION_POINTER.is_file():
        raise AnnError(
            "Union index not built yet. Run: python scripts/build_union.py",
            status_code=503,
        )
    return json.loads(UNION_POINTER.read_text(encoding="utf-8"))


def _load_shard_labels(shard_dir: Path) -> tuple[list[str], np.ndarray | None]:
    names: list[str] = []
    labels = None
    names_path = shard_dir / "label_names.json"
    if names_path.is_file():
        names = json.loads(names_path.read_text(encoding="utf-8"))
    if (shard_dir / "labels.npy").is_file():
        labels = np.load(shard_dir / "labels.npy")
    return names, labels


def init_ann() -> None:
    """Load union pointer + lightweight per-dataset label tables (index opens on demand)."""
    global _state, _ready, _pointer_stamp
    try:
        ptr = _load_pointer()
    except AnnError:
        _ready = False
        _state = None
        return

    union_dir = Path(ptr["union_dir"])
    datasets: dict[str, DatasetInfo] = {}
    for d in ptr.get("datasets", []):
        if d["id"] in HIDDEN_ATLAS_IDS:
            continue
        shard = Path(d["shard_dir"])
        names, labels = _load_shard_labels(shard)
        umap = None
        processed_path = None
        sm = {}
        meta_path = shard / "shard_meta.json"
        if meta_path.is_file():
            try:
                sm = json.loads(meta_path.read_text(encoding="utf-8"))
                src = sm.get("source")
                if src and Path(src).is_file():
                    processed_path = Path(src)
            except Exception:
                pass
        for cand in (
            ROOT / "data" / "ann" / "umap" / f"{d['id']}.npy",
            ROOT / "data" / "legacy_umap" / _umap_alias(d["id"]) / "umap.npy",
        ):
            if cand.is_file():
                umap = np.load(cand, mmap_mode="r")
                break
        datasets[d["id"]] = DatasetInfo(
            id=d["id"],
            title=d.get("title") or d["id"],
            n=int(d["n"]),
            global_start=int(d["global_start"]),
            global_end=int(d["global_end"]),
            shard_dir=shard,
            label_names=names,
            labels=labels,
            umap=umap,
            processed_path=processed_path,
            representation_kind=sm.get("representation_kind"),
            representation_group=sm.get("representation_group"),
            search_index=Path(sm["search_index"]) if sm.get("search_index") else None,
            group_cells=sm.get("group_cells"),
            model_id=sm.get("model_id"), gene_panel_id=sm.get("gene_panel_id"),
            preprocess_version=sm.get("preprocess_version"),
        )

    _state = UnionState(
        union_dir=union_dir,
        dim=int(ptr.get("dim", 50)),
        rep=str(ptr.get("rep", "X_pca")),
        n_total=int(ptr.get("n_total", 0)),
        datasets=datasets,
    )
    _ready = True
    from . import storage
    storage.for_root(ROOT).register_reference(ptr)
    _pointer_stamp = UNION_POINTER.stat().st_mtime_ns


def _umap_alias(ds_id: str) -> str:
    return {
        "sea-ad": "seaad_full",
        "lung": "lung_full",
    }.get(ds_id, ds_id)


def _find_umap_key(obsm_keys: list[str]) -> str | None:
    lower_map = {k.lower(): k for k in obsm_keys}
    for cand in ("x_umap", "x_umap_"):
        if cand in lower_map:
            return lower_map[cand]
    for k in obsm_keys:
        if "umap" in k.lower():
            return k
    return None


def _ensure_umap(ds: DatasetInfo) -> np.ndarray | None:
    """Lazy-load full UMAP into mmap cache under data/ann/umap/."""
    if ds.umap is not None:
        return ds.umap
    cache = ROOT / "data" / "ann" / "umap" / f"{ds.id}.npy"
    if cache.is_file():
        ds.umap = np.load(cache, mmap_mode="r")
        return ds.umap
    if ds.processed_path is None or not ds.processed_path.is_file():
        return None
    try:
        import anndata as ad

        adata = ad.read_h5ad(ds.processed_path, backed="r")
        key = _find_umap_key(list(adata.obsm.keys()) if adata.obsm is not None else [])
        if key is None:
            try:
                adata.file.close()
            except Exception:
                pass
            return None
        # materialize and cache for fast random access / viz overlay
        cache.parent.mkdir(parents=True, exist_ok=True)
        u = np.asarray(adata.obsm[key], dtype=np.float32)
        try:
            adata.file.close()
        except Exception:
            pass
        if u.ndim != 2 or u.shape[0] != ds.n:
            return None
        np.save(cache, u)
        ds.umap = np.load(cache, mmap_mode="r")
        return ds.umap
    except Exception:
        return None


def _ensure_state() -> UnionState:
    if _state is None or not _ready or (UNION_POINTER.is_file() and UNION_POINTER.stat().st_mtime_ns != _pointer_stamp):
        init_ann()
    if _state is None:
        raise AnnError(
            "Union index not ready. Run: python scripts/build_union.py",
            status_code=503,
        )
    return _state


def _open_arrays(st: UnionState) -> None:
    if st.Z is not None:
        return
    from hnsw_longtail.union.store import open_Z

    with _lock:
        if st.Z is not None:
            return
        st.Z = open_Z(st.union_dir)
        st.dataset_codes = np.load(st.union_dir / "dataset_ids.npy", mmap_mode="r")
        st.local_ids = np.load(st.union_dir / "local_ids.npy", mmap_mode="r")
        gpath = st.union_dir / "global_ids.npy"
        if gpath.is_file():
            st.global_ids = np.load(gpath, mmap_mode="r")
        lpath = st.union_dir / "labels.npy"
        if lpath.is_file():
            st.labels_union = np.load(lpath, mmap_mode="r")


def status() -> dict:
    try:
        st = _ensure_state()
    except AnnError as e:
        return {
            "ann_ready": False,
            "mode": "union",
            "detail": e.message,
            "datasets": [],
        }
    return {
        "ann_ready": True,
        "mode": "union",
        "union_dir": str(st.union_dir),
        "rep": st.rep,
        "dim": st.dim,
        "n_total": sum(atlas.n for atlas in st.datasets.values()),
        "datasets": [
            {
                "id": d.id,
                "title": d.title,
                "n_cells": d.n,
                "dim": st.dim,
                "rep": st.rep,
                "global_start": d.global_start,
                "global_end": d.global_end,
                "n_cell_types": len(d.label_names),
                "ready": True,
                "has_umap": d.umap is not None
                or (d.processed_path is not None and d.processed_path.is_file())
                or (ROOT / "data" / "ann" / "umap" / f"{d.id}.npy").is_file(),
                "loaded": st.Z is not None,
                "default_k": 15,
                "default_ef": 64,
                "representation_kind": d.representation_kind,
                "representation_group": d.representation_group,
                "model_id": d.model_id, "gene_panel_id": d.gene_panel_id,
                "preprocess_version": d.preprocess_version,
            }
            for d in st.datasets.values()
        ],
    }


def list_cell_types(dataset_id: str) -> dict:
    st = _ensure_state()
    if dataset_id not in st.datasets:
        raise AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    d = st.datasets[dataset_id]
    if d.labels is None:
        return {"dataset_id": dataset_id, "title": d.title, "n_cells": d.n, "cell_types": []}
    counts = Counter(int(x) for x in d.labels.tolist())
    items = [
        {"label": d.label_names[i] if i < len(d.label_names) else str(i), "count": counts[i]}
        for i in sorted(counts.keys(), key=lambda i: -counts[i])
    ]
    return {"dataset_id": dataset_id, "title": d.title, "n_cells": d.n, "cell_types": items}


def _cell_type(ds: DatasetInfo, local_id: int) -> str | None:
    if ds.labels is None or not ds.label_names:
        return None
    if local_id < 0 or local_id >= len(ds.labels):
        return None
    code = int(ds.labels[local_id])
    if 0 <= code < len(ds.label_names):
        return ds.label_names[code]
    return None


def to_global_id(dataset_id: str, local_id: int) -> int:
    st = _ensure_state()
    if dataset_id not in st.datasets:
        raise AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    d = st.datasets[dataset_id]
    if local_id < 0 or local_id >= d.n:
        raise AnnError(f"local_id out of range [0, {d.n})", status_code=400)
    return d.global_start + int(local_id)


def resolve_global(global_id: int) -> dict:
    st = _ensure_state()
    _open_arrays(st)
    assert st.dataset_codes is not None and st.local_ids is not None
    if global_id < 0 or global_id >= st.n_total:
        raise AnnError(f"global_id out of range [0, {st.n_total})", status_code=400)
    code = int(st.dataset_codes[global_id])
    # datasets dict order may not match codes — use manifest order
    from hnsw_longtail import load_manifest

    m = load_manifest(st.union_dir)
    ds_id = m.datasets[code].dataset_id
    if ds_id not in st.datasets:
        raise AnnError("This cell is not in a searchable atlas.", status_code=404)
    ds = st.datasets[ds_id]
    local_id = int(st.local_ids[global_id])
    return {
        "global_id": int(global_id),
        "dataset_id": ds_id,
        "dataset_title": ds.title,
        "local_id": local_id,
        "cell_type": _cell_type(ds, local_id),
    }


def cell_profile(dataset_id: str, local_id: int) -> dict:
    st = _ensure_state()
    if dataset_id not in st.datasets:
        raise AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    d = st.datasets[dataset_id]
    if local_id < 0 or local_id >= d.n:
        raise AnnError(f"local_id out of range [0, {d.n})", status_code=400)
    gid = d.global_start + local_id
    return {
        "dataset_id": dataset_id,
        "dataset_title": d.title,
        "id": int(local_id),
        "local_id": int(local_id),
        "global_id": int(gid),
        "cell_type": _cell_type(d, local_id),
        "disease": None,
        "donor": None,
        "subclass": None,
    }


def sample_cell(dataset_id: str, cell_type: str | None = None, seed: int | None = None) -> dict:
    st = _ensure_state()
    if dataset_id not in st.datasets:
        raise AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    d = st.datasets[dataset_id]
    rng = np.random.default_rng(seed)
    if cell_type and d.labels is not None and d.label_names:
        try:
            code = d.label_names.index(cell_type)
        except ValueError as e:
            raise AnnError(f"Unknown cell type: {cell_type}", status_code=404) from e
        idx = np.where(d.labels == code)[0]
        if idx.size == 0:
            raise AnnError(f"No cells for type: {cell_type}", status_code=404)
        local_id = int(rng.choice(idx))
    else:
        local_id = int(rng.integers(0, d.n))
    return cell_profile(dataset_id, local_id)


def _pca_2d(points: np.ndarray) -> np.ndarray:
    x = np.asarray(points, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if x.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    k = min(2, vt.shape[0])
    coords = x @ vt[:k].T
    if k == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords), dtype=np.float32)])
    return coords.astype(np.float32)


def _enrich_hits(st: UnionState, hits: list[dict]) -> list[dict]:
    out = []
    dists = [float(h["distance"]) for h in hits]
    max_d = max(dists) if dists else 1.0
    min_d = min(dists) if dists else 0.0
    span = max(max_d - min_d, 1e-8)
    for h in hits:
        ds = st.datasets[h["dataset_id"]]
        local_id = int(h["local_id"])
        dist = float(h["distance"])
        out.append(
            {
                "global_id": int(h["global_id"]),
                "id": local_id,  # local id for UI compatibility
                "local_id": local_id,
                "dataset_id": h["dataset_id"],
                "dataset_title": ds.title,
                "distance": dist,
                "similarity": float(1.0 - (dist - min_d) / span) if len(hits) > 1 else 1.0,
                "cell_type": _cell_type(ds, local_id),
                "disease": None,
                "donor": None,
                "subclass": None,
            }
        )
    return out


def _summarize(neighbors: list[dict], query_meta: dict | None = None) -> dict:
    composition = Counter(h["cell_type"] or "Unknown" for h in neighbors)
    by_dataset = Counter(h["dataset_id"] for h in neighbors)
    dists = [h["distance"] for h in neighbors]
    q_ct = (query_meta or {}).get("cell_type")
    same = sum(1 for h in neighbors if q_ct and h["cell_type"] == q_ct)
    cross = sum(
        1
        for h in neighbors
        if query_meta and h["dataset_id"] != query_meta.get("dataset_id")
    )
    return {
        "n_neighbors": len(neighbors),
        "mean_distance": float(np.mean(dists)) if dists else None,
        "median_distance": float(np.median(dists)) if dists else None,
        "min_distance": float(min(dists)) if dists else None,
        "max_distance": float(max(dists)) if dists else None,
        "same_type_count": same if q_ct else None,
        "same_type_fraction": (same / len(neighbors)) if neighbors and q_ct else None,
        "cross_dataset_count": cross if query_meta else None,
        "cross_dataset_fraction": (cross / len(neighbors)) if neighbors and query_meta else None,
        "composition": [
            {"label": lab, "count": c, "fraction": c / len(neighbors)}
            for lab, c in composition.most_common()
        ],
        "dataset_composition": [
            {
                "dataset_id": did,
                "label": next(
                    (n["dataset_title"] for n in neighbors if n["dataset_id"] == did),
                    did,
                ),
                "count": c,
                "fraction": c / len(neighbors),
            }
            for did, c in by_dataset.most_common()
        ],
    }


def _attach_viz(
    st: UnionState,
    neighbors: list[dict],
    *,
    query: dict | None = None,
    query_vector: np.ndarray | None = None,
) -> dict:
    _open_arrays(st)
    assert st.Z is not None

    # Local PCA in shared X_pca space (works across datasets)
    local_points = []
    gids = []
    roles = []
    if query and query.get("global_id") is not None:
        gids.append(int(query["global_id"]))
        roles.append("query")
    gids.extend(int(h["global_id"]) for h in neighbors)
    roles.extend(["neighbor"] * len(neighbors))

    if gids:
        if query is None and query_vector is not None:
            mat = np.vstack(
                [query_vector.reshape(1, -1), st.Z[np.asarray([h["global_id"] for h in neighbors], dtype=np.int64)]]
            )
            roles = ["query"] + ["neighbor"] * len(neighbors)
            ids_for_local: list[int | None] = [None] + [int(h["global_id"]) for h in neighbors]
            meta_list: list[dict | None] = [None] + list(neighbors)
        else:
            mat = st.Z[np.asarray(gids, dtype=np.int64)]
            ids_for_local = list(gids)
            meta_list = [query] + list(neighbors) if query and query.get("global_id") is not None else list(neighbors)
            if query and query.get("global_id") is not None:
                meta_list = [query] + list(neighbors)
        coords = _pca_2d(mat)
        for i, role in enumerate(roles):
            meta = meta_list[i] if i < len(meta_list) else None
            local_points.append(
                {
                    "id": meta.get("local_id") if meta else None,
                    "global_id": ids_for_local[i],
                    "dataset_id": meta.get("dataset_id") if meta else None,
                    "role": role,
                    "x": float(coords[i, 0]),
                    "y": float(coords[i, 1]),
                    "cell_type": meta.get("cell_type") if meta else None,
                    "distance": None if role == "query" else (meta or {}).get("distance"),
                    "similarity": None if role == "query" else (meta or {}).get("similarity"),
                }
            )

    # UMAP overlay only for query's home dataset (spaces differ across atlases)
    umap_points = []
    has_umap = False
    if query and query.get("dataset_id") in st.datasets:
        ds = st.datasets[query["dataset_id"]]
        umap = _ensure_umap(ds)
        if umap is not None:
            has_umap = True
            q_local = int(query["local_id"])
            u = np.asarray(umap[q_local], dtype=np.float32)
            umap_points.append(
                {
                    "id": q_local,
                    "global_id": int(query["global_id"]),
                    "dataset_id": ds.id,
                    "role": "query",
                    "umap_1": float(u[0]),
                    "umap_2": float(u[1]),
                    "cell_type": query.get("cell_type"),
                    "distance": None,
                    "similarity": None,
                }
            )
            for h in neighbors:
                if h["dataset_id"] != ds.id:
                    continue
                u = np.asarray(umap[int(h["local_id"])], dtype=np.float32)
                umap_points.append(
                    {
                        "id": int(h["local_id"]),
                        "global_id": int(h["global_id"]),
                        "dataset_id": ds.id,
                        "role": "neighbor",
                        "umap_1": float(u[0]),
                        "umap_2": float(u[1]),
                        "cell_type": h.get("cell_type"),
                        "distance": h.get("distance"),
                        "similarity": h.get("similarity"),
                    }
                )

    return {"umap": umap_points, "local": local_points, "has_umap": has_umap}


def search(
    *,
    dataset_id: str | None = None,
    query_id: int | None = None,
    global_id: int | None = None,
    vector: list[float] | np.ndarray | None = None,
    filter_dataset_ids: list[str] | None = None,
    k: int = 15,
    ef: int = 64,
) -> dict:
    from hnsw_longtail import union_search, union_search_by_ids

    st = _ensure_state()
    _open_arrays(st)

    if filter_dataset_ids is None:
        filter_dataset_ids = list(st.datasets)
    elif not filter_dataset_ids or any(did not in st.datasets for did in filter_dataset_ids):
        raise AnnError("The reference scope contains an unavailable atlas.", status_code=400)

    query_meta = None
    q_vec = None
    mode = "vector"

    if vector is not None:
        q_vec = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if q_vec.shape[1] != st.dim:
            raise AnnError(f"dim mismatch: got {q_vec.shape[1]}, expect {st.dim}", status_code=400)
        # When restricting atlases, over-fetch because HNSW candidates are often
        # dominated by the query's home cluster (independent PCAs).
        overfetch = 40 if filter_dataset_ids else 5
        hits_raw = union_search(
            st.union_dir,
            q_vec,
            k=k,
            ef=max(ef, 200) if filter_dataset_ids else ef,
            dataset_ids=filter_dataset_ids,
            overfetch=overfetch,
        )
        mode = "vector"
    else:
        if global_id is None:
            if dataset_id is None or query_id is None:
                raise AnnError("Provide vector, or global_id, or dataset_id+query_id", status_code=400)
            global_id = to_global_id(dataset_id, query_id)
        query_meta = resolve_global(int(global_id))
        # UI compatibility: treat local_id as query_id
        query_meta["query_id"] = int(query_meta["local_id"])
        overfetch = 40 if filter_dataset_ids else 5
        batch = union_search_by_ids(
            st.union_dir,
            np.asarray([int(global_id)], dtype=np.int64),
            k=k,
            ef=max(ef, 200) if filter_dataset_ids else ef,
            dataset_ids=filter_dataset_ids,
            overfetch=overfetch,
        )
        hits_raw = batch[0]
        mode = "id"

    neighbors = _enrich_hits(st, hits_raw)
    if filter_dataset_ids and not neighbors:
        raise AnnError(
            "No neighbors in the selected atlases. With independently computed X_pca, "
            "HNSW candidates often stay inside the query atlas — try including the query "
            "atlas in Search scope, or use a jointly aligned embedding.",
            status_code=404,
        )
    summary = _summarize(neighbors, query_meta)
    result: dict[str, Any] = {
        "mode": "union",
        "dataset_id": "union",
        "title": "Cross-atlas Union (X_pca 50d)",
        "rep": st.rep,
        "neighbors": neighbors,
        "summary": summary,
        "filter_dataset_ids": filter_dataset_ids,
        "query": {
            "mode": mode,
            "k": k,
            "ef": ef,
            "policy": "union",
            **(query_meta or {"dim": st.dim}),
        },
    }
    result["viz"] = _attach_viz(
        st,
        neighbors,
        query=query_meta,
        query_vector=q_vec[0] if q_vec is not None else None,
    )
    return result


def search_from_cells(
    *,
    dataset_id: str,
    local_ids: list[int],
    filter_dataset_ids: list[str] | None = None,
    k: int = 30,
    ef: int = 128,
    exclude_query_cells: bool = True,
) -> dict:
    """Search by mean X_pca of selected local cells (box / multi-cell query)."""
    st = _ensure_state()
    _open_arrays(st)
    assert st.Z is not None
    if dataset_id not in st.datasets:
        raise AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    ds = st.datasets[dataset_id]

    ids = sorted({int(i) for i in local_ids if isinstance(i, (int, np.integer))})
    ids = [i for i in ids if 0 <= i < ds.n]
    if len(ids) < 1:
        raise AnnError("No valid local_ids in selection.", status_code=400)
    if len(ids) > 2000:
        raise AnnError("Too many cells in selection (max 2000).", status_code=400)

    gids = np.asarray([ds.global_start + i for i in ids], dtype=np.int64)
    centroid = np.asarray(st.Z[gids], dtype=np.float32).mean(axis=0)

    fetch_k = k + (len(ids) if exclude_query_cells else 0)
    fetch_k = min(max(fetch_k, k), 100)
    raw = search(
        vector=centroid.tolist(),
        filter_dataset_ids=filter_dataset_ids,
        k=fetch_k,
        ef=max(ef, 128),
    )
    qset = set(int(g) for g in gids.tolist())
    neighbors = list(raw.get("neighbors") or [])
    if exclude_query_cells:
        neighbors = [h for h in neighbors if int(h.get("global_id", -1)) not in qset]
    neighbors = neighbors[:k]
    raw["neighbors"] = neighbors
    raw["summary"] = _summarize(neighbors, None)
    raw["query"] = {
        "mode": "centroid",
        "dataset_id": dataset_id,
        "dataset_title": ds.title,
        "n_query_cells": len(ids),
        "local_ids_sample": ids[:20],
        "dim": st.dim,
        "k": k,
        "ef": ef,
        "policy": "union",
        "cell_type": None,
    }
    # Prefer framing viz around selection's home atlas using first selected cell as anchor
    anchor = {
        "global_id": int(gids[0]),
        "dataset_id": dataset_id,
        "dataset_title": ds.title,
        "local_id": int(ids[0]),
        "cell_type": _cell_type(ds, int(ids[0])),
    }
    raw["viz"] = _attach_viz(st, neighbors, query=anchor, query_vector=centroid)
    raw["selection"] = {
        "dataset_id": dataset_id,
        "n_cells": len(ids),
        "local_ids": ids,
    }
    return raw


def atlas_umap_sample(dataset_id: str, max_points: int = 8000, seed: int = 0) -> dict:
    st = _ensure_state()
    if dataset_id not in st.datasets:
        raise AnnError(f"Unknown dataset: {dataset_id}", status_code=404)
    d = st.datasets[dataset_id]
    umap = _ensure_umap(d)
    if umap is None:
        raise AnnError("UMAP not available for this dataset", status_code=404)
    rng = np.random.default_rng(seed)
    take = min(max_points, d.n)
    idx = rng.choice(d.n, size=take, replace=False)
    idx.sort()
    u = np.asarray(umap[idx], dtype=np.float32)
    colors = [_cell_type(d, int(i)) or "Unknown" for i in idx]
    return {
        "dataset_id": dataset_id,
        "n": take,
        "umap_1": u[:, 0].astype(float).tolist(),
        "umap_2": u[:, 1].astype(float).tolist(),
        "cell_types": colors,
        "ids": idx.astype(int).tolist(),
    }


# --- backward-compatible wrappers used by older routes ---

def list_searchable() -> list[dict]:
    return status()["datasets"]


def search_by_id(dataset_id: str, query_id: int, *, k: int = 15, ef: int = 64, **_kwargs) -> dict:
    return search(dataset_id=dataset_id, query_id=query_id, k=k, ef=ef)


def search_by_vector(dataset_id: str, vector, *, k: int = 15, ef: int = 64, **_kwargs) -> dict:
    # dataset_id ignored for vector query except as optional filter
    return search(vector=vector, filter_dataset_ids=[dataset_id] if dataset_id and dataset_id != "union" else None, k=k, ef=ef)
