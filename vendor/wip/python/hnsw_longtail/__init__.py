"""Tail-aware HNSW: edge patch ⊕ multi-entry query (pybind11) ⊕ cross-dataset union."""

from __future__ import annotations

from hnsw_longtail._core import Index, multi_entry_search, patch_index, run_pipeline
from hnsw_longtail.recipes import RECIPES, apply_recipe

__all__ = [
    "Index",
    "multi_entry_search",
    "patch_index",
    "run_pipeline",
    "RECIPES",
    "apply_recipe",
    "search_with_recipe",
    # cross-dataset union
    "init_union",
    "ingest_shard",
    "load_manifest",
    "union_search",
    "union_search_by_ids",
]

__version__ = "0.1.0"


def search_with_recipe(
    index: Index,
    *,
    landmarks,
    recipe: str = "adapt_density_m4",
    Z=None,
    query_ids=None,
    query_vectors=None,
    k: int = 15,
    ef: int = 16,
    ef_landmark: int = 0,
    threads: int = 1,
    also_single: bool = False,
    **overrides,
):
    """Run multi-entry search using a named recipe (see RECIPES)."""
    params = apply_recipe(recipe, **overrides)
    return multi_entry_search(
        index,
        Z=Z,
        landmarks=landmarks,
        query_ids=query_ids,
        query_vectors=query_vectors,
        k=k,
        ef=ef,
        ef_landmark=ef_landmark,
        threads=threads,
        also_single=also_single,
        **params,
    )


def init_union(*args, **kwargs):
    from hnsw_longtail.union.build import init_union as _f

    return _f(*args, **kwargs)


def ingest_shard(*args, **kwargs):
    from hnsw_longtail.union.build import ingest_shard as _f

    return _f(*args, **kwargs)


def load_manifest(*args, **kwargs):
    from hnsw_longtail.union.manifest import load_manifest as _f

    return _f(*args, **kwargs)


def union_search(*args, **kwargs):
    """Cross-dataset kNN; see hnsw_longtail.union.search.search."""
    from hnsw_longtail.union.search import search as _f

    return _f(*args, **kwargs)


def union_search_by_ids(*args, **kwargs):
    from hnsw_longtail.union.search import search_from_global_ids as _f

    return _f(*args, **kwargs)
