"""Stable named search recipes (aligned with tools/hnsw_longtail/search_unified.py)."""

from __future__ import annotations

from typing import Any

RECIPES: dict[str, dict[str, Any]] = {
    "single": {
        "policy": "never",
        "hard_signal": "density",
        "select_per_query": 0,
    },
    "always_m4": {
        "policy": "always",
        "hard_signal": "density",
        "select_per_query": 4,
    },
    "always_m8": {
        "policy": "always",
        "hard_signal": "density",
        "select_per_query": 8,
    },
    "adapt_density_m4": {
        "policy": "adaptive",
        "hard_signal": "density",
        "hard_quantile": 0.70,
        "select_per_query": 4,
    },
    "adapt_probe_m4": {
        "policy": "adaptive",
        "hard_signal": "probe",
        "hard_jaccard": 0.85,
        "select_per_query": 4,
    },
    "adapt_combo_m4": {
        "policy": "adaptive",
        "hard_signal": "combo",
        "hard_margin": 2.5,
        "hard_quantile": 0.70,
        "hard_jaccard": 0.85,
        "select_per_query": 4,
    },
}


def apply_recipe(name: str, **overrides: Any) -> dict[str, Any]:
    if name not in RECIPES:
        raise KeyError(f"unknown recipe {name!r}; choose from {sorted(RECIPES)}")
    out = dict(RECIPES[name])
    out.update(overrides)
    return out
