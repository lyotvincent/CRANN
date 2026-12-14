/**
 * Long-tail HNSW — composable interfaces (patch ⊕ multi-entry).
 *
 * Stages (orthogonal; combine at orchestration layer):
 *
 *   1) Build / load index          → HierarchicalNSW (.index)
 *   2) Edge patch (optional)       → hnsw_graph_patch.hpp / pipeline_bio
 *                                   mutates L0 only; writes patched.index
 *   3) Multi-entry query (optional)→ multi_entry/hnsw_multi_entry.hpp
 *                                   read-only; adaptive hard gating
 *
 * Python orchestration (stable recipes):
 *   tools/hnsw_longtail/search_unified.py
 *     recipes: single | always_m4 | adapt_density_m4 | adapt_probe_m4 | ...
 *   tools/hnsw_longtail/run_seaad_full.sh
 *
 * Combination matrix:
 *   index  ∈ {hnsw.index, patched.index}
 *   policy ∈ {never, always, adaptive}
 *
 * Do not call patch helpers from multi_entry headers (keeps isolation).
 */
#pragma once
