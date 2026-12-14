/**
 * Multi-entry HNSW search (query-time only).
 *
 * Isolated from L0 edge-patching (hnsw_graph_patch.hpp): this header never
 * mutates the graph. It only starts additional base-layer beams from landmark
 * entry points and merges candidates.
 *
 * Adaptive mode:
 *   Always run the default L0 beam first. Score query difficulty from that
 *   result (and optionally a cheap landmark probe). Only hard queries launch
 *   the remaining landmark beams — easy queries pay single-entry cost.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"

namespace annsearch {
namespace multi_entry {

struct Neighbor {
  hnswlib::labeltype id;
  float dist;
};

struct HardConfig {
  enum class Policy { Always, Never, Adaptive };
  enum class Signal {
    Margin,   // hard if d_k / d_1 >= margin_thresh
    Density,  // hard if d_k >= density_thresh (calibrated)
    Probe,    // hard if Jaccard(single, 1-landmark beam) < probe_jaccard
    Combo     // Margin | Density | Probe (enabled signals only)
  };

  Policy policy = Policy::Always;
  Signal signal = Signal::Combo;
  float margin_thresh = 2.5f;     // d_k / max(d_1, eps)
  float density_thresh = -1.f;    // <0 → density signal off
  float probe_jaccard = 0.85f;    // below → hard
  size_t probe_landmarks = 1;     // beams used only for disagreement check
};

struct SearchOutcome {
  std::vector<Neighbor> neighbors;
  bool used_multi = false;
  bool hard = false;
  float hard_score = 0.f;  // larger → harder (for logging / calibration)
  float d1 = 0.f;
  float dk = 0.f;
};

/** Greedy descend from global enterpoint through upper layers → L0 seed. */
template <typename dist_t>
hnswlib::tableint greedy_upper_seed(
    const hnswlib::HierarchicalNSW<dist_t>* alg,
    const void* query_data) {
  hnswlib::tableint currObj = alg->enterpoint_node_;
  dist_t curdist = alg->fstdistfunc_(
      query_data, alg->getDataByInternalId(alg->enterpoint_node_), alg->dist_func_param_);

  for (int level = alg->maxlevel_; level > 0; --level) {
    bool changed = true;
    while (changed) {
      changed = false;
      unsigned int* data = (unsigned int*)alg->get_linklist(currObj, level);
      int size = alg->getListCount(data);
      hnswlib::tableint* datal = (hnswlib::tableint*)(data + 1);
      for (int i = 0; i < size; ++i) {
        hnswlib::tableint cand = datal[i];
        dist_t d = alg->fstdistfunc_(
            query_data, alg->getDataByInternalId(cand), alg->dist_func_param_);
        if (d < curdist) {
          curdist = d;
          currObj = cand;
          changed = true;
        }
      }
    }
  }
  return currObj;
}

template <typename dist_t, typename PQ>
void absorb_candidates(std::unordered_map<hnswlib::tableint, dist_t>& best, PQ&& pq) {
  while (!pq.empty()) {
    auto pr = pq.top();
    pq.pop();
    auto it = best.find(pr.second);
    if (it == best.end() || pr.first < it->second) {
      best[pr.second] = pr.first;
    }
  }
}

template <typename dist_t>
std::vector<Neighbor> finalize_topk(
    const hnswlib::HierarchicalNSW<dist_t>* alg,
    const std::unordered_map<hnswlib::tableint, dist_t>& best,
    size_t k) {
  std::vector<std::pair<dist_t, hnswlib::tableint>> tmp;
  tmp.reserve(best.size());
  for (const auto& kv : best) {
    tmp.emplace_back(kv.second, kv.first);
  }
  size_t take = std::min(k, tmp.size());
  if (take == 0) return {};
  std::partial_sort(
      tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take), tmp.end(),
      [](const auto& a, const auto& b) { return a.first < b.first; });

  std::vector<Neighbor> out;
  out.reserve(take);
  for (size_t i = 0; i < take; ++i) {
    out.push_back(Neighbor{
        alg->getExternalLabel(tmp[i].second),
        static_cast<float>(tmp[i].first)});
  }
  return out;
}

/** d1 / dk from a neighbor list that still may include self. */
inline void extract_d1_dk(
    const std::vector<Neighbor>& nbrs,
    int64_t self_id,
    float& d1,
    float& dk,
    size_t k) {
  d1 = 0.f;
  dk = 0.f;
  size_t seen = 0;
  for (const auto& nb : nbrs) {
    if (self_id >= 0 && (int64_t)nb.id == self_id) continue;
    if (seen == 0) d1 = nb.dist;
    ++seen;
    dk = nb.dist;
    if (seen >= k) break;
  }
}

inline float jaccard_ids(
    const std::vector<Neighbor>& a,
    const std::vector<Neighbor>& b,
    size_t k,
    int64_t self_id) {
  std::unordered_set<hnswlib::labeltype> sa, sb;
  auto fill = [&](const std::vector<Neighbor>& src, std::unordered_set<hnswlib::labeltype>& dst) {
    for (const auto& nb : src) {
      if (self_id >= 0 && (int64_t)nb.id == self_id) continue;
      dst.insert(nb.id);
      if (dst.size() >= k) break;
    }
  };
  fill(a, sa);
  fill(b, sb);
  if (sa.empty() && sb.empty()) return 1.f;
  size_t inter = 0;
  for (auto id : sa) {
    if (sb.count(id)) ++inter;
  }
  size_t uni = sa.size() + sb.size() - inter;
  return uni ? (float)inter / (float)uni : 0.f;
}

/**
 * Merge several base-layer beams.
 * @param include_default  also run standard greedy + L0 beam from enterpoint
 * @param entry_internal   extra L0 start nodes (internal ids)
 */
template <typename dist_t>
std::vector<Neighbor> search_multi_entry(
    const hnswlib::HierarchicalNSW<dist_t>* alg,
    const void* query_data,
    size_t k,
    size_t ef,
    const std::vector<hnswlib::tableint>& entry_internal,
    bool include_default = true) {
  const size_t ef_search = std::max(ef, k);
  std::unordered_map<hnswlib::tableint, dist_t> best;

  if (include_default) {
    hnswlib::tableint seed = greedy_upper_seed(alg, query_data);
    auto pq = alg->template searchBaseLayerST<true>(seed, query_data, ef_search, nullptr);
    absorb_candidates(best, std::move(pq));
  }

  for (hnswlib::tableint ep : entry_internal) {
    if (ep >= alg->cur_element_count) continue;
    auto pq = alg->template searchBaseLayerST<true>(ep, query_data, ef_search, nullptr);
    absorb_candidates(best, std::move(pq));
  }

  return finalize_topk(alg, best, k);
}

/** Brute-force pick m nearest landmarks to query (by L2 on stored vectors). */
template <typename dist_t>
std::vector<hnswlib::tableint> select_closest_landmarks(
    const hnswlib::HierarchicalNSW<dist_t>* alg,
    const void* query_data,
    const std::vector<hnswlib::tableint>& landmarks,
    size_t m) {
  if (landmarks.empty() || m == 0) return {};
  std::vector<std::pair<dist_t, hnswlib::tableint>> scored;
  scored.reserve(landmarks.size());
  for (hnswlib::tableint id : landmarks) {
    if (id >= alg->cur_element_count) continue;
    dist_t d = alg->fstdistfunc_(
        query_data, alg->getDataByInternalId(id), alg->dist_func_param_);
    scored.emplace_back(d, id);
  }
  size_t take = std::min(m, scored.size());
  std::partial_sort(
      scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(take), scored.end(),
      [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<hnswlib::tableint> out;
  out.reserve(take);
  for (size_t i = 0; i < take; ++i) out.push_back(scored[i].second);
  return out;
}

/**
 * Adaptive / always / never multi-entry.
 *
 * Flow:
 *   1) default beam (ef)
 *   2) score hard (margin / density); optionally probe 1 landmark
 *   3) only if hard: select landmarks (lazy) + merge beams (ef_landmark)
 *
 * Lazy landmark selection (QPS):
 *   Pass empty entry_internal + non-null landmark_pool / select_m.
 *   Landmarks are chosen only when multi-entry is needed (or for probe).
 *
 * @param ef_landmark  ef for extra landmark beams; 0 → same as ef
 */
template <typename dist_t>
SearchOutcome search_adaptive(
    const hnswlib::HierarchicalNSW<dist_t>* alg,
    const void* query_data,
    size_t k_fetch,
    size_t k_score,
    size_t ef,
    const std::vector<hnswlib::tableint>& entry_internal,
    const HardConfig& cfg,
    int64_t self_id = -1,
    const std::vector<hnswlib::tableint>* landmark_pool = nullptr,
    size_t select_m = 0,
    size_t ef_landmark = 0) {
  const size_t ef_search = std::max(ef, k_fetch);
  const size_t ef_lm = std::max(ef_landmark ? ef_landmark : ef, k_fetch);
  SearchOutcome out;

  std::unordered_map<hnswlib::tableint, dist_t> best;
  hnswlib::tableint seed = greedy_upper_seed(alg, query_data);
  {
    auto pq = alg->template searchBaseLayerST<true>(seed, query_data, ef_search, nullptr);
    absorb_candidates(best, std::move(pq));
  }

  auto single_nbrs = finalize_topk(alg, best, k_fetch);
  extract_d1_dk(single_nbrs, self_id, out.d1, out.dk, k_score);
  const float eps = 1e-12f;
  const float margin = out.d1 > eps ? (out.dk / out.d1) : out.dk;
  out.hard_score = margin;

  const bool force_multi = (cfg.policy == HardConfig::Policy::Always);
  const bool force_single = (cfg.policy == HardConfig::Policy::Never);

  auto resolve_entries = [&](size_t want_m) -> std::vector<hnswlib::tableint> {
    if (!entry_internal.empty()) {
      if (want_m == 0 || want_m >= entry_internal.size()) return entry_internal;
      return std::vector<hnswlib::tableint>(
          entry_internal.begin(),
          entry_internal.begin() + static_cast<std::ptrdiff_t>(want_m));
    }
    if (!landmark_pool || landmark_pool->empty() || want_m == 0) return {};
    size_t m = select_m ? select_m : want_m;
    m = std::max(m, want_m);
    return select_closest_landmarks(alg, query_data, *landmark_pool, m);
  };

  bool hard = false;
  bool probe_absorbed = false;
  size_t probe_n = 0;
  std::vector<hnswlib::tableint> entries;

  if (force_multi) {
    hard = true;
  } else if (!force_single) {
    const bool use_margin =
        (cfg.signal == HardConfig::Signal::Margin || cfg.signal == HardConfig::Signal::Combo);
    const bool use_density =
        (cfg.signal == HardConfig::Signal::Density || cfg.signal == HardConfig::Signal::Combo) &&
        cfg.density_thresh >= 0.f;
    const bool use_probe =
        (cfg.signal == HardConfig::Signal::Probe || cfg.signal == HardConfig::Signal::Combo);

    if (use_margin && margin >= cfg.margin_thresh) hard = true;
    if (use_density && out.dk >= cfg.density_thresh) hard = true;

    // Probe only if not already hard (except Probe-only mode).
    const bool need_probe =
        use_probe && (cfg.signal == HardConfig::Signal::Probe || !hard);

    if (need_probe) {
      probe_n = std::max<size_t>(1, cfg.probe_landmarks);
      entries = resolve_entries(probe_n);
      probe_n = std::min(probe_n, entries.size());
      std::unordered_map<hnswlib::tableint, dist_t> probe_only;
      for (size_t i = 0; i < probe_n; ++i) {
        hnswlib::tableint ep = entries[i];
        if (ep >= alg->cur_element_count) continue;
        auto pq = alg->template searchBaseLayerST<true>(ep, query_data, ef_lm, nullptr);
        absorb_candidates(probe_only, std::move(pq));
      }
      auto probe_nbrs = finalize_topk(alg, probe_only, k_fetch);
      float jac = jaccard_ids(single_nbrs, probe_nbrs, k_score, self_id);
      out.hard_score = std::max(out.hard_score, 1.f - jac);
      if (jac < cfg.probe_jaccard) hard = true;
      if (hard) {
        for (const auto& kv : probe_only) {
          auto it = best.find(kv.first);
          if (it == best.end() || kv.second < it->second) best[kv.first] = kv.second;
        }
        probe_absorbed = true;
      }
    }
  }

  out.hard = hard;

  if (hard) {
    if (entries.empty()) {
      size_t want = select_m ? select_m : (entry_internal.empty() ? 0 : entry_internal.size());
      if (want == 0 && landmark_pool) want = landmark_pool->size();
      if (want == 0) want = entry_internal.size();
      entries = resolve_entries(want ? want : 8);
    } else if (select_m > entries.size() && landmark_pool) {
      // Had only probe landmarks; expand to full M for hard queries.
      entries = resolve_entries(select_m);
      probe_absorbed = false;  // expanded set; re-run from 0 is simplest/safe
      probe_n = 0;
    }

    if (!entries.empty()) {
      size_t start_i = probe_absorbed ? probe_n : 0;
      for (size_t i = start_i; i < entries.size(); ++i) {
        hnswlib::tableint ep = entries[i];
        if (ep >= alg->cur_element_count) continue;
        auto pq = alg->template searchBaseLayerST<true>(ep, query_data, ef_lm, nullptr);
        absorb_candidates(best, std::move(pq));
      }
      out.used_multi = true;
      out.neighbors = finalize_topk(alg, best, k_fetch);
    } else {
      out.used_multi = false;
      out.neighbors = std::move(single_nbrs);
    }
  } else {
    out.used_multi = false;
    out.neighbors = std::move(single_nbrs);
  }

  return out;
}

}  // namespace multi_entry
}  // namespace annsearch
