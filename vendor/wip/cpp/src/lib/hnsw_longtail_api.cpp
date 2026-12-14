#include "lib/hnsw_longtail_api.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

#include "hnsw_graph_patch.hpp"

namespace annsearch {
namespace api {
namespace {

annsearch::multi_entry::HardConfig::Policy parse_policy(const std::string& s) {
  using P = annsearch::multi_entry::HardConfig::Policy;
  if (s == "always") return P::Always;
  if (s == "never") return P::Never;
  if (s == "adaptive") return P::Adaptive;
  throw std::runtime_error("unknown policy (use always|never|adaptive)");
}

annsearch::multi_entry::HardConfig::Signal parse_signal(const std::string& s) {
  using S = annsearch::multi_entry::HardConfig::Signal;
  if (s == "margin") return S::Margin;
  if (s == "density") return S::Density;
  if (s == "probe") return S::Probe;
  if (s == "combo") return S::Combo;
  throw std::runtime_error("unknown hard_signal (use margin|density|probe|combo)");
}

float quantile_sorted(std::vector<float> v, float q) {
  if (v.empty()) return 0.f;
  q = std::min(1.f, std::max(0.f, q));
  std::sort(v.begin(), v.end());
  size_t i = (size_t)std::min(v.size() - 1, (size_t)std::floor(q * (v.size() - 1)));
  return v[i];
}

void pack_neighbors(
    const std::vector<annsearch::multi_entry::Neighbor>& src,
    int32_t self_row,
    int32_t* nb_out,
    float* dist_out,
    int k) {
  size_t w = 0;
  for (size_t t = 0; t < src.size() && w < (size_t)k; ++t) {
    if (self_row >= 0 && (int32_t)src[t].id == self_row) continue;
    nb_out[w] = (int32_t)src[t].id;
    dist_out[w] = src[t].dist;
    ++w;
  }
  for (; w < (size_t)k; ++w) {
    nb_out[w] = -1;
    dist_out[w] = std::numeric_limits<float>::infinity();
  }
}

}  // namespace

annsearch::multi_entry::HardConfig make_hard_config(const HardConfigParams& p) {
  annsearch::multi_entry::HardConfig hcfg;
  hcfg.policy = parse_policy(p.policy);
  hcfg.signal = parse_signal(p.hard_signal);
  hcfg.margin_thresh = p.hard_margin;
  hcfg.density_thresh = p.hard_dk_thresh;
  hcfg.probe_jaccard = p.hard_jaccard;
  hcfg.probe_landmarks = (size_t)std::max(0, p.probe_landmarks);
  return hcfg;
}

Index Index::build(
    const float* Z, size_t n, int dim, int M, int ef_construction, int ef) {
  if (!Z || n == 0 || dim <= 0) throw std::runtime_error("Index.build: invalid Z");
  Index out;
  out.dim_ = dim;
  out.space_ = std::make_unique<hnswlib::L2Space>(dim);
  out.alg_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
      out.space_.get(), n, (size_t)M, (size_t)ef_construction);
  out.alg_->setEf((size_t)ef);
  for (size_t i = 0; i < n; ++i) {
    out.alg_->addPoint(Z + i * (size_t)dim, (hnswlib::labeltype)i);
  }
  return out;
}

Index Index::load(const std::string& path, int dim, size_t max_elements) {
  if (path.empty() || dim <= 0 || max_elements == 0) {
    throw std::runtime_error("Index.load: invalid args");
  }
  Index out;
  out.dim_ = dim;
  out.space_ = std::make_unique<hnswlib::L2Space>(dim);
  out.alg_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
      out.space_.get(), path, false, max_elements, false);
  return out;
}

void Index::save(const std::string& path) const {
  if (!alg_) throw std::runtime_error("Index.save: empty index");
  alg_->saveIndex(path);
}

void Index::set_ef(size_t ef) {
  if (!alg_) throw std::runtime_error("Index.set_ef: empty index");
  alg_->setEf(ef);
}

size_t Index::ef() const {
  if (!alg_) return 0;
  return alg_->ef_;
}

size_t Index::size() const {
  if (!alg_) return 0;
  return alg_->cur_element_count;
}

size_t Index::max_m0() const {
  if (!alg_) return 0;
  return alg_->maxM0_;
}

void Index::search_knn(
    const float* queries,
    size_t nq,
    int k,
    std::vector<int32_t>& ids,
    std::vector<float>& dists) const {
  if (!alg_ || !queries || nq == 0 || k <= 0) {
    throw std::runtime_error("Index.search_knn: invalid args");
  }
  ids.assign(nq * (size_t)k, -1);
  dists.assign(nq * (size_t)k, std::numeric_limits<float>::infinity());
  for (size_t qi = 0; qi < nq; ++qi) {
    auto res = alg_->searchKnnCloserFirst(queries + qi * (size_t)dim_, (size_t)k, nullptr);
    for (size_t t = 0; t < (size_t)k && t < res.size(); ++t) {
      ids[qi * (size_t)k + t] = (int32_t)res[t].second;
      dists[qi * (size_t)k + t] = (float)res[t].first;
    }
  }
}

void patch_l0(
    Index& index,
    const int32_t* neighbors,
    size_t n,
    size_t k,
    const uint8_t* weak_mask,
    const std::string& mode) {
  if (!index.raw() || !neighbors || !weak_mask || n == 0 || k == 0) {
    throw std::runtime_error("patch_l0: invalid args");
  }
  if (mode != "bidir" && mode != "tail") {
    throw std::runtime_error("patch_l0: mode must be bidir or tail");
  }
  if (index.size() != n) {
    throw std::runtime_error("patch_l0: neighbors rows must equal index size");
  }
  auto* alg = index.raw();
  size_t k_use = std::min(k, alg->maxM0_);
  const bool merge = (mode == "tail");

  std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>> patches;
  for (size_t i = 0; i < n; ++i) {
    if (!weak_mask[i]) continue;
    std::vector<hnswlib::tableint> bio_row;
    bio_row.reserve(k_use);
    for (size_t t = 0; t < k_use; ++t) {
      int32_t v = neighbors[i * k + t];
      if (v < 0 || (size_t)v >= n || (size_t)v == i) continue;
      bio_row.push_back((hnswlib::tableint)v);
    }
    std::vector<hnswlib::tableint> row = bio_row;
    if (merge) {
      std::vector<hnswlib::tableint> old;
      hnswlib::linklistsizeint* ll = alg->get_linklist0((hnswlib::tableint)i);
      unsigned short sz = alg->getListCount(ll);
      hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
      for (unsigned short t = 0; t < sz; ++t) old.push_back(data[t]);
      row = annsearch::merge_neighbors_cap(bio_row, old, alg->maxM0_, (hnswlib::tableint)i);
    }
    annsearch::replace_level0_out_neighbors(alg, (hnswlib::tableint)i, row);
    patches.push_back({(hnswlib::tableint)i, std::move(row)});
  }
  annsearch::bidirectional_patch_evict(alg, patches);
}

MultiEntryResult multi_entry_search(
    Index& index,
    const float* Z,
    size_t n,
    int dim,
    const int32_t* landmarks,
    size_t n_landmarks,
    const int32_t* query_ids,
    size_t nq,
    const float* query_vectors,
    int k,
    int ef,
    int ef_landmark,
    int select_per_query,
    const HardConfigParams& hard,
    bool also_single,
    int threads) {
  if (!index.raw() || k <= 0 || ef <= 0 || nq == 0) {
    throw std::runtime_error("multi_entry_search: invalid args");
  }
  if (index.dim() != dim) throw std::runtime_error("multi_entry_search: dim mismatch");
  if (!landmarks || n_landmarks == 0) {
    throw std::runtime_error("multi_entry_search: landmarks required");
  }
  if (!query_vectors && (!Z || !query_ids || n == 0)) {
    throw std::runtime_error("multi_entry_search: need query_vectors or (Z + query_ids)");
  }

  auto* alg = index.raw();
  alg->setEf((size_t)ef);

  std::vector<hnswlib::tableint> landmark_pool;
  landmark_pool.reserve(n_landmarks);
  size_t n_idx = index.size();
  for (size_t i = 0; i < n_landmarks; ++i) {
    int32_t id = landmarks[i];
    if (id >= 0 && (size_t)id < n_idx) landmark_pool.push_back((hnswlib::tableint)id);
  }
  if (landmark_pool.empty()) throw std::runtime_error("multi_entry_search: no valid landmarks");

  HardConfigParams hp = hard;
  auto hcfg = make_hard_config(hp);

  // Calibrate density threshold from single-entry dk quantile when requested.
  if (hcfg.policy == annsearch::multi_entry::HardConfig::Policy::Adaptive &&
      hp.hard_quantile > 0.f && hp.hard_quantile <= 1.f && hcfg.density_thresh < 0.f) {
    if (!Z || !query_ids) {
      throw std::runtime_error(
          "multi_entry_search: hard_quantile calibration needs Z + query_ids");
    }
    std::vector<float> dks;
    dks.reserve(nq);
    annsearch::multi_entry::HardConfig calib = hcfg;
    calib.policy = annsearch::multi_entry::HardConfig::Policy::Never;
    for (size_t qi = 0; qi < nq; ++qi) {
      int32_t row = query_ids[qi];
      if (row < 0 || (size_t)row >= n) continue;
      const float* qv = Z + (size_t)row * (size_t)dim;
      auto out = annsearch::multi_entry::search_adaptive(
          alg, qv, (size_t)k + 1, (size_t)k, (size_t)ef, {}, calib, row);
      dks.push_back(out.dk);
    }
    hcfg.density_thresh = quantile_sorted(dks, hp.hard_quantile);
  }

  const size_t ef_lm = ef_landmark > 0 ? (size_t)ef_landmark : (size_t)ef;
  const size_t select_m =
      select_per_query <= 0 ? landmark_pool.size() : (size_t)select_per_query;
  const int nthreads = std::max(1, threads);

  MultiEntryResult result;
  result.nq = nq;
  result.k = k;
  result.density_thresh_used = hcfg.density_thresh;
  result.neighbors.assign(nq * (size_t)k, -1);
  result.distances.assign(nq * (size_t)k, std::numeric_limits<float>::infinity());
  result.hard_mask.assign(nq, 0);
  result.hard_score.assign(nq, 0.f);
  if (also_single) {
    result.single_neighbors.assign(nq * (size_t)k, -1);
    result.single_distances.assign(nq * (size_t)k, std::numeric_limits<float>::infinity());
  }

  std::atomic<size_t> n_hard{0}, n_multi{0};

  auto body = [&](size_t qi) {
    const float* qv = nullptr;
    int32_t self_row = -1;
    if (query_vectors) {
      qv = query_vectors + qi * (size_t)dim;
    } else {
      self_row = query_ids[qi];
      if (self_row < 0 || (size_t)self_row >= n) return;
      qv = Z + (size_t)self_row * (size_t)dim;
    }

    std::vector<hnswlib::tableint> empty;
    auto outcome = annsearch::multi_entry::search_adaptive(
        alg, qv, (size_t)k + 1, (size_t)k, (size_t)ef, empty, hcfg, self_row,
        &landmark_pool, select_m, ef_lm);

    pack_neighbors(
        outcome.neighbors, self_row, result.neighbors.data() + qi * (size_t)k,
        result.distances.data() + qi * (size_t)k, k);
    result.hard_mask[qi] = outcome.hard ? 1 : 0;
    result.hard_score[qi] = outcome.hard_score;
    if (outcome.hard) n_hard.fetch_add(1, std::memory_order_relaxed);
    if (outcome.used_multi) n_multi.fetch_add(1, std::memory_order_relaxed);

    if (also_single) {
      annsearch::multi_entry::HardConfig scfg = hcfg;
      scfg.policy = annsearch::multi_entry::HardConfig::Policy::Never;
      auto single = annsearch::multi_entry::search_adaptive(
          alg, qv, (size_t)k + 1, (size_t)k, (size_t)ef, {}, scfg, self_row);
      pack_neighbors(
          single.neighbors, self_row, result.single_neighbors.data() + qi * (size_t)k,
          result.single_distances.data() + qi * (size_t)k, k);
    }
  };

  if (nthreads <= 1) {
    for (size_t qi = 0; qi < nq; ++qi) body(qi);
  } else {
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    pool.reserve((size_t)nthreads);
    for (int t = 0; t < nthreads; ++t) {
      pool.emplace_back([&]() {
        for (;;) {
          size_t qi = next.fetch_add(1, std::memory_order_relaxed);
          if (qi >= nq) break;
          body(qi);
        }
      });
    }
    for (auto& th : pool) th.join();
  }

  result.n_hard = n_hard.load();
  result.n_multi = n_multi.load();
  return result;
}

}  // namespace api
}  // namespace annsearch
