/**
 * Library entry for pipeline_bio (used by CLI wrapper + pybind11).
 */
#include "lib/pipeline_bio_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "hnsw_graph_patch.hpp"
#include "hnswlib/hnswlib.h"
#include "repaired_graph_index.hpp"

// cnpy only needed when writing npy/npz under out_dir
#include "cnpy.h"

namespace {

float np_quantile_linear(std::vector<float> w, float q) {
  if (w.empty()) return 0.f;
  std::sort(w.begin(), w.end());
  const size_t n = w.size();
  if (n == 1) return w[0];
  float pos = q * static_cast<float>(n - 1);
  size_t lo = static_cast<size_t>(std::floor(pos));
  size_t hi = static_cast<size_t>(std::ceil(pos));
  if (lo >= n) lo = n - 1;
  if (hi >= n) hi = n - 1;
  if (lo == hi) return w[lo];
  float frac = pos - static_cast<float>(lo);
  return w[lo] + (w[hi] - w[lo]) * frac;
}

struct Args {
  // --- required I/O ---
  std::string out_dir = "out_bio";

  // --- optional I/O ---
  std::string load_index;       // skip build if set
  bool save_baseline = true;    // out_dir/hnsw.index
  bool save_patched = true;     // out_dir/patched.index (recommended L0 patch)
  bool save_npz = false;      // out_dir/final_index.npz (optional debug)
  bool save_rann = false;       // out_dir/repaired.rann (optional ANRG)

  // --- patch mode: always weak-only + bidir + evict (validated default) ---
  // "bidir" | "tail"  (tail = bidir + merge old L0)
  std::string patch_mode = "bidir";

  // --- main knobs ---
  int k = 50;
  int M = 48;
  int ef_construction = 500;
  int ef_query = 400;
  float weak_q = 0.8f;

  // --- advanced (defaults match prior pipeline; rarely need change) ---
  int seed_multiplier = 8;
  int local_k = 64;
  int hops = 2;
  int budget = 1500;
  float lambda_base = 1.1f;
  float lambda_gain = 0.2f;
  float snn_weight = 0.15f;
  bool rerank_only_weak = false;
};

std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  if (dir.back() == '/' || dir.back() == '\\') return dir + name;
  return dir + "/" + name;
}

void knn_fill_row(
    hnswlib::HierarchicalNSW<float>* alg,
    const float* Z,
    int dim,
    size_t n_points,
    size_t row,
    int k_query,
    int k_out,
    int32_t* out_ids,
    float* out_dists) {
  int kq = (int)std::min((size_t)k_query, n_points);
  if (kq < 1) kq = 1;
  auto res = alg->searchKnnCloserFirst(Z + row * (size_t)dim, (size_t)kq, nullptr);
  for (int t = 0; t < k_out; ++t) {
    int idx = t + 1;
    if (idx < (int)res.size()) {
      out_ids[t] = (int32_t)res[(size_t)idx].second;
      out_dists[t] = (float)res[(size_t)idx].first;
    } else {
      out_ids[t] = -1;
      out_dists[t] = std::numeric_limits<float>::infinity();
    }
  }
}

void weak_fit_predict(
    const std::vector<int32_t>& seed_ids,
    const std::vector<float>& seed_dists,
    size_t n,
    int seed_k,
    int k_graph,
    float q,
    std::vector<uint8_t>& weak_mask,
    std::vector<float>& weak_score) {
  const int m = std::min(10, seed_k);
  std::vector<float> density(n, 0.f);
  for (size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (int j = 0; j < m; ++j) {
      s += (double)seed_dists[i * (size_t)seed_k + (size_t)j];
    }
    density[i] = (float)(s / (double)std::max(1, m));
  }

  int kk = std::min(k_graph, seed_k);
  std::vector<std::unordered_set<int32_t>> topk_sets(n);
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < kk; ++j) {
      int32_t v = seed_ids[i * (size_t)seed_k + (size_t)j];
      if (v >= 0) topk_sets[i].insert(v);
    }
  }

  std::vector<float> mutual(n, 0.f);
  for (size_t i = 0; i < n; ++i) {
    int cnt = 0;
    for (int j = 0; j < kk; ++j) {
      int32_t v = seed_ids[i * (size_t)seed_k + (size_t)j];
      if (v >= 0 && (size_t)v < n && topk_sets[(size_t)v].count((int32_t)i)) ++cnt;
    }
    mutual[i] = (float)cnt / (float)std::max(1, kk);
  }

  const float alpha = 0.4f, beta = 0.3f, gamma = 0.3f;
  std::vector<float> instability(n, 0.f);

  auto minmax = [](std::vector<float>& x) {
    float lo = *std::min_element(x.begin(), x.end());
    float hi = *std::max_element(x.begin(), x.end());
    if (hi <= lo) {
      std::fill(x.begin(), x.end(), 0.f);
      return;
    }
    for (float& v : x) v = (v - lo) / (hi - lo);
  };

  std::vector<float> dn = density, inst = instability, mn = mutual;
  minmax(dn);
  minmax(inst);
  minmax(mn);

  weak_score.resize(n);
  for (size_t i = 0; i < n; ++i) {
    weak_score[i] = alpha * dn[i] + beta * inst[i] + gamma * (1.f - mn[i]);
  }

  float thr = np_quantile_linear(weak_score, q);
  weak_mask.resize(n);
  for (size_t i = 0; i < n; ++i) weak_mask[i] = (weak_score[i] >= thr) ? 1u : 0u;
}

float minmax_norm_scalar(float x, const std::vector<float>& arr) {
  float lo = *std::min_element(arr.begin(), arr.end());
  float hi = *std::max_element(arr.begin(), arr.end());
  if (hi <= lo) return 0.f;
  return (x - lo) / (hi - lo);
}

std::vector<int32_t> expand_for_node(
    int32_t i,
    const float* Z,
    int dim,
    size_t n,
    const int32_t* seed_ids_row,
    int seed_k,
    const std::vector<std::vector<int32_t>>& local_adj,
    float seed_radius,
    float lambda_scale,
    int hops,
    int budget) {
  std::unordered_set<int32_t> visited;
  for (int t = 0; t < seed_k; ++t) {
    int32_t x = seed_ids_row[t];
    if (x >= 0 && (size_t)x < n && x != i) visited.insert(x);
  }
  if ((int)visited.size() >= budget) {
    std::vector<int32_t> out;
    out.reserve((size_t)budget);
    for (int32_t v : visited) {
      out.push_back(v);
      if ((int)out.size() >= budget) break;
    }
    return out;
  }

  std::vector<int32_t> frontier;
  for (int32_t v : visited) frontier.push_back(v);

  const float* zi = Z + (size_t)i * (size_t)dim;
  float radius2 = lambda_scale * seed_radius;

  for (int h = 0; h < hops; ++h) {
    if (frontier.empty()) break;
    std::vector<int32_t> nxt;
    for (int32_t v : frontier) {
      if ((size_t)v >= n) continue;
      for (int32_t u : local_adj[(size_t)v]) {
        if (u < 0 || (size_t)u >= n) continue;
        if (u == i || visited.count(u)) continue;
        const float* zu = Z + (size_t)u * (size_t)dim;
        float d2 = 0.f;
        for (int c = 0; c < dim; ++c) {
          float t = zi[c] - zu[c];
          d2 += t * t;
        }
        if (d2 > radius2) continue;
        visited.insert(u);
        nxt.push_back(u);
        if ((int)visited.size() >= budget) break;
      }
      if ((int)visited.size() >= budget) break;
    }
    frontier = std::move(nxt);
    if ((int)visited.size() >= budget) break;
  }

  return std::vector<int32_t>(visited.begin(), visited.end());
}

void exact_rerank_topk(
    const float* Z,
    const float* norms,
    int dim,
    size_t n,
    int32_t i,
    const std::vector<int32_t>& cands,
    int k,
    int32_t* out_ids,
    float* out_dists) {
  const int m = (int)cands.size();
  if (m == 0) {
    for (int t = 0; t < k; ++t) {
      out_ids[t] = -1;
      out_dists[t] = std::numeric_limits<float>::infinity();
    }
    return;
  }
  const float* zi = Z + (size_t)i * (size_t)dim;
  float ni = norms[(size_t)i];
  std::vector<float> d2((size_t)m);
  for (int t = 0; t < m; ++t) {
    int32_t j = cands[(size_t)t];
    if (j < 0 || (size_t)j >= n) {
      d2[(size_t)t] = std::numeric_limits<float>::infinity();
      continue;
    }
    float dot = 0.f;
    const float* zj = Z + (size_t)j * (size_t)dim;
    for (int c = 0; c < dim; ++c) dot += zi[c] * zj[c];
    d2[(size_t)t] = ni + norms[(size_t)j] - 2.f * dot;
  }
  int take = std::min(k, m);
  std::vector<int> order((size_t)m);
  std::iota(order.begin(), order.end(), 0);
  std::nth_element(order.begin(), order.begin() + take, order.end(), [&](int a, int b) { return d2[(size_t)a] < d2[(size_t)b]; });
  std::sort(order.begin(), order.begin() + take, [&](int a, int b) { return d2[(size_t)a] < d2[(size_t)b]; });
  for (int t = 0; t < take; ++t) {
    int idx = order[(size_t)t];
    out_ids[t] = cands[(size_t)idx];
    out_dists[t] = d2[(size_t)idx];
  }
  for (int t = take; t < k; ++t) {
    out_ids[t] = -1;
    out_dists[t] = std::numeric_limits<float>::infinity();
  }
}

void refine_all(
    const std::vector<float>& Z,
    size_t n,
    int dim,
    const std::vector<int32_t>& seed_ids,
    const std::vector<float>& seed_dists,
    int seed_k,
    const std::vector<std::vector<int32_t>>& local_adj,
    const std::vector<uint8_t>& weak_mask,
    const std::vector<float>& weak_score,
    int k,
    int hops,
    int budget,
    float lambda_base,
    float lambda_gain,
    std::vector<int32_t>& final_ids,
    std::vector<float>& final_dists) {
  std::vector<float> norms(n, 0.f);
  for (size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (int c = 0; c < dim; ++c) {
      float v = Z[i * (size_t)dim + (size_t)c];
      s += (double)v * (double)v;
    }
    norms[i] = (float)s;
  }

  final_ids.resize(n * (size_t)k);
  final_dists.resize(n * (size_t)k);

  for (size_t i = 0; i < n; ++i) {
    auto i32 = (int32_t)i;
    std::vector<int32_t> cands;
    if (weak_mask[i]) {
      float ws = minmax_norm_scalar(weak_score[i], weak_score);
      float lambda_i = lambda_base + lambda_gain * ws;
      float seed_radius = seed_dists[i * (size_t)seed_k + (size_t)seed_k - 1];
      cands = expand_for_node(
          i32,
          Z.data(),
          dim,
          n,
          seed_ids.data() + i * (size_t)seed_k,
          seed_k,
          local_adj,
          seed_radius,
          lambda_i,
          hops,
          budget);
    } else {
      cands.resize((size_t)seed_k);
      for (int t = 0; t < seed_k; ++t) cands[(size_t)t] = seed_ids[i * (size_t)seed_k + (size_t)t];
    }
    exact_rerank_topk(
        Z.data(),
        norms.data(),
        dim,
        n,
        (int32_t)i,
        cands,
        k,
        final_ids.data() + i * (size_t)k,
        final_dists.data() + i * (size_t)k);

    if (((i + 1) % 1000) == 0) {
      std::cout << "refine progress: " << (i + 1) << "/" << n << "\n";
    }
  }
}

void bio_aware_rerank(
    const std::vector<float>& Z,
    size_t n,
    int dim,
    const std::vector<int32_t>& seed_ids,
    int seed_k,
    const std::vector<int32_t>& final_ids,
    const std::vector<float>& final_dists,
    int k,
    float snn_weight,
    bool only_weak,
    const std::vector<uint8_t>& weak_mask,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_dists) {
  int snn_cols = std::min(64, seed_k);
  std::vector<std::unordered_set<int32_t>> seed_sets(n);
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < snn_cols; ++j) {
      int32_t v = seed_ids[i * (size_t)seed_k + (size_t)j];
      if (v >= 0) seed_sets[i].insert(v);
    }
  }

  out_ids.resize(n * (size_t)k);
  out_dists.resize(n * (size_t)k);

  for (size_t i = 0; i < n; ++i) {
    if (only_weak && weak_mask[i] == 0) {
      for (int t = 0; t < k; ++t) {
        out_ids[i * (size_t)k + (size_t)t] = final_ids[i * (size_t)k + (size_t)t];
        out_dists[i * (size_t)k + (size_t)t] = final_dists[i * (size_t)k + (size_t)t];
      }
      continue;
    }

    const float* zi = Z.data() + i * (size_t)dim;
    std::vector<int32_t> cands;
    for (int t = 0; t < k; ++t) {
      int32_t x = final_ids[i * (size_t)k + (size_t)t];
      if (x >= 0) cands.push_back(x);
    }
    if (cands.empty()) {
      for (int t = 0; t < k; ++t) {
        out_ids[i * (size_t)k + (size_t)t] = -1;
        out_dists[i * (size_t)k + (size_t)t] = std::numeric_limits<float>::infinity();
      }
      continue;
    }

    const auto& ni = seed_sets[i];
    std::vector<float> dist2(cands.size());
    std::vector<float> snn_scores(cands.size());
    for (size_t t = 0; t < cands.size(); ++t) {
      int32_t j = cands[t];
      const float* zj = Z.data() + (size_t)j * (size_t)dim;
      float s = 0.f;
      for (int c = 0; c < dim; ++c) {
        float df = zi[c] - zj[c];
        s += df * df;
      }
      dist2[t] = s;
      const auto& nj = seed_sets[(size_t)j];
      if (ni.empty() && nj.empty()) {
        snn_scores[t] = 0.f;
      } else {
        size_t inter = 0;
        for (int32_t x : ni) {
          if (nj.count(x)) ++inter;
        }
        size_t union_sz = ni.size() + nj.size() - inter;
        snn_scores[t] = union_sz > 0 ? (float)inter / (float)union_sz : 0.f;
      }
    }

    std::vector<float> scores(cands.size());
    for (size_t t = 0; t < cands.size(); ++t) {
      scores[t] = dist2[t] - snn_weight * snn_scores[t];
    }

    int take = (int)std::min((size_t)k, cands.size());
    std::vector<int> order(cands.size());
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + take, order.end(), [&](int a, int b) { return scores[(size_t)a] < scores[(size_t)b]; });
    std::sort(order.begin(), order.begin() + take, [&](int a, int b) { return scores[(size_t)a] < scores[(size_t)b]; });

    for (int t = 0; t < take; ++t) {
      int idx = order[(size_t)t];
      out_ids[i * (size_t)k + (size_t)t] = cands[(size_t)idx];
      out_dists[i * (size_t)k + (size_t)t] = dist2[(size_t)idx];
    }
    for (int t = take; t < k; ++t) {
      out_ids[i * (size_t)k + (size_t)t] = -1;
      out_dists[i * (size_t)k + (size_t)t] = std::numeric_limits<float>::infinity();
    }

    if (((i + 1) % 2000) == 0) {
      std::cout << "bio rerank progress: " << (i + 1) << "/" << n << "\n";
    }
  }
}

void build_csr(
    const std::vector<int32_t>& neighbors,
    const std::vector<float>& distances,
    size_t n,
    int k,
    std::vector<int64_t>& indptr,
    std::vector<int32_t>& indices,
    std::vector<float>& data) {
  std::vector<int64_t> counts(n, 0);
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      int32_t col = neighbors[i * (size_t)k + (size_t)j];
      float v = distances[i * (size_t)k + (size_t)j];
      if (col >= 0 && std::isfinite(v)) counts[i]++;
    }
  }
  indptr.assign(n + 1, 0);
  for (size_t i = 0; i < n; ++i) indptr[i + 1] = indptr[i] + counts[i];
  indices.resize((size_t)indptr[n]);
  data.resize((size_t)indptr[n]);
  std::vector<int64_t> cur = indptr;
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      int32_t col = neighbors[i * (size_t)k + (size_t)j];
      float v = distances[i * (size_t)k + (size_t)j];
      if (col >= 0 && std::isfinite(v)) {
        int64_t pos = cur[i]++;
        indices[(size_t)pos] = col;
        data[(size_t)pos] = v;
      }
    }
  }
}

void save_npz_final(
    const std::string& path,
    const std::vector<int32_t>& neighbors,
    const std::vector<float>& distances,
    const std::vector<uint8_t>& weak_mask,
    const std::vector<float>& weak_score,
    size_t n,
    int k,
    int z_dim,
    const std::vector<int64_t>& indptr,
    const std::vector<int32_t>& indices,
    const std::vector<float>& adj_data,
    const std::string& meta_json) {
  cnpy::npz_save(path, "neighbors", neighbors.data(), {n, (size_t)k}, "w");
  cnpy::npz_save(path, "distances", distances.data(), {n, (size_t)k}, "a");
  std::vector<uint8_t> wm(weak_mask.begin(), weak_mask.end());
  cnpy::npz_save(path, "weak_mask", wm.data(), {n}, "a");
  cnpy::npz_save(path, "weak_score", weak_score.data(), {n}, "a");
  cnpy::npz_save(path, "adj_indptr", indptr.data(), {n + 1}, "a");
  cnpy::npz_save(path, "adj_indices", indices.data(), {(size_t)indices.size()}, "a");
  cnpy::npz_save(path, "adj_data", adj_data.data(), {(size_t)adj_data.size()}, "a");
  std::vector<int64_t> adj_shape = {(int64_t)n, (int64_t)n};
  cnpy::npz_save(path, "adj_shape", adj_shape.data(), {2}, "a");

  int64_t n_cells = (int64_t)n;
  int32_t k_neighbors = (int32_t)k;
  int32_t z_dim32 = (int32_t)z_dim;
  cnpy::npz_save(path, "n_cells", &n_cells, {1}, "a");
  cnpy::npz_save(path, "k_neighbors", &k_neighbors, {1}, "a");
  cnpy::npz_save(path, "z_dim", &z_dim32, {1}, "a");

  std::vector<uint8_t> mj(meta_json.begin(), meta_json.end());
  cnpy::npz_save(path, "meta_json", mj.data(), {mj.size()}, "a");
}


}  // namespace

namespace annsearch {
namespace api {

static Args to_args(const PipelineConfig& cfg) {
  Args a;
  a.out_dir = cfg.out_dir.empty() ? std::string("out_bio") : cfg.out_dir;
  a.load_index = cfg.load_index;
  a.save_baseline = cfg.save_baseline;
  a.save_patched = cfg.save_patched;
  a.save_npz = cfg.save_npz;
  a.save_rann = cfg.save_rann;
  a.patch_mode = cfg.patch_mode;
  a.k = cfg.k;
  a.M = cfg.M;
  a.ef_construction = cfg.ef_construction;
  a.ef_query = cfg.ef_query;
  a.weak_q = cfg.weak_q;
  a.seed_multiplier = cfg.seed_multiplier;
  a.local_k = cfg.local_k;
  a.hops = cfg.hops;
  a.budget = cfg.budget;
  a.lambda_base = cfg.lambda_base;
  a.lambda_gain = cfg.lambda_gain;
  a.snn_weight = cfg.snn_weight;
  a.rerank_only_weak = cfg.rerank_only_weak;
  return a;
}

PipelineResult run_pipeline_bio(
    const float* Z_in,
    size_t n,
    int dim,
    const PipelineConfig& cfg) {
  if (!Z_in || n == 0 || dim <= 0) {
    throw std::runtime_error("run_pipeline_bio: invalid Z");
  }
  if (cfg.patch_mode != "bidir" && cfg.patch_mode != "tail") {
    throw std::runtime_error("run_pipeline_bio: patch_mode must be bidir or tail");
  }

  Args args = to_args(cfg);
  const bool write_disk = !cfg.out_dir.empty();
  if (write_disk) {
    std::filesystem::create_directories(args.out_dir);
  }

  const std::string path_hnsw = join_path(args.out_dir, "hnsw.index");
  const std::string path_patched = join_path(args.out_dir, "patched.index");
  const std::string path_neighbors = join_path(args.out_dir, "neighbors.npy");
  const std::string path_distances = join_path(args.out_dir, "distances.npy");
  const std::string path_weak_mask = join_path(args.out_dir, "weak_mask.npy");
  const std::string path_weak_score = join_path(args.out_dir, "weak_score.npy");
  const std::string path_npz = join_path(args.out_dir, "final_index.npz");
  const std::string path_rann = join_path(args.out_dir, "repaired.rann");

  std::vector<float> Z(Z_in, Z_in + n * (size_t)dim);
  std::cout << "Representation shape: (" << n << ", " << dim << ")\n";
  std::cout << "out_dir=" << (write_disk ? args.out_dir : "(memory-only)")
            << " patch_mode=" << args.patch_mode << "\n";

  int seed_k = args.k * args.seed_multiplier;
  hnswlib::L2Space space(dim);
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> alg;

  if (!args.load_index.empty()) {
    std::cout << "Loading HNSW index from: " << args.load_index << "\n";
    alg.reset(new hnswlib::HierarchicalNSW<float>(&space, args.load_index, false, n, false));
    alg->setEf((size_t)args.ef_query);
  } else {
    std::cout << "Building HNSW...\n";
    alg.reset(new hnswlib::HierarchicalNSW<float>(&space, n, (size_t)args.M, (size_t)args.ef_construction));
    alg->setEf((size_t)args.ef_query);
    for (size_t i = 0; i < n; ++i) {
      alg->addPoint(Z.data() + i * (size_t)dim, (hnswlib::labeltype)i);
    }
  }

  if (write_disk && args.save_baseline) {
    alg->saveIndex(path_hnsw);
    std::cout << "Saved baseline HNSW: " << path_hnsw << "\n";
  }

  std::vector<int32_t> seed_ids(n * (size_t)seed_k);
  std::vector<float> seed_dists(n * (size_t)seed_k);
  std::vector<int32_t> local_ids(n * (size_t)args.local_k);
  std::vector<float> local_dists(n * (size_t)args.local_k);

  std::cout << "Querying seed/local...\n";
  for (size_t i = 0; i < n; ++i) {
    knn_fill_row(
        alg.get(), Z.data(), dim, n, i, seed_k + 1, seed_k,
        seed_ids.data() + i * (size_t)seed_k,
        seed_dists.data() + i * (size_t)seed_k);
    knn_fill_row(
        alg.get(), Z.data(), dim, n, i, args.local_k + 1, args.local_k,
        local_ids.data() + i * (size_t)args.local_k,
        local_dists.data() + i * (size_t)args.local_k);
  }

  std::cout << "Detecting weak nodes...\n";
  std::vector<uint8_t> weak_mask;
  std::vector<float> weak_score;
  weak_fit_predict(seed_ids, seed_dists, n, seed_k, args.k, args.weak_q, weak_mask, weak_score);
  size_t wcount = 0;
  for (uint8_t x : weak_mask) wcount += x;
  std::cout << "Weak nodes: " << wcount << " / " << n << "\n";

  std::vector<std::vector<int32_t>> local_adj(n);
  for (size_t v = 0; v < n; ++v) {
    local_adj[v].resize((size_t)args.local_k);
    for (int t = 0; t < args.local_k; ++t) {
      local_adj[v][(size_t)t] = local_ids[v * (size_t)args.local_k + (size_t)t];
    }
  }

  std::cout << "Running local connectivity refinement...\n";
  std::vector<int32_t> final_ids;
  std::vector<float> final_dists;
  refine_all(
      Z, n, dim, seed_ids, seed_dists, seed_k, local_adj, weak_mask, weak_score,
      args.k, args.hops, args.budget, args.lambda_base, args.lambda_gain,
      final_ids, final_dists);

  std::cout << "Running biology-aware (SNN) rerank...\n";
  std::vector<int32_t> bio_ids;
  std::vector<float> bio_dists;
  bio_aware_rerank(
      Z, n, dim, seed_ids, seed_k, final_ids, final_dists, args.k, args.snn_weight,
      args.rerank_only_weak, weak_mask, bio_ids, bio_dists);

  if (write_disk) {
    cnpy::npy_save(path_neighbors, bio_ids.data(), {n, (size_t)args.k});
    cnpy::npy_save(path_distances, bio_dists.data(), {n, (size_t)args.k});
    cnpy::npy_save(path_weak_mask, weak_mask.data(), {n});
    cnpy::npy_save(path_weak_score, weak_score.data(), {n});
    std::cout << "Saved neighbors/weak artifacts under " << args.out_dir << "\n";
  }

  std::string patched_path;
  if (args.save_patched) {
    const bool merge_degree = (args.patch_mode == "tail");
    size_t k_patch = std::min((size_t)args.k, alg->maxM0_);
    if ((size_t)args.k > alg->maxM0_) {
      std::cout << "Note: k=" << args.k << " > maxM0=" << alg->maxM0_
                << "; patching uses first " << k_patch << " bio neighbors\n";
    }
    std::cout << "Patching L0 (weak-only, bidir+evict"
              << (merge_degree ? ", merge old L0" : "") << ")...\n";

    std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>> patches;
    patches.reserve(wcount);
    for (size_t i = 0; i < n; ++i) {
      if (weak_mask[i] == 0) continue;
      std::vector<hnswlib::tableint> bio_row;
      bio_row.reserve(k_patch);
      for (size_t t = 0; t < k_patch; ++t) {
        int32_t v = bio_ids[i * (size_t)args.k + t];
        if (v < 0) continue;
        if ((size_t)v >= n) continue;
        if ((hnswlib::tableint)v == (hnswlib::tableint)i) continue;
        bio_row.push_back((hnswlib::tableint)v);
      }
      std::vector<hnswlib::tableint> row = bio_row;
      if (merge_degree) {
        std::vector<hnswlib::tableint> old;
        hnswlib::linklistsizeint* ll = alg->get_linklist0((hnswlib::tableint)i);
        unsigned short sz = alg->getListCount(ll);
        hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
        old.reserve(sz);
        for (unsigned short t = 0; t < sz; ++t) old.push_back(data[t]);
        row = annsearch::merge_neighbors_cap(bio_row, old, alg->maxM0_, (hnswlib::tableint)i);
      }
      annsearch::replace_level0_out_neighbors(alg.get(), (hnswlib::tableint)i, row);
      patches.push_back({(hnswlib::tableint)i, std::move(row)});
    }
    annsearch::bidirectional_patch_evict(alg.get(), patches);
    if (write_disk) {
      alg->saveIndex(path_patched);
      patched_path = path_patched;
      std::cout << "Saved patched HNSW: " << path_patched << "\n";
    }
  }

  if (write_disk && args.save_rann) {
    annsearch::save_repaired_graph_index(path_rann, Z, bio_ids, n, dim, args.k);
    std::cout << "Saved ANRG: " << path_rann << "\n";
  }

  if (write_disk && args.save_npz) {
    std::ostringstream meta;
    meta << "{\"k\":" << args.k
         << ",\"seed_multiplier\":" << args.seed_multiplier
         << ",\"local_k\":" << args.local_k << ",\"snn_weight\":" << args.snn_weight
         << ",\"rerank_only_weak\":" << (args.rerank_only_weak ? "true" : "false")
         << ",\"patch_mode\":\"" << args.patch_mode << "\""
         << ",\"note\":\"final_repaired_knn_graph_not_hnsw_index_cpp\",\"source\":\"pipeline_bio_cpp\"}";
    std::vector<int64_t> indptr;
    std::vector<int32_t> indices;
    std::vector<float> adj_data;
    build_csr(bio_ids, bio_dists, n, args.k, indptr, indices, adj_data);
    save_npz_final(
        path_npz, bio_ids, bio_dists, weak_mask, weak_score, n, args.k, dim,
        indptr, indices, adj_data, meta.str());
    std::cout << "Saved final_index.npz: " << path_npz << "\n";
  }

  PipelineResult out;
  out.neighbors = std::move(bio_ids);
  out.distances = std::move(bio_dists);
  out.weak_mask = std::move(weak_mask);
  out.weak_score = std::move(weak_score);
  out.n = n;
  out.dim = dim;
  out.k = args.k;
  if (write_disk && args.save_baseline) out.baseline_index_path = path_hnsw;
  if (write_disk && args.save_patched) out.patched_index_path = patched_path;
  return out;
}

}  // namespace api
}  // namespace annsearch
