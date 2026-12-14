/**
 * 将 bio 修复后的 kNN 图保存为可查询的自定义索引（非 hnswlib HNSW 格式）。
 *
 * 文件格式 (little-endian):
 *   魔数 "ANRG" (4)
 *   version u32 = 1
 *   n u64, dim u32, k u32
 *   Z: n*dim float32
 *   neighbors: n*k int32 (-1 表示无邻居)
 *
 * 查询：在修复图上做 beam 搜索（候选规模 ~ ef），用于与 HNSW 的 ef 概念类比。
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace annsearch {

inline void write_u32(std::ostream& o, uint32_t v) { o.write(reinterpret_cast<const char*>(&v), 4); }
inline void write_u64(std::ostream& o, uint64_t v) { o.write(reinterpret_cast<const char*>(&v), 8); }

inline void read_u32(std::istream& i, uint32_t& v) { i.read(reinterpret_cast<char*>(&v), 4); }
inline void read_u64(std::istream& i, uint64_t& v) { i.read(reinterpret_cast<char*>(&v), 8); }

inline void save_repaired_graph_index(
    const std::string& path,
    const std::vector<float>& Z,
    const std::vector<int32_t>& neighbors,
    size_t n,
    int dim,
    int k) {
  if (neighbors.size() != n * (size_t)k) {
    throw std::runtime_error("save_repaired_graph_index: neighbors size mismatch");
  }
  if (Z.size() != n * (size_t)dim) {
    throw std::runtime_error("save_repaired_graph_index: Z size mismatch");
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot open for write: " + path);
  }
  const char magic[5] = "ANRG";
  out.write(magic, 4);
  write_u32(out, 1u);
  write_u64(out, (uint64_t)n);
  write_u32(out, (uint32_t)dim);
  write_u32(out, (uint32_t)k);
  out.write(reinterpret_cast<const char*>(Z.data()), Z.size() * sizeof(float));
  out.write(reinterpret_cast<const char*>(neighbors.data()), neighbors.size() * sizeof(int32_t));
  if (!out.good()) {
    throw std::runtime_error("write failed: " + path);
  }
}

class RepairedGraphIndex {
 public:
  size_t n_{0};
  int dim_{0};
  int k_{0};
  std::vector<float> Z_;
  std::vector<int32_t> neighbors_;

  void load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("cannot open: " + path);
    }
    char magic[4];
    in.read(magic, 4);
    if (std::strncmp(magic, "ANRG", 4) != 0) {
      throw std::runtime_error("bad magic (expected ANRG): " + path);
    }
    uint32_t ver = 0;
    read_u32(in, ver);
    if (ver != 1) {
      throw std::runtime_error("unsupported version");
    }
    uint64_t n64 = 0;
    read_u64(in, n64);
    uint32_t du = 0, ku = 0;
    read_u32(in, du);
    read_u32(in, ku);
    n_ = (size_t)n64;
    dim_ = (int)du;
    k_ = (int)ku;
    Z_.resize(n_ * (size_t)dim_);
    neighbors_.resize(n_ * (size_t)k_);
    in.read(reinterpret_cast<char*>(Z_.data()), Z_.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(neighbors_.data()), neighbors_.size() * sizeof(int32_t));
    if (!in.good()) {
      throw std::runtime_error("read failed: " + path);
    }
  }

  /** L2 平方距离 */
  float dist2_to_id(const float* query, int32_t id) const {
    const float* p = Z_.data() + (size_t)id * (size_t)dim_;
    float s = 0.f;
    for (int c = 0; c < dim_; ++c) {
      float t = p[c] - query[c];
      s += t * t;
    }
    return s;
  }

  /**
   * 在修复图上做 beam 搜索：每轮保留距离 q 最近的至多 ef 个节点并扩展其出边。
   * @param ef 候选列表规模（与 HNSW 的 ef 类比，非同一实现）
   * @param max_hops 最大轮数（防止死循环）
   */
  std::vector<std::pair<float, int32_t>> search_knn(
      const float* query,
      int k_query,
      int ef,
      int max_hops = 200) const {
    if (ef < k_query) ef = k_query;
    const size_t n = n_;
    std::vector<int32_t> beam;
    int n0 = (int)std::min((size_t)ef, n);
    for (int i = 0; i < n0; ++i) beam.push_back((int32_t)i);

    for (int hop = 0; hop < max_hops; ++hop) {
      std::vector<std::pair<float, int32_t>> pool;
      std::unordered_map<int32_t, float> best_dist;
      for (int32_t u : beam) {
        if (u < 0 || (size_t)u >= n) continue;
        float du = dist2_to_id(query, u);
        auto it = best_dist.find(u);
        if (it == best_dist.end() || du < it->second) best_dist[u] = du;
        for (int t = 0; t < k_; ++t) {
          int32_t v = neighbors_[(size_t)u * (size_t)k_ + (size_t)t];
          if (v < 0 || (size_t)v >= n) continue;
          float dv = dist2_to_id(query, v);
          it = best_dist.find(v);
          if (it == best_dist.end() || dv < it->second) best_dist[v] = dv;
        }
      }
      for (const auto& kv : best_dist) {
        pool.push_back({kv.second, kv.first});
      }
      std::sort(pool.begin(), pool.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

      std::vector<int32_t> new_beam;
      for (size_t i = 0; i < pool.size() && (int)new_beam.size() < ef; ++i) {
        new_beam.push_back(pool[i].second);
      }
      if (new_beam == beam) {
        break;
      }
      beam = std::move(new_beam);
    }

    std::unordered_map<int32_t, float> final_best;
    for (int32_t u : beam) {
      if (u < 0 || (size_t)u >= n) continue;
      float d = dist2_to_id(query, u);
      auto it = final_best.find(u);
      if (it == final_best.end() || d < it->second) final_best[u] = d;
      for (int t = 0; t < k_; ++t) {
        int32_t v = neighbors_[(size_t)u * (size_t)k_ + (size_t)t];
        if (v < 0 || (size_t)v >= n) continue;
        float dv = dist2_to_id(query, v);
        it = final_best.find(v);
        if (it == final_best.end() || dv < it->second) final_best[v] = dv;
      }
    }
    std::vector<std::pair<float, int32_t>> all;
    all.reserve(final_best.size());
    for (const auto& kv : final_best) {
      all.push_back({kv.second, kv.first});
    }
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if ((int)all.size() > k_query) {
      all.resize((size_t)k_query);
    }
    return all;
  }
};

}  // namespace annsearch
