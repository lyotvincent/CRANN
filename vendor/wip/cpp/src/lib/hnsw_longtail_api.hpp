/**
 * Stable C++ API for Python bindings (Index / L0 patch / multi-entry query).
 * Keeps CLI tools and pybind11 on the same code path.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "multi_entry/hnsw_multi_entry.hpp"

namespace annsearch {
namespace api {

struct HardConfigParams {
  std::string policy = "always";       // always | never | adaptive
  std::string hard_signal = "combo";   // margin | density | probe | combo
  float hard_margin = 2.5f;
  float hard_dk_thresh = -1.f;
  float hard_quantile = -1.f;  // if (0,1] and density unset → calibrate
  float hard_jaccard = 0.85f;
  int probe_landmarks = 1;
};

struct MultiEntryResult {
  std::vector<int32_t> neighbors;   // [nq, k]
  std::vector<float> distances;     // [nq, k]
  std::vector<uint8_t> hard_mask;   // [nq]
  std::vector<float> hard_score;    // [nq]
  std::vector<int32_t> single_neighbors;   // optional [nq, k]
  std::vector<float> single_distances;     // optional [nq, k]
  size_t nq = 0;
  int k = 0;
  float density_thresh_used = -1.f;
  size_t n_hard = 0;
  size_t n_multi = 0;
};

/** Owns L2Space + HierarchicalNSW; safe to keep across Python calls. */
class Index {
 public:
  Index() = default;
  Index(Index&&) noexcept = default;
  Index& operator=(Index&&) noexcept = default;
  Index(const Index&) = delete;
  Index& operator=(const Index&) = delete;

  static Index build(
      const float* Z,
      size_t n,
      int dim,
      int M = 48,
      int ef_construction = 500,
      int ef = 200);

  static Index load(const std::string& path, int dim, size_t max_elements);

  void save(const std::string& path) const;
  void set_ef(size_t ef);
  size_t ef() const;
  int dim() const { return dim_; }
  size_t size() const;
  size_t max_m0() const;

  hnswlib::HierarchicalNSW<float>* raw() { return alg_.get(); }
  const hnswlib::HierarchicalNSW<float>* raw() const { return alg_.get(); }

  /** Batch L2 knn; queries [nq, dim], returns ids/dists [nq, k] (may include self). */
  void search_knn(
      const float* queries,
      size_t nq,
      int k,
      std::vector<int32_t>& ids,
      std::vector<float>& dists) const;

 private:
  int dim_ = 0;
  std::unique_ptr<hnswlib::L2Space> space_;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> alg_;
};

/**
 * In-place L0 patch (weak nodes). neighbors [n,k] int32, weak_mask [n] uint8.
 * mode: "bidir" | "tail"
 */
void patch_l0(
    Index& index,
    const int32_t* neighbors,
    size_t n,
    size_t k,
    const uint8_t* weak_mask,
    const std::string& mode = "bidir");

/**
 * Batch multi-entry search.
 * - If query_vectors != nullptr: shape [nq, dim], self_id = -1 per query.
 * - Else query_ids [nq] indexes into data Z [n, dim]; self excluded when packing.
 */
MultiEntryResult multi_entry_search(
    Index& index,
    const float* Z,
    size_t n,
    int dim,
    const int32_t* landmarks,
    size_t n_landmarks,
    const int32_t* query_ids,
    size_t nq,
    const float* query_vectors,  // optional; if set, ignores query_ids rows as vectors
    int k,
    int ef,
    int ef_landmark,
    int select_per_query,
    const HardConfigParams& hard,
    bool also_single,
    int threads);

annsearch::multi_entry::HardConfig make_hard_config(const HardConfigParams& p);

}  // namespace api
}  // namespace annsearch
