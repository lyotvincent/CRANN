/**
 * In-memory / file-backed bio pipeline (build + weak refine + L0 patch).
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace annsearch {
namespace api {

struct PipelineConfig {
  std::string out_dir;           // if non-empty, write artifacts
  std::string load_index;        // optional existing HNSW
  bool save_baseline = true;
  bool save_patched = true;
  bool save_npz = false;
  bool save_rann = false;
  std::string patch_mode = "bidir";  // bidir | tail

  int k = 50;
  int M = 48;
  int ef_construction = 500;
  int ef_query = 400;
  float weak_q = 0.8f;

  int seed_multiplier = 8;
  int local_k = 64;
  int hops = 2;
  int budget = 1500;
  float lambda_base = 1.1f;
  float lambda_gain = 0.2f;
  float snn_weight = 0.15f;
  bool rerank_only_weak = false;
};

struct PipelineResult {
  std::vector<int32_t> neighbors;    // [n, k]
  std::vector<float> distances;      // [n, k]
  std::vector<uint8_t> weak_mask;    // [n]
  std::vector<float> weak_score;     // [n]
  size_t n = 0;
  int dim = 0;
  int k = 0;
  std::string baseline_index_path;
  std::string patched_index_path;
};

PipelineResult run_pipeline_bio(
    const float* Z,
    size_t n,
    int dim,
    const PipelineConfig& cfg);

}  // namespace api
}  // namespace annsearch
