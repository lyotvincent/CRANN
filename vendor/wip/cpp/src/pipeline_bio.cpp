/**
 * CLI wrapper around annsearch::api::run_pipeline_bio.
 * See cpp/README.md / python package docs.
 */
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "cnpy.h"
#include "lib/pipeline_bio_api.hpp"

namespace {

void load_z_npy(const std::string& path, std::vector<float>& Z, size_t& n, size_t& d) {
  cnpy::NpyArray arr = cnpy::npy_load(path);
  if (arr.shape.size() != 2) throw std::runtime_error("Z npy must be 2D [n, dim]");
  if (arr.word_size != sizeof(float)) throw std::runtime_error("Z npy must be float32");
  n = arr.shape[0];
  d = arr.shape[1];
  Z.resize(n * d);
  std::memcpy(Z.data(), arr.data<float>(), n * d * sizeof(float));
}

void print_help() {
  std::cout
      << "pipeline_bio — tail-aware HNSW for single-cell ANN\n"
      << "\n"
      << "Required:\n"
      << "  --z_npy PATH           float32 embedding [n,d]\n"
      << "  --out_dir DIR          output directory (default: out_bio)\n"
      << "\n"
      << "Optional I/O:\n"
      << "  --load_index PATH      load existing HNSW instead of building\n"
      << "  --no_baseline          do not write out_dir/hnsw.index\n"
      << "  --no_patched           do not write out_dir/patched.index\n"
      << "  --save_npz           also write out_dir/final_index.npz\n"
      << "  --save_rann            also write out_dir/repaired.rann (ANRG)\n"
      << "  --patch_mode bidir|tail  L0 patch strategy (default: bidir)\n"
      << "\n"
      << "Main knobs:\n"
      << "  --k --M --ef_construction --ef_query --weak_q\n"
      << "\n"
      << "Advanced:\n"
      << "  --seed_multiplier --local_k --hops --budget\n"
      << "  --lambda_base --lambda_gain --snn_weight --rerank_only_weak\n";
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s == "-h" || s == "--help") {
      print_help();
      return 0;
    }
  }

  annsearch::api::PipelineConfig cfg;
  cfg.out_dir = "out_bio";
  std::string z_npy;

  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        return nullptr;
      }
      return argv[++i];
    };
    if (s == "--z_npy") {
      const char* v = need("--z_npy");
      if (!v) return 1;
      z_npy = v;
    } else if (s == "--out_dir") {
      const char* v = need("--out_dir");
      if (!v) return 1;
      cfg.out_dir = v;
    } else if (s == "--load_index") {
      const char* v = need("--load_index");
      if (!v) return 1;
      cfg.load_index = v;
    } else if (s == "--no_baseline") {
      cfg.save_baseline = false;
    } else if (s == "--no_patched") {
      cfg.save_patched = false;
    } else if (s == "--save_npz") {
      cfg.save_npz = true;
    } else if (s == "--save_rann") {
      cfg.save_rann = true;
    } else if (s == "--patch_mode") {
      const char* v = need("--patch_mode");
      if (!v) return 1;
      cfg.patch_mode = v;
    } else if (s == "--k") {
      cfg.k = std::atoi(need("--k"));
    } else if (s == "--M") {
      cfg.M = std::atoi(need("--M"));
    } else if (s == "--ef_construction") {
      cfg.ef_construction = std::atoi(need("--ef_construction"));
    } else if (s == "--ef_query") {
      cfg.ef_query = std::atoi(need("--ef_query"));
    } else if (s == "--weak_q") {
      cfg.weak_q = std::strtof(need("--weak_q"), nullptr);
    } else if (s == "--seed_multiplier") {
      cfg.seed_multiplier = std::atoi(need("--seed_multiplier"));
    } else if (s == "--local_k") {
      cfg.local_k = std::atoi(need("--local_k"));
    } else if (s == "--hops") {
      cfg.hops = std::atoi(need("--hops"));
    } else if (s == "--budget") {
      cfg.budget = std::atoi(need("--budget"));
    } else if (s == "--lambda_base") {
      cfg.lambda_base = std::strtof(need("--lambda_base"), nullptr);
    } else if (s == "--lambda_gain") {
      cfg.lambda_gain = std::strtof(need("--lambda_gain"), nullptr);
    } else if (s == "--snn_weight") {
      cfg.snn_weight = std::strtof(need("--snn_weight"), nullptr);
    } else if (s == "--rerank_only_weak") {
      cfg.rerank_only_weak = true;
    } else {
      std::cerr << "Unknown arg: " << s << "\n";
      print_help();
      return 1;
    }
  }

  if (z_npy.empty()) {
    std::cerr << "Error: --z_npy is required\n";
    print_help();
    return 1;
  }

  try {
    std::vector<float> Z;
    size_t n = 0, d = 0;
    load_z_npy(z_npy, Z, n, d);
    annsearch::api::run_pipeline_bio(Z.data(), n, (int)d, cfg);
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
