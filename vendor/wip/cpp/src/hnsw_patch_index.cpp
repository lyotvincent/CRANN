/**
 * Offline L0 patch for a built HNSW index (recommended: weak-only + bidir + evict).
 *
 *   ./hnsw_patch_index \
 *     --in hnsw.index --out patched.index --z_npy Z.npy \
 *     --neighbors neighbors.npy --weak_mask weak_mask.npy \
 *     [--mode bidir|tail]
 */
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "cnpy.h"
#include "hnsw_graph_patch.hpp"
#include "hnswlib/hnswlib.h"

namespace {

struct Args {
  std::string in_path;
  std::string out_path;
  std::string z_npy;
  std::string neighbors_npy;
  std::string weak_mask_npy;
  std::string mode = "bidir";  // bidir | tail
};

bool parse_args(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto need = [&]() -> const char* {
      if (i + 1 >= argc) return nullptr;
      return argv[++i];
    };
    if (s == "--in") {
      const char* v = need();
      if (!v) return false;
      a.in_path = v;
    } else if (s == "--out") {
      const char* v = need();
      if (!v) return false;
      a.out_path = v;
    } else if (s == "--z_npy") {
      const char* v = need();
      if (!v) return false;
      a.z_npy = v;
    } else if (s == "--neighbors") {
      const char* v = need();
      if (!v) return false;
      a.neighbors_npy = v;
    } else if (s == "--weak_mask") {
      const char* v = need();
      if (!v) return false;
      a.weak_mask_npy = v;
    } else if (s == "--mode") {
      const char* v = need();
      if (!v) return false;
      a.mode = v;
      if (a.mode != "bidir" && a.mode != "tail") {
        std::cerr << "--mode must be bidir or tail\n";
        return false;
      }
    } else if (s == "-h" || s == "--help") {
      return false;
    } else {
      std::cerr << "Unknown arg: " << s << "\n";
      return false;
    }
  }
  return true;
}

void print_help() {
  std::cout
      << "hnsw_patch_index — patch HNSW level-0 for long-tail / weak nodes\n"
      << "\n"
      << "Required:\n"
      << "  --in PATH           baseline hnswlib .index\n"
      << "  --out PATH          output patched .index\n"
      << "  --z_npy PATH        float32 [n,d] (for loadIndex dim/n)\n"
      << "  --neighbors PATH    int32 [n,k] bio neighbors\n"
      << "  --weak_mask PATH    uint8/bool [n] weak-node mask\n"
      << "\n"
      << "Optional:\n"
      << "  --mode bidir|tail   default bidir\n"
      << "      bidir: weak-only out-edges + reverse with distance eviction\n"
      << "      tail:  bidir + merge original L0 into out-edges\n";
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (argc < 2 || !parse_args(argc, argv, args)) {
    print_help();
    return 1;
  }
  if (args.in_path.empty() || args.out_path.empty() || args.z_npy.empty() ||
      args.neighbors_npy.empty() || args.weak_mask_npy.empty()) {
    print_help();
    return 1;
  }

  try {
    cnpy::NpyArray zn = cnpy::npy_load(args.z_npy);
    if (zn.shape.size() != 2 || zn.word_size != sizeof(float)) {
      throw std::runtime_error("z_npy must be float32 2D");
    }
    size_t n = zn.shape[0];
    int dim = (int)zn.shape[1];

    cnpy::NpyArray nn = cnpy::npy_load(args.neighbors_npy);
    if (nn.shape.size() != 2 || nn.word_size != sizeof(int32_t)) {
      throw std::runtime_error("neighbors must be int32 2D");
    }
    if (nn.shape[0] != n) throw std::runtime_error("neighbors rows != n");
    size_t k = nn.shape[1];
    const int32_t* nb = nn.data<int32_t>();

    cnpy::NpyArray wm = cnpy::npy_load(args.weak_mask_npy);
    if (wm.shape.size() != 1 || wm.shape[0] != n) {
      throw std::runtime_error("weak_mask must be shape [n]");
    }
    std::vector<uint8_t> weak(n, 0);
    if (wm.word_size == 1) {
      std::memcpy(weak.data(), wm.data<uint8_t>(), n);
    } else if (wm.word_size == 4) {
      auto* p = wm.data<int32_t>();
      for (size_t i = 0; i < n; ++i) weak[i] = p[i] ? 1 : 0;
    } else if (wm.word_size == 8) {
      auto* p = wm.data<int64_t>();
      for (size_t i = 0; i < n; ++i) weak[i] = p[i] ? 1 : 0;
    } else {
      throw std::runtime_error("unsupported weak_mask dtype");
    }

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> alg(&space, args.in_path, false, n, false);
    size_t k_use = std::min(k, alg.maxM0_);
    const bool merge = (args.mode == "tail");
    std::cout << "mode=" << args.mode << " maxM0=" << alg.maxM0_ << " k_use=" << k_use << "\n";

    std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>> patches;
    size_t n_weak = 0;
    for (size_t i = 0; i < n; ++i) {
      if (!weak[i]) continue;
      ++n_weak;
      std::vector<hnswlib::tableint> bio_row;
      bio_row.reserve(k_use);
      for (size_t t = 0; t < k_use; ++t) {
        int32_t v = nb[i * k + t];
        if (v < 0 || (size_t)v >= n || (size_t)v == i) continue;
        bio_row.push_back((hnswlib::tableint)v);
      }
      std::vector<hnswlib::tableint> row = bio_row;
      if (merge) {
        std::vector<hnswlib::tableint> old;
        hnswlib::linklistsizeint* ll = alg.get_linklist0((hnswlib::tableint)i);
        unsigned short sz = alg.getListCount(ll);
        hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
        for (unsigned short t = 0; t < sz; ++t) old.push_back(data[t]);
        row = annsearch::merge_neighbors_cap(bio_row, old, alg.maxM0_, (hnswlib::tableint)i);
      }
      annsearch::replace_level0_out_neighbors(&alg, (hnswlib::tableint)i, row);
      patches.push_back({(hnswlib::tableint)i, std::move(row)});
    }
    annsearch::bidirectional_patch_evict(&alg, patches);
    alg.saveIndex(args.out_path);
    std::cout << "Patched weak nodes: " << n_weak << " / " << n << "\n";
    std::cout << "Wrote: " << args.out_path << "\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
