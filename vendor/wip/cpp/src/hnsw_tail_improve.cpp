/**
 * Tail-aware HNSW level-0 improvement for long-tail single-cell ANN.
 *
 * On weak/tail nodes:
 *  1) Replace L0 with bio neighbors, pad/merge up to maxM0 (bio + original L0 + HNSW pad).
 *  2) Bidirectional reverse edges with distance-based eviction.
 *  3) Incoming boost: force preferred neighbors to point back to the tail node.
 *
 * Example:
 *   ./hnsw_tail_improve \
 *     --in base.index --out tail.index --z_npy Z.npy \
 *     --neighbors bio_neighbors.npy --weak_mask weak_mask.npy \
 *     --incoming_top 16 --pad_ef 200
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_set>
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
  std::string weak_score_npy;
  float weak_score_q = -1.f;
  int incoming_top = 16;
  int pad_ef = 200;
  bool all_nodes = false;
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
    } else if (s == "--weak_score") {
      const char* v = need();
      if (!v) return false;
      a.weak_score_npy = v;
    } else if (s == "--weak_score_q") {
      const char* v = need();
      if (!v) return false;
      a.weak_score_q = std::strtof(v, nullptr);
    } else if (s == "--incoming_top") {
      const char* v = need();
      if (!v) return false;
      a.incoming_top = std::atoi(v);
    } else if (s == "--pad_ef") {
      const char* v = need();
      if (!v) return false;
      a.pad_ef = std::atoi(v);
    } else if (s == "--all_nodes") {
      a.all_nodes = true;
    } else {
      std::cerr << "Unknown arg: " << s << "\n";
      return false;
    }
  }
  return true;
}

void print_help() {
  std::cout
      << "hnsw_tail_improve — long-tail aware HNSW L0 patch\n"
      << "  --in/--out/--z_npy/--neighbors/--weak_mask\n"
      << "  [--weak_score PATH --weak_score_q 0.8]\n"
      << "  [--incoming_top 16] [--pad_ef 200] [--all_nodes]\n";
}

float quantile_linear(std::vector<float> w, float q) {
  if (w.empty()) return 0.f;
  std::sort(w.begin(), w.end());
  size_t n = w.size();
  if (n == 1) return w[0];
  float pos = q * float(n - 1);
  size_t lo = (size_t)std::floor(pos);
  size_t hi = (size_t)std::ceil(pos);
  if (lo >= n) lo = n - 1;
  if (hi >= n) hi = n - 1;
  if (lo == hi) return w[lo];
  float frac = pos - float(lo);
  return w[lo] + (w[hi] - w[lo]) * frac;
}

template <typename dist_t>
std::vector<hnswlib::tableint> read_level0(
    hnswlib::HierarchicalNSW<dist_t>* alg, hnswlib::tableint id) {
  std::vector<hnswlib::tableint> out;
  hnswlib::linklistsizeint* ll = alg->get_linklist0(id);
  unsigned short sz = alg->getListCount(ll);
  hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
  out.reserve(sz);
  for (unsigned short t = 0; t < sz; ++t) out.push_back(data[t]);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (argc < 2 || !parse_args(argc, argv, args)) {
    print_help();
    return 1;
  }
  if (args.in_path.empty() || args.out_path.empty() || args.z_npy.empty() || args.neighbors_npy.empty()) {
    print_help();
    return 1;
  }
  if (!args.all_nodes && args.weak_mask_npy.empty() && args.weak_score_npy.empty()) {
    std::cerr << "Need --weak_mask and/or --weak_score, or --all_nodes\n";
    return 1;
  }

  try {
    cnpy::NpyArray zn = cnpy::npy_load(args.z_npy);
    if (zn.shape.size() != 2 || zn.word_size != sizeof(float)) {
      throw std::runtime_error("z_npy must be float32 2D");
    }
    size_t n = zn.shape[0];
    int dim = (int)zn.shape[1];
    const float* Z = zn.data<float>();

    cnpy::NpyArray nn = cnpy::npy_load(args.neighbors_npy);
    if (nn.shape.size() != 2 || nn.word_size != sizeof(int32_t)) {
      throw std::runtime_error("neighbors must be int32 2D");
    }
    if (nn.shape[0] != n) throw std::runtime_error("neighbors rows != n");
    size_t k = nn.shape[1];
    const int32_t* nb = nn.data<int32_t>();

    std::vector<uint8_t> is_tail(n, 0);
    if (args.all_nodes) {
      std::fill(is_tail.begin(), is_tail.end(), 1);
    }
    if (!args.weak_mask_npy.empty()) {
      cnpy::NpyArray wm = cnpy::npy_load(args.weak_mask_npy);
      if (wm.shape.size() != 1 || wm.shape[0] != n) throw std::runtime_error("weak_mask shape");
      if (wm.word_size == 1) {
        const uint8_t* p = wm.data<uint8_t>();
        for (size_t i = 0; i < n; ++i) is_tail[i] = is_tail[i] || (p[i] != 0);
      } else if (wm.word_size == 4) {
        const int32_t* p = wm.data<int32_t>();
        for (size_t i = 0; i < n; ++i) is_tail[i] = is_tail[i] || (p[i] != 0);
      } else {
        throw std::runtime_error("weak_mask dtype unsupported");
      }
    }
    if (!args.weak_score_npy.empty() && args.weak_score_q >= 0.f) {
      cnpy::NpyArray ws = cnpy::npy_load(args.weak_score_npy);
      if (ws.shape.size() != 1 || ws.shape[0] != n || ws.word_size != sizeof(float)) {
        throw std::runtime_error("weak_score must be float32 [n]");
      }
      const float* p = ws.data<float>();
      std::vector<float> tmp(p, p + n);
      float thr = quantile_linear(tmp, args.weak_score_q);
      for (size_t i = 0; i < n; ++i) {
        if (p[i] >= thr) is_tail[i] = 1;
      }
      std::cout << "weak_score_q=" << args.weak_score_q << " thr=" << thr << "\n";
    }

    size_t n_tail = 0;
    for (auto x : is_tail) n_tail += x;
    std::cout << "Tail nodes to patch: " << n_tail << " / " << n << "\n";

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> alg(&space, args.in_path, false, n, false);
    alg.setEf((size_t)std::max(args.pad_ef, 50));

    size_t maxM0 = alg.maxM0_;
    std::cout << "maxM0=" << maxM0 << " bio_k=" << k << " incoming_top=" << args.incoming_top << "\n";

    std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>> patches;
    patches.reserve(n_tail);
    std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>> incoming_targets;
    incoming_targets.reserve(n_tail);

    for (size_t i = 0; i < n; ++i) {
      if (!is_tail[i]) continue;
      auto iid = (hnswlib::tableint)i;

      std::vector<hnswlib::tableint> bio;
      bio.reserve(k);
      for (size_t t = 0; t < k; ++t) {
        int32_t v = nb[i * k + t];
        if (v < 0 || (size_t)v >= n || (size_t)v == i) continue;
        bio.push_back((hnswlib::tableint)v);
      }

      // original L0 for bridging
      auto old_l0 = read_level0(&alg, iid);

      // pad candidates via HNSW query
      std::vector<hnswlib::tableint> pad;
      if (bio.size() + old_l0.size() < maxM0) {
        size_t want = maxM0 + 1;
        auto res = alg.searchKnnCloserFirst(Z + i * (size_t)dim, want, nullptr);
        pad.reserve(res.size());
        for (size_t t = 0; t < res.size(); ++t) {
          auto id = (hnswlib::tableint)res[t].second;
          if (id == iid) continue;
          pad.push_back(id);
        }
      }

      auto merged = annsearch::merge_neighbors_cap(bio, old_l0, maxM0, iid);
      merged = annsearch::merge_neighbors_cap(merged, pad, maxM0, iid);

      annsearch::replace_level0_out_neighbors(&alg, iid, merged);
      patches.push_back({iid, merged});

      // preferred incoming from bio top-r
      std::vector<hnswlib::tableint> preferred;
      size_t lim = std::min((size_t)args.incoming_top, bio.size());
      preferred.assign(bio.begin(), bio.begin() + lim);
      incoming_targets.push_back({iid, std::move(preferred)});

      if ((patches.size() % 2000) == 0) {
        std::cout << "patched " << patches.size() << "/" << n_tail << "\n";
      }
    }

    std::cout << "Bidirectional reverse with eviction...\n";
    annsearch::bidirectional_patch_evict(&alg, patches);
    std::cout << "Incoming boost...\n";
    size_t incoming_ok = annsearch::inbound_boost(&alg, incoming_targets, true);
    std::cout << "Incoming edges added/replaced: " << incoming_ok << "\n";

    alg.saveIndex(args.out_path);
    std::cout << "Wrote tail-improved index: " << args.out_path << "\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
