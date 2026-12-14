/**
 * Batch multi-entry HNSW queries (does NOT modify the index).
 *
 * QPS-oriented flags:
 *   --no_single          skip duplicate single-entry search
 *   --threads N          parallelize over queries
 *   --ef_landmark E      smaller ef for landmark beams (0=same as --ef)
 *   --warmup R           warmup rounds before timed run
 *   --repeats R          timed repeats (QPS = nq*repeats/sec)
 *
 * Adaptive lazy landmarks: density/margin hard-check first; select landmarks
 * only when multi-entry is needed (or for probe).
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "cnpy.h"
#include "hnswlib/hnswlib.h"
#include "multi_entry/hnsw_multi_entry.hpp"

namespace {

struct Args {
  std::string index_path;
  std::string z_npy;
  std::string landmarks_npy;
  std::string queries_npy;
  std::string out_prefix = "multi_entry";
  int k = 15;
  int ef = 16;
  int ef_landmark = 0;  // 0 = same as ef
  int select_per_query = 8;
  bool also_single = true;
  int threads = 1;
  int warmup = 0;
  int repeats = 1;

  std::string policy = "always";
  std::string hard_signal = "combo";
  float hard_margin = 2.5f;
  float hard_dk_thresh = -1.f;
  float hard_quantile = -1.f;
  float hard_jaccard = 0.85f;
  int probe_landmarks = 1;
};

bool parse_args(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto need = [&]() -> const char* {
      if (i + 1 >= argc) return nullptr;
      return argv[++i];
    };
    if (s == "--index") {
      const char* v = need();
      if (!v) return false;
      a.index_path = v;
    } else if (s == "--z_npy") {
      const char* v = need();
      if (!v) return false;
      a.z_npy = v;
    } else if (s == "--landmarks") {
      const char* v = need();
      if (!v) return false;
      a.landmarks_npy = v;
    } else if (s == "--queries") {
      const char* v = need();
      if (!v) return false;
      a.queries_npy = v;
    } else if (s == "--out_prefix") {
      const char* v = need();
      if (!v) return false;
      a.out_prefix = v;
    } else if (s == "--k") {
      a.k = std::atoi(need());
    } else if (s == "--ef") {
      a.ef = std::atoi(need());
    } else if (s == "--ef_landmark") {
      a.ef_landmark = std::atoi(need());
    } else if (s == "--select_per_query") {
      a.select_per_query = std::atoi(need());
    } else if (s == "--no_single") {
      a.also_single = false;
    } else if (s == "--threads") {
      a.threads = std::max(1, std::atoi(need()));
    } else if (s == "--warmup") {
      a.warmup = std::max(0, std::atoi(need()));
    } else if (s == "--repeats") {
      a.repeats = std::max(1, std::atoi(need()));
    } else if (s == "--policy") {
      const char* v = need();
      if (!v) return false;
      a.policy = v;
    } else if (s == "--hard_signal") {
      const char* v = need();
      if (!v) return false;
      a.hard_signal = v;
    } else if (s == "--hard_margin") {
      a.hard_margin = std::atof(need());
    } else if (s == "--hard_dk_thresh") {
      a.hard_dk_thresh = std::atof(need());
    } else if (s == "--hard_quantile") {
      a.hard_quantile = std::atof(need());
    } else if (s == "--hard_jaccard") {
      a.hard_jaccard = std::atof(need());
    } else if (s == "--probe_landmarks") {
      a.probe_landmarks = std::atoi(need());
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
      << "hnsw_multi_entry_query — query-time multi-entry (no graph mutation)\n"
      << "\n"
      << "  --policy always|never|adaptive\n"
      << "  --hard_signal margin|density|probe|combo\n"
      << "  --select_per_query M / --ef_landmark E\n"
      << "  --threads N --warmup R --repeats R --no_single\n"
      << "  writes QPS line: qps=<...> ms_per_query=<...>\n";
}

annsearch::multi_entry::HardConfig::Policy parse_policy(const std::string& s) {
  using P = annsearch::multi_entry::HardConfig::Policy;
  if (s == "always") return P::Always;
  if (s == "never") return P::Never;
  if (s == "adaptive") return P::Adaptive;
  throw std::runtime_error("unknown --policy");
}

annsearch::multi_entry::HardConfig::Signal parse_signal(const std::string& s) {
  using S = annsearch::multi_entry::HardConfig::Signal;
  if (s == "margin") return S::Margin;
  if (s == "density") return S::Density;
  if (s == "probe") return S::Probe;
  if (s == "combo") return S::Combo;
  throw std::runtime_error("unknown --hard_signal");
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
    if ((int32_t)src[t].id == self_row) continue;
    nb_out[w] = (int32_t)src[t].id;
    dist_out[w] = src[t].dist;
    ++w;
  }
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (argc < 2 || !parse_args(argc, argv, args)) {
    print_help();
    return 1;
  }
  if (args.index_path.empty() || args.z_npy.empty() || args.landmarks_npy.empty()) {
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
    const float* Z = zn.data<float>();

    cnpy::NpyArray lm = cnpy::npy_load(args.landmarks_npy);
    if (lm.shape.size() != 1) throw std::runtime_error("landmarks must be 1D");
    std::vector<hnswlib::tableint> landmarks;
    landmarks.reserve(lm.shape[0]);
    if (lm.word_size == 4) {
      auto* p = lm.data<int32_t>();
      for (size_t i = 0; i < lm.shape[0]; ++i) {
        if (p[i] >= 0 && (size_t)p[i] < n) landmarks.push_back((hnswlib::tableint)p[i]);
      }
    } else if (lm.word_size == 8) {
      auto* p = lm.data<int64_t>();
      for (size_t i = 0; i < lm.shape[0]; ++i) {
        if (p[i] >= 0 && (size_t)p[i] < n) landmarks.push_back((hnswlib::tableint)p[i]);
      }
    } else {
      throw std::runtime_error("landmarks dtype must be int32/int64");
    }

    std::vector<int32_t> queries;
    if (!args.queries_npy.empty()) {
      cnpy::NpyArray qn = cnpy::npy_load(args.queries_npy);
      if (qn.shape.size() != 1 || qn.word_size != sizeof(int32_t)) {
        throw std::runtime_error("queries must be int32 1D");
      }
      auto* p = qn.data<int32_t>();
      queries.assign(p, p + qn.shape[0]);
    } else {
      queries.resize(n);
      for (size_t i = 0; i < n; ++i) queries[i] = (int32_t)i;
    }
    size_t nq = queries.size();

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> alg(&space, args.index_path, false, n, false);
    alg.setEf((size_t)args.ef);

    annsearch::multi_entry::HardConfig hcfg;
    hcfg.policy = parse_policy(args.policy);
    hcfg.signal = parse_signal(args.hard_signal);
    hcfg.margin_thresh = args.hard_margin;
    hcfg.density_thresh = args.hard_dk_thresh;
    hcfg.probe_jaccard = args.hard_jaccard;
    hcfg.probe_landmarks = (size_t)std::max(0, args.probe_landmarks);

    if (hcfg.policy == annsearch::multi_entry::HardConfig::Policy::Adaptive &&
        args.hard_quantile > 0.f && args.hard_quantile <= 1.f &&
        hcfg.density_thresh < 0.f) {
      std::vector<float> dks;
      dks.reserve(nq);
      annsearch::multi_entry::HardConfig calib = hcfg;
      calib.policy = annsearch::multi_entry::HardConfig::Policy::Never;
      for (size_t qi = 0; qi < nq; ++qi) {
        int32_t row = queries[qi];
        if (row < 0 || (size_t)row >= n) continue;
        const float* qv = Z + (size_t)row * (size_t)dim;
        auto out = annsearch::multi_entry::search_adaptive(
            &alg, qv, (size_t)args.k + 1, (size_t)args.k, (size_t)args.ef, {}, calib, row);
        dks.push_back(out.dk);
      }
      hcfg.density_thresh = quantile_sorted(dks, args.hard_quantile);
      std::cout << "calibrated density_thresh=" << hcfg.density_thresh
                << " (quantile=" << args.hard_quantile << ")\n";
    }

    const size_t ef_lm = args.ef_landmark > 0 ? (size_t)args.ef_landmark : (size_t)args.ef;
    const size_t select_m =
        args.select_per_query <= 0 ? landmarks.size() : (size_t)args.select_per_query;

    std::cout << "n=" << n << " dim=" << dim << " landmarks=" << landmarks.size()
              << " queries=" << nq << " k=" << args.k << " ef=" << args.ef
              << " ef_landmark=" << ef_lm << " M=" << select_m
              << " policy=" << args.policy << " signal=" << args.hard_signal
              << " threads=" << args.threads << "\n";

    std::vector<int32_t> multi_nb(nq * (size_t)args.k, -1);
    std::vector<float> multi_dist(nq * (size_t)args.k, std::numeric_limits<float>::infinity());
    std::vector<uint8_t> hard_mask(nq, 0);
    std::vector<float> hard_score(nq, 0.f);
    std::vector<int32_t> single_nb;
    std::vector<float> single_dist;
    if (args.also_single) {
      single_nb.assign(nq * (size_t)args.k, -1);
      single_dist.assign(nq * (size_t)args.k, std::numeric_limits<float>::infinity());
    }

    auto run_once = [&](bool write_outputs, std::atomic<size_t>* hard_ctr,
                        std::atomic<size_t>* multi_ctr) {
      auto body = [&](size_t qi) {
        int32_t row = queries[qi];
        if (row < 0 || (size_t)row >= n) return;
        const float* qv = Z + (size_t)row * (size_t)dim;

        // Lazy landmarks: pass pool; search_adaptive selects only if needed.
        std::vector<hnswlib::tableint> empty;
        auto outcome = annsearch::multi_entry::search_adaptive(
            &alg, qv, (size_t)args.k + 1, (size_t)args.k, (size_t)args.ef, empty, hcfg, row,
            &landmarks, select_m, ef_lm);

        if (write_outputs) {
          pack_neighbors(
              outcome.neighbors, row, multi_nb.data() + qi * (size_t)args.k,
              multi_dist.data() + qi * (size_t)args.k, args.k);
          hard_mask[qi] = outcome.hard ? 1 : 0;
          hard_score[qi] = outcome.hard_score;
          if (args.also_single) {
            annsearch::multi_entry::HardConfig scfg = hcfg;
            scfg.policy = annsearch::multi_entry::HardConfig::Policy::Never;
            auto single = annsearch::multi_entry::search_adaptive(
                &alg, qv, (size_t)args.k + 1, (size_t)args.k, (size_t)args.ef, {}, scfg, row);
            pack_neighbors(
                single.neighbors, row, single_nb.data() + qi * (size_t)args.k,
                single_dist.data() + qi * (size_t)args.k, args.k);
          }
        }
        if (hard_ctr && outcome.hard) hard_ctr->fetch_add(1, std::memory_order_relaxed);
        if (multi_ctr && outcome.used_multi) multi_ctr->fetch_add(1, std::memory_order_relaxed);
      };

      if (args.threads <= 1) {
        for (size_t qi = 0; qi < nq; ++qi) body(qi);
      } else {
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        pool.reserve((size_t)args.threads);
        for (int t = 0; t < args.threads; ++t) {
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
    };

    for (int w = 0; w < args.warmup; ++w) {
      run_once(false, nullptr, nullptr);
    }

    std::atomic<size_t> n_hard{0}, n_multi{0};
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < args.repeats; ++r) {
      // Only last repeat writes outputs
      bool write = (r + 1 == args.repeats);
      if (write) {
        n_hard.store(0);
        n_multi.store(0);
      }
      run_once(write, write ? &n_hard : nullptr, write ? &n_multi : nullptr);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double total_q = (double)nq * (double)args.repeats;
    double qps = sec > 0 ? total_q / sec : 0.0;
    double ms_pq = total_q > 0 ? (sec * 1000.0) / total_q : 0.0;

    cnpy::npy_save(args.out_prefix + "_multi_neighbors.npy", multi_nb.data(), {nq, (size_t)args.k});
    cnpy::npy_save(args.out_prefix + "_multi_distances.npy", multi_dist.data(), {nq, (size_t)args.k});
    cnpy::npy_save(args.out_prefix + "_hard_mask.npy", hard_mask.data(), {nq});
    cnpy::npy_save(args.out_prefix + "_hard_score.npy", hard_score.data(), {nq});
    cnpy::npy_save(args.out_prefix + "_query_ids.npy", queries.data(), {nq});
    if (args.also_single) {
      cnpy::npy_save(args.out_prefix + "_single_neighbors.npy", single_nb.data(), {nq, (size_t)args.k});
      cnpy::npy_save(args.out_prefix + "_single_distances.npy", single_dist.data(), {nq, (size_t)args.k});
    }

    double hard_rate = nq ? (double)n_hard.load() / (double)nq : 0.0;
    std::cout << "Wrote " << args.out_prefix << "_*.npy"
              << " hard_rate=" << hard_rate
              << " multi_rate=" << (nq ? (double)n_multi.load() / (double)nq : 0.0) << "\n";
    std::cout << "qps=" << qps << " ms_per_query=" << ms_pq
              << " sec=" << sec << " repeats=" << args.repeats
              << " threads=" << args.threads << "\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
