#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "lib/hnsw_longtail_api.hpp"
#include "lib/pipeline_bio_api.hpp"

namespace py = pybind11;

namespace {

template <typename T>
py::array_t<T> vec_to_array_2d(std::vector<T>&& v, size_t rows, size_t cols) {
  if (v.size() != rows * cols) {
    throw std::runtime_error("vec_to_array_2d: size mismatch");
  }
  auto* buf = new std::vector<T>(std::move(v));
  py::capsule free_when_done(buf, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  return py::array_t<T>({rows, cols}, buf->data(), free_when_done);
}

template <typename T>
py::array_t<T> vec_to_array_1d(std::vector<T>&& v) {
  auto* buf = new std::vector<T>(std::move(v));
  py::capsule free_when_done(buf, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  return py::array_t<T>({buf->size()}, buf->data(), free_when_done);
}

py::array_t<float> require_f32_2d(const py::array& a, const char* name) {
  py::array_t<float, py::array::c_style | py::array::forcecast> arr(a);
  if (arr.ndim() != 2) {
    throw std::runtime_error(std::string(name) + " must be 2D float32");
  }
  return arr;
}

py::array_t<int32_t> require_i32_2d(const py::array& a, const char* name) {
  py::array_t<int32_t, py::array::c_style | py::array::forcecast> arr(a);
  if (arr.ndim() != 2) {
    throw std::runtime_error(std::string(name) + " must be 2D int32");
  }
  return arr;
}

py::array_t<int32_t> require_i32_1d(const py::array& a, const char* name) {
  py::array_t<int32_t, py::array::c_style | py::array::forcecast> arr(a);
  if (arr.ndim() != 1) {
    throw std::runtime_error(std::string(name) + " must be 1D int32");
  }
  return arr;
}

std::vector<uint8_t> weak_mask_from_array(const py::array& a) {
  if (a.ndim() != 1) throw std::runtime_error("weak_mask must be 1D");
  std::vector<uint8_t> out((size_t)a.shape(0), 0);
  if (py::isinstance<py::array_t<bool>>(a) || a.dtype().is(py::dtype::of<bool>())) {
    auto b = py::array_t<bool, py::array::c_style | py::array::forcecast>(a);
    for (ssize_t i = 0; i < b.shape(0); ++i) out[(size_t)i] = b.at(i) ? 1 : 0;
  } else if (a.dtype().itemsize() == 1) {
    auto u = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>(a);
    std::memcpy(out.data(), u.data(), out.size());
  } else {
    auto i = py::array_t<int32_t, py::array::c_style | py::array::forcecast>(a);
    for (ssize_t t = 0; t < i.shape(0); ++t) out[(size_t)t] = i.at(t) ? 1 : 0;
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "hnsw_longtail C++ core (Index / patch / multi-entry / pipeline)";

  py::class_<annsearch::api::Index>(m, "Index")
      .def_static(
          "build",
          [](py::array Z, int M, int ef_construction, int ef) {
            auto z = require_f32_2d(Z, "Z");
            return annsearch::api::Index::build(
                z.data(), (size_t)z.shape(0), (int)z.shape(1), M, ef_construction, ef);
          },
          py::arg("Z"),
          py::arg("M") = 48,
          py::arg("ef_construction") = 500,
          py::arg("ef") = 200)
      .def_static(
          "load",
          [](const std::string& path, int dim, size_t max_elements) {
            return annsearch::api::Index::load(path, dim, max_elements);
          },
          py::arg("path"),
          py::arg("dim"),
          py::arg("max_elements"))
      .def("save", &annsearch::api::Index::save, py::arg("path"))
      .def("set_ef", &annsearch::api::Index::set_ef, py::arg("ef"))
      .def_property_readonly("ef", &annsearch::api::Index::ef)
      .def_property_readonly("dim", &annsearch::api::Index::dim)
      .def_property_readonly("size", &annsearch::api::Index::size)
      .def_property_readonly("max_m0", &annsearch::api::Index::max_m0)
      .def(
          "search",
          [](const annsearch::api::Index& self, py::array queries, int k) {
            auto q = require_f32_2d(queries, "queries");
            if ((int)q.shape(1) != self.dim()) {
              throw std::runtime_error("queries dim != index.dim");
            }
            std::vector<int32_t> ids;
            std::vector<float> dists;
            self.search_knn(q.data(), (size_t)q.shape(0), k, ids, dists);
            return py::make_tuple(
                vec_to_array_2d(std::move(ids), (size_t)q.shape(0), (size_t)k),
                vec_to_array_2d(std::move(dists), (size_t)q.shape(0), (size_t)k));
          },
          py::arg("queries"),
          py::arg("k") = 15);

  m.def(
      "patch_index",
      [](annsearch::api::Index& index, py::array neighbors, py::array weak_mask,
         const std::string& mode) {
        auto nb = require_i32_2d(neighbors, "neighbors");
        auto weak = weak_mask_from_array(weak_mask);
        if ((size_t)nb.shape(0) != weak.size()) {
          throw std::runtime_error("neighbors rows != weak_mask length");
        }
        annsearch::api::patch_l0(
            index, nb.data(), (size_t)nb.shape(0), (size_t)nb.shape(1), weak.data(), mode);
      },
      py::arg("index"),
      py::arg("neighbors"),
      py::arg("weak_mask"),
      py::arg("mode") = "bidir");

  m.def(
      "multi_entry_search",
      [](annsearch::api::Index& index,
         py::object Z_obj,
         py::array landmarks,
         py::object query_ids_obj,
         py::object query_vectors_obj,
         int k,
         int ef,
         int ef_landmark,
         int select_per_query,
         const std::string& policy,
         const std::string& hard_signal,
         float hard_margin,
         float hard_dk_thresh,
         float hard_quantile,
         float hard_jaccard,
         int probe_landmarks,
         bool also_single,
         int threads) {
        auto lm = require_i32_1d(landmarks, "landmarks");

        const float* Z_ptr = nullptr;
        size_t n = 0;
        int dim = index.dim();
        py::array_t<float> Z_arr;
        if (!Z_obj.is_none()) {
          Z_arr = require_f32_2d(py::reinterpret_borrow<py::array>(Z_obj), "Z");
          Z_ptr = Z_arr.data();
          n = (size_t)Z_arr.shape(0);
          if ((int)Z_arr.shape(1) != dim) throw std::runtime_error("Z dim != index.dim");
        }

        const int32_t* qids_ptr = nullptr;
        size_t nq = 0;
        py::array_t<int32_t> qids_arr;
        const float* qvec_ptr = nullptr;
        py::array_t<float> qvec_arr;

        if (!query_vectors_obj.is_none()) {
          qvec_arr =
              require_f32_2d(py::reinterpret_borrow<py::array>(query_vectors_obj), "query_vectors");
          if ((int)qvec_arr.shape(1) != dim) {
            throw std::runtime_error("query_vectors dim != index.dim");
          }
          qvec_ptr = qvec_arr.data();
          nq = (size_t)qvec_arr.shape(0);
        } else {
          if (query_ids_obj.is_none()) {
            throw std::runtime_error("provide query_ids or query_vectors");
          }
          qids_arr =
              require_i32_1d(py::reinterpret_borrow<py::array>(query_ids_obj), "query_ids");
          qids_ptr = qids_arr.data();
          nq = (size_t)qids_arr.shape(0);
          if (!Z_ptr) throw std::runtime_error("Z is required when using query_ids");
        }

        annsearch::api::HardConfigParams hard;
        hard.policy = policy;
        hard.hard_signal = hard_signal;
        hard.hard_margin = hard_margin;
        hard.hard_dk_thresh = hard_dk_thresh;
        hard.hard_quantile = hard_quantile;
        hard.hard_jaccard = hard_jaccard;
        hard.probe_landmarks = probe_landmarks;

        auto result = annsearch::api::multi_entry_search(
            index, Z_ptr, n, dim, lm.data(), (size_t)lm.shape(0), qids_ptr, nq, qvec_ptr, k, ef,
            ef_landmark, select_per_query, hard, also_single, threads);

        py::dict out;
        out["neighbors"] =
            vec_to_array_2d(std::move(result.neighbors), result.nq, (size_t)result.k);
        out["distances"] =
            vec_to_array_2d(std::move(result.distances), result.nq, (size_t)result.k);
        out["hard_mask"] = vec_to_array_1d(std::move(result.hard_mask));
        out["hard_score"] = vec_to_array_1d(std::move(result.hard_score));
        out["density_thresh_used"] = result.density_thresh_used;
        out["n_hard"] = result.n_hard;
        out["n_multi"] = result.n_multi;
        if (also_single) {
          out["single_neighbors"] = vec_to_array_2d(
              std::move(result.single_neighbors), result.nq, (size_t)result.k);
          out["single_distances"] = vec_to_array_2d(
              std::move(result.single_distances), result.nq, (size_t)result.k);
        }
        return out;
      },
      py::arg("index"),
      py::arg("Z") = py::none(),
      py::arg("landmarks"),
      py::arg("query_ids") = py::none(),
      py::arg("query_vectors") = py::none(),
      py::arg("k") = 15,
      py::arg("ef") = 16,
      py::arg("ef_landmark") = 0,
      py::arg("select_per_query") = 8,
      py::arg("policy") = "always",
      py::arg("hard_signal") = "combo",
      py::arg("hard_margin") = 2.5f,
      py::arg("hard_dk_thresh") = -1.f,
      py::arg("hard_quantile") = -1.f,
      py::arg("hard_jaccard") = 0.85f,
      py::arg("probe_landmarks") = 1,
      py::arg("also_single") = false,
      py::arg("threads") = 1);

  m.def(
      "run_pipeline",
      [](py::array Z,
         const std::string& out_dir,
         const std::string& load_index,
         bool save_baseline,
         bool save_patched,
         bool save_npz,
         bool save_rann,
         const std::string& patch_mode,
         int k,
         int M,
         int ef_construction,
         int ef_query,
         float weak_q,
         int seed_multiplier,
         int local_k,
         int hops,
         int budget,
         float lambda_base,
         float lambda_gain,
         float snn_weight,
         bool rerank_only_weak) {
        auto z = require_f32_2d(Z, "Z");
        annsearch::api::PipelineConfig cfg;
        cfg.out_dir = out_dir;
        cfg.load_index = load_index;
        cfg.save_baseline = save_baseline;
        cfg.save_patched = save_patched;
        cfg.save_npz = save_npz;
        cfg.save_rann = save_rann;
        cfg.patch_mode = patch_mode;
        cfg.k = k;
        cfg.M = M;
        cfg.ef_construction = ef_construction;
        cfg.ef_query = ef_query;
        cfg.weak_q = weak_q;
        cfg.seed_multiplier = seed_multiplier;
        cfg.local_k = local_k;
        cfg.hops = hops;
        cfg.budget = budget;
        cfg.lambda_base = lambda_base;
        cfg.lambda_gain = lambda_gain;
        cfg.snn_weight = snn_weight;
        cfg.rerank_only_weak = rerank_only_weak;

        auto result = annsearch::api::run_pipeline_bio(
            z.data(), (size_t)z.shape(0), (int)z.shape(1), cfg);

        py::dict out;
        out["neighbors"] =
            vec_to_array_2d(std::move(result.neighbors), result.n, (size_t)result.k);
        out["distances"] =
            vec_to_array_2d(std::move(result.distances), result.n, (size_t)result.k);
        out["weak_mask"] = vec_to_array_1d(std::move(result.weak_mask));
        out["weak_score"] = vec_to_array_1d(std::move(result.weak_score));
        out["baseline_index_path"] = result.baseline_index_path;
        out["patched_index_path"] = result.patched_index_path;
        out["n"] = result.n;
        out["dim"] = result.dim;
        out["k"] = result.k;
        return out;
      },
      py::arg("Z"),
      py::arg("out_dir") = "",
      py::arg("load_index") = "",
      py::arg("save_baseline") = true,
      py::arg("save_patched") = true,
      py::arg("save_npz") = false,
      py::arg("save_rann") = false,
      py::arg("patch_mode") = "bidir",
      py::arg("k") = 50,
      py::arg("M") = 48,
      py::arg("ef_construction") = 500,
      py::arg("ef_query") = 400,
      py::arg("weak_q") = 0.8f,
      py::arg("seed_multiplier") = 8,
      py::arg("local_k") = 64,
      py::arg("hops") = 2,
      py::arg("budget") = 1500,
      py::arg("lambda_base") = 1.1f,
      py::arg("lambda_gain") = 0.2f,
      py::arg("snn_weight") = 0.15f,
      py::arg("rerank_only_weak") = false);
}
