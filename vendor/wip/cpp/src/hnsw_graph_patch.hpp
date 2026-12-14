/**
 * 直接修改 hnswlib::HierarchicalNSW 第 0 层出边表。
 *
 * 长尾相关扩展：
 * - try_add_reverse_edge_evict：满时按距离驱逐最远边，保证稀疏点能写入邻居的出边表
 * - inbound_boost：让「指向弱/尾部节点」的反向边尽量存在（提升可发现性）
 * - bidirectional_patch_evict：双向补边 + 驱逐
 */
#pragma once

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"

namespace annsearch {

template <typename dist_t>
dist_t l2_internal(hnswlib::HierarchicalNSW<dist_t>* alg, hnswlib::tableint a, hnswlib::tableint b) {
  return alg->fstdistfunc_(alg->getDataByInternalId(a), alg->getDataByInternalId(b), alg->dist_func_param_);
}

template <typename dist_t>
void replace_level0_out_neighbors(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    hnswlib::tableint internal_id,
    const std::vector<hnswlib::tableint>& new_neighbors) {
  if (!alg) {
    throw std::runtime_error("null index");
  }
  if (internal_id >= alg->cur_element_count) {
    throw std::runtime_error("internal_id out of range");
  }
  if (new_neighbors.size() > alg->maxM0_) {
    throw std::runtime_error(
        "neighbor count " + std::to_string(new_neighbors.size()) + " > maxM0 " + std::to_string(alg->maxM0_));
  }
  for (auto nid : new_neighbors) {
    if (nid == internal_id) {
      throw std::runtime_error("self-loop not allowed");
    }
    if (nid >= alg->cur_element_count) {
      throw std::runtime_error("neighbor id out of range");
    }
  }

  std::unique_lock<std::mutex> lock(alg->link_list_locks_[internal_id]);
  hnswlib::linklistsizeint* ll = alg->get_linklist0(internal_id);
  alg->setListCount(ll, static_cast<unsigned short>(new_neighbors.size()));
  hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
  for (size_t i = 0; i < new_neighbors.size(); ++i) {
    data[i] = new_neighbors[i];
  }
  for (size_t i = new_neighbors.size(); i < alg->maxM0_; ++i) {
    data[i] = 0;
  }
}

/** 若 j 的出边里没有 i，则尝试加入；满则丢弃 */
template <typename dist_t>
bool try_add_reverse_edge(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    hnswlib::tableint i,
    hnswlib::tableint j) {
  if (i == j) return false;
  std::unique_lock<std::mutex> lock(alg->link_list_locks_[j]);
  hnswlib::linklistsizeint* ll = alg->get_linklist0(j);
  unsigned short sz = alg->getListCount(ll);
  hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
  for (unsigned short t = 0; t < sz; ++t) {
    if (data[t] == i) return false;
  }
  if (sz >= (unsigned short)alg->maxM0_) {
    return false;
  }
  data[sz] = i;
  alg->setListCount(ll, static_cast<unsigned short>(sz + 1));
  return true;
}

/**
 * 向 j 的出边加入 i（即边 j->i）。
 * 若已满：若 dist(j,i) 小于 j 当前最远出边，则替换该最远边（长尾入边更易保留）。
 */
template <typename dist_t>
bool try_add_reverse_edge_evict(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    hnswlib::tableint i,
    hnswlib::tableint j) {
  if (i == j) return false;
  std::unique_lock<std::mutex> lock(alg->link_list_locks_[j]);
  hnswlib::linklistsizeint* ll = alg->get_linklist0(j);
  unsigned short sz = alg->getListCount(ll);
  hnswlib::tableint* data = (hnswlib::tableint*)(ll + 1);
  for (unsigned short t = 0; t < sz; ++t) {
    if (data[t] == i) return false;
  }
  if (sz < (unsigned short)alg->maxM0_) {
    data[sz] = i;
    alg->setListCount(ll, static_cast<unsigned short>(sz + 1));
    return true;
  }
  // full: evict farthest from j if i is closer
  dist_t di = l2_internal(alg, j, i);
  unsigned short worst = 0;
  dist_t worst_d = l2_internal(alg, j, data[0]);
  for (unsigned short t = 1; t < sz; ++t) {
    dist_t dt = l2_internal(alg, j, data[t]);
    if (dt > worst_d) {
      worst_d = dt;
      worst = t;
    }
  }
  if (di < worst_d) {
    data[worst] = i;
    return true;
  }
  return false;
}

template <typename dist_t>
void bidirectional_patch(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    const std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>>& patches) {
  for (const auto& pr : patches) {
    hnswlib::tableint i = pr.first;
    for (hnswlib::tableint j : pr.second) {
      try_add_reverse_edge(alg, i, j);
    }
  }
}

template <typename dist_t>
void bidirectional_patch_evict(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    const std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>>& patches) {
  for (const auto& pr : patches) {
    hnswlib::tableint i = pr.first;
    for (hnswlib::tableint j : pr.second) {
      try_add_reverse_edge_evict(alg, i, j);
    }
  }
}

/**
 * 入边增强：对每个目标节点 t（通常为弱/尾部点）及其出边邻居 n，
 * 确保存在 n->t（必要时驱逐），使搜索从稠密区更容易落到尾部点。
 * 返回成功写入的反向边数量。
 */
template <typename dist_t>
size_t inbound_boost(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    const std::vector<std::pair<hnswlib::tableint, std::vector<hnswlib::tableint>>>& targets,
    bool evict) {
  size_t ok = 0;
  for (const auto& pr : targets) {
    hnswlib::tableint t = pr.first;
    for (hnswlib::tableint n : pr.second) {
      bool added = evict ? try_add_reverse_edge_evict(alg, t, n) : try_add_reverse_edge(alg, t, n);
      if (added) ++ok;
    }
  }
  return ok;
}

/** 单节点入边增强（兼容 hnsw_tail_improve） */
template <typename dist_t>
size_t boost_incoming_to_tail(
    hnswlib::HierarchicalNSW<dist_t>* alg,
    hnswlib::tableint tail,
    const std::vector<hnswlib::tableint>& preferred_neighbors,
    size_t /*incoming_top_cap*/) {
  size_t ok = 0;
  for (hnswlib::tableint n : preferred_neighbors) {
    if (try_add_reverse_edge_evict(alg, tail, n)) ++ok;
  }
  return ok;
}

/**
 * 合并出边：在不超过 maxM0 的前提下，把 extra 中尚未出现的邻居追加到 base 后。
 * 用于尾部点：bio 邻居 + 原 HNSW 边，提高出度与桥接。
 */
inline std::vector<hnswlib::tableint> merge_neighbors_cap(
    const std::vector<hnswlib::tableint>& primary,
    const std::vector<hnswlib::tableint>& secondary,
    size_t cap,
    hnswlib::tableint self_id) {
  std::vector<hnswlib::tableint> out;
  out.reserve(cap);
  std::unordered_set<hnswlib::tableint> seen;
  seen.insert(self_id);
  auto push = [&](hnswlib::tableint v) {
    if (seen.count(v) || out.size() >= cap) return;
    seen.insert(v);
    out.push_back(v);
  };
  for (auto v : primary) push(v);
  for (auto v : secondary) push(v);
  return out;
}

}  // namespace annsearch
