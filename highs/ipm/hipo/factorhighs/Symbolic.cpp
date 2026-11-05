#include "Symbolic.h"

#include <algorithm>
#include <iostream>

#include "FactorHighsSettings.h"

namespace hipo {

void TreeSchedule::clear() {
  sn_per_task.clear();
  task_parent.clear();
  valid = false;
}

Int64 Symbolic::nz() const { return nz_; }
double Symbolic::flops() const { return flops_; }
double Symbolic::spops() const { return spops_; }
double Symbolic::critops() const { return critops_; }
Int Symbolic::size() const { return n_; }
Int Symbolic::sn() const { return sn_; }
double Symbolic::fillin() const { return fillin_; }
Int Symbolic::rows(Int64 i) const { return rows_[i]; }
Int64 Symbolic::ptr(Int i) const { return ptr_[i]; }
Int Symbolic::snStart(Int i) const { return sn_start_[i]; }
Int Symbolic::snParent(Int i) const { return sn_parent_[i]; }
Int Symbolic::relindCols(Int i) const { return relind_cols_[i]; }
Int Symbolic::relindClique(Int i, Int j) const { return relind_clique_[i][j]; }
Int Symbolic::consecutiveSums(Int i, Int j) const {
  return consecutive_sums_[i][j];
}
Int64 Symbolic::cliqueBlockStart(Int sn, Int bl) const {
  return clique_block_start_[sn][bl];
}
const Int* Symbolic::relindCliqueData(Int sn) const {
  return relind_clique_[sn].data();
}
const Int* Symbolic::consecutiveSumsData(Int sn) const {
  return consecutive_sums_[sn].data();
}
const Int64* Symbolic::cliqueBlockStartData(Int sn) const {
  return clique_block_start_[sn].data();
}
Int64 Symbolic::cliqueSize(Int sn) const {
  return clique_block_start_[sn].back();
}
Int64 Symbolic::maxStackSize() const { return max_stack_size_; }
Int Symbolic::largestFront() const { return largest_front_; }
double Symbolic::storage() const { return serial_storage_; }
template <typename T>
static double vectorBytes(const std::vector<T>& v) {
  return static_cast<double>(v.capacity() * sizeof(T));
}
template <typename T>
static double vectorBytes(const std::vector<std::vector<T>>& vv) {
  double b = static_cast<double>(vv.capacity() * sizeof(std::vector<T>));
  for (const std::vector<T>& v : vv) b += vectorBytes(v);
  return b;
}
double Symbolic::memory() const {
  return vectorBytes(iperm_) + vectorBytes(rows_) + vectorBytes(ptr_) +
         vectorBytes(sn_parent_) + vectorBytes(sn_start_) +
         vectorBytes(relind_cols_) + vectorBytes(relind_clique_) +
         vectorBytes(consecutive_sums_) + vectorBytes(pivot_sign_) +
         vectorBytes(clique_block_start_) + vectorBytes(stack_subtrees_) +
         vectorBytes(subtree_ops_) + vectorBytes(first_desc_) +
         vectorBytes(first_child_) + vectorBytes(next_child_) +
         vectorBytes(first_child_reverse_) + vectorBytes(next_child_reverse_);
}
Int Symbolic::depth() const { return tree_depth_; }
Int Symbolic::firstDesc(Int sn) const { return first_desc_[sn]; }
Int64 Symbolic::stackSubtree(Int sn) const { return stack_subtrees_[sn]; }

void Symbolic::serialRoots(Int threads, std::vector<char>& serial_root) const {
  serial_root.clear();
  if (sn_ == 0 || first_desc_.size() != (size_t)sn_ ||
      stack_subtrees_.size() != (size_t)sn_)
    return;

  // Subtrees with little work are processed serially in a single task, to avoid
  // spawning a task (and allocating cliques) for each supernode. The cost of a
  // subtree is its dense flops plus a fixed cost per supernode, to account for
  // assembly and task overheads. The cutoff is chosen so that, in total, there
  // are plenty of tasks to balance the load among threads.
  std::vector<double> cost(subtree_ops_);
  std::vector<Int> count(sn_, 1);
  for (Int sn = 0; sn < sn_; ++sn) {
    const Int parent = sn_parent_[sn];
    if (parent != -1) count[parent] += count[sn];
  }
  for (Int sn = 0; sn < sn_; ++sn) {
    // check that the subtree is the contiguous range of supernodes ending in sn
    if (count[sn] != sn - first_desc_[sn] + 1) return;
    cost[sn] += kSubtreeNodeOps * count[sn];
  }

  double total_cost{};
  for (Int sn = 0; sn < sn_; ++sn)
    if (sn_parent_[sn] == -1) total_cost += cost[sn];

  const double cutoff = std::max(
      kSubtreeMinOps,
      total_cost / (kSubtreeTasksPerThread * std::max(threads, (Int)1)));

  serial_root.assign(sn_, 0);
  for (Int sn = 0; sn < sn_; ++sn) {
    const Int parent = sn_parent_[sn];
    if (cost[sn] <= cutoff && (parent == -1 || cost[parent] > cutoff))
      serial_root[sn] = 1;
  }
}
const std::vector<char>& Symbolic::serialRoots(Int threads) const {
  if (serial_root_threads_ != threads) {
    serialRoots(threads, serial_root_cache_);
    serial_root_threads_ = threads;
  }
  return serial_root_cache_;
}
double Symbolic::solveTreeSpeedup() const {
  return ops_solve_ / critops_solve_;
}

const std::vector<Int64>& Symbolic::ptr() const { return ptr_; }
const std::vector<Int>& Symbolic::iperm() const { return iperm_; }
const std::vector<Int>& Symbolic::snParent() const { return sn_parent_; }
const std::vector<Int>& Symbolic::snStart() const { return sn_start_; }
const std::vector<Int>& Symbolic::pivotSign() const { return pivot_sign_; }
const TreeSchedule& Symbolic::schedule() const { return schedule_solve_; }
const TreeSchedule& Symbolic::scheduleBackward() const {
  return schedule_solve_bwd_;
}

static std::string memoryString(double mem) {
  std::stringstream ss;

  if (mem < 1024)
    ss << sci(mem, 0, 1) << " B";
  else if (mem < 1024 * 1024)
    ss << sci(mem / 1024, 0, 1) << " KB";
  else if (mem < 1024 * 1024 * 1024)
    ss << sci(mem / 1024 / 1024, 0, 1) << " MB";
  else
    ss << sci(mem / 1024 / 1024 / 1024, 0, 1) << " GB";

  return ss.str();
}

void Symbolic::print(const Logger& logger, bool verbose) const {
  std::stringstream log_stream;
  log_stream << "\nFactorisation statistics\n";
  log_stream << textline("Size:") << sci(n_, 0, 2) << '\n';
  log_stream << textline("Nnz:") << sci(nz_, 0, 2) << '\n';
  log_stream << textline("Fill-in:") << fix(fillin_, 0, 2) << '\n';
  log_stream << textline("Serial memory:") << memoryString(serial_storage_)
             << '\n';
  log_stream << textline("Flops:") << sci(flops_, 0, 1) << '\n';
  if (verbose) {
    log_stream << textline("Sparse ops:") << sci(spops_, 0, 1) << '\n';
    log_stream << textline("Critical ops:") << sci(critops_, 0, 1) << '\n';
    log_stream << textline("Max tree speedup:") << fix(flops_ / critops_, 0, 2)
               << '\n';
    log_stream << textline("Tree depth:") << integer(tree_depth_, 0) << '\n';
    {
      std::vector<Int> num_children(sn_, 0);
      Int roots = 0;
      for (Int sn = 0; sn < sn_; ++sn) {
        if (sn_parent_[sn] == -1)
          ++roots;
        else
          ++num_children[sn_parent_[sn]];
      }
      const Int max_children =
          sn_ > 0 ? *std::max_element(num_children.begin(), num_children.end())
                  : 0;
      log_stream << textline("Tree roots:") << integer(roots, 0)
                 << ", max children " << integer(max_children, 0) << '\n';
    }
    log_stream << textline("Number of solve tasks:")
               << integer(schedule_solve_.count(), 0) << '\n';
    log_stream << textline("Solve tree speedup:")
               << fix(ops_solve_ / critops_solve_, 0, 2) << '\n';
    log_stream << textline("Backward solve tasks:")
               << integer(schedule_solve_bwd_.count(), 0) << ", speedup "
               << fix(ops_solve_ / critops_solve_bwd_, 0, 2) << '\n';
    log_stream << textline("Artificial nz:") << sci(artificial_nz_, 0, 1)
               << '\n';
    log_stream << textline("Artificial ops:") << sci(artificial_ops_, 0, 1)
               << '\n';
    log_stream << textline("Largest front:") << integer(largest_front_, 0)
               << '\n';
    log_stream << textline("Largest supernode:") << integer(largest_sn_, 0)
               << '\n';
    log_stream << textline("Supernodes:") << integer(sn_, 0) << '\n';
    log_stream << textline("Sn size <= 1:") << integer(sn_size_1_, 0) << '\n';
    log_stream << textline("Sn size <= 10:") << integer(sn_size_10_, 0) << '\n';
    log_stream << textline("Sn size <= 100:") << integer(sn_size_100_, 0)
               << '\n';
    log_stream << textline("Sn avg size:") << sci((double)n_ / sn_, 0, 1)
               << '\n';
  }
  logger.print(log_stream.str().c_str());
}

}  // namespace hipo