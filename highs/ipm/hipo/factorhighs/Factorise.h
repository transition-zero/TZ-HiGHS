#ifndef FACTORHIGHS_FACTORISE_H
#define FACTORHIGHS_FACTORISE_H

#include <cmath>
#include <cstdint>

#include "CliqueStack.h"
#include "FactorHighsOptions.h"
#include "Numeric.h"
#include "Symbolic.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "ipm/hipo/auxiliary/Logger.h"

namespace hipo {

// Permuted, column-sorted lower triangular copy of the matrix to factorise.
// The pattern and the map from input nonzeros to permuted positions are
// computed once and reused by all factorisations of the same matrix pattern.
//
// The values are not stored: valM[src[p]] is the value in position p, read
// from the input when it is needed. The row indices are not stored either:
// Symbolic::relindCols gives the relative row index of every position.
struct PermutedMatrix {
  // identification of the input the cache was built for
  const Symbolic* S{};
  bool one_indexing{false};
  Int n{-1};
  Int nz_in{-1};
  // Nonzero if the caller identifies the input pattern by a unique id (see
  // FHsolver::factorise); then the copy of the input pattern is not kept.
  Int64 pattern_id{0};
  std::vector<Int> in_ptr{};
  std::vector<Int> in_rows{};
  std::vector<Int> in_iperm{};

  std::vector<Int> ptr{};
  // src[p] is the input nonzero stored in position p of the permuted matrix
  std::vector<Int> src{};
  // strictly lower entries by row: input nonzeros tsrc[tptr[i]..tptr[i+1]) are
  // the entries in row i, in increasing order of column
  std::vector<Int> tptr{};
  std::vector<Int> tsrc{};
  bool valid{false};

  // Assembly maps (FHoptions::assembly_maps), built once per pattern and block
  // size. Every supernode is mapped. For a supernode c whose parent is mapped,
  // column cc of the clique of c goes into the frontal of the parent at
  // child_base[k] + row (if cc < child_frontal_cols[c]) or into the clique of
  // the parent at child_base[k] + child_stride[k] * row, where k =
  // child_start[c] + cc and row is the relative index (in the front of the
  // parent) of the row of the entry. The offsets are stored as int32 if every
  // offset of every front fits, otherwise (maps_wide) as Int64 in child_base64
  // and child_stride64.
  bool maps_valid{false};
  Int maps_nb{0};
  std::vector<char> sn_mapped{};
  std::vector<Int64> child_start{};
  std::vector<int32_t> child_base{};
  std::vector<int32_t> child_stride{};
  bool maps_wide{false};
  std::vector<Int64> child_base64{};
  std::vector<Int64> child_stride64{};
  std::vector<Int> child_frontal_cols{};
};

class Factorise {
 public:
  // matrix to factorise
  PermutedMatrix& pm_;
  const std::vector<Int>& ptrM_;
  // values of the input matrix: position p of the permuted matrix holds
  // valM_[pm_.src[p]]
  const double* valM_;
  Int n_{};
  Int nzM_{};

  // symbolic factorisation
  const Symbolic& S_;

  // children in supernodal elimination tree (cached in S_)
  const std::vector<Int>& first_child_;
  const std::vector<Int>& next_child_;

  // reverse linked lists of chidlren (cached in S_)
  const std::vector<Int>& first_child_reverse_;
  const std::vector<Int>& next_child_reverse_;

  // generated elements, aka Schur complements.
  std::vector<std::vector<double>> schur_contribution_{};

  // columns of L, stored as dense supernodes
  // This memory is managed outside of Factorise, so that it can be reused for
  // all ipm iterations.
  SnColumns& sn_columns_;

  // The per-supernode outputs below are stored contiguously, one entry per
  // column of the matrix: supernode sn owns the range starting at
  // S_.snStart(sn) (one allocation each instead of one per supernode).

  // swaps of columns for each supernode, ordered locally within a block
  std::vector<Int> swaps_{};

  // Information about 2x2 pivots.
  // If pivot_2x2[i] == 0, 1x1 pivot was used.
  // If pivot_2x2[i] != 0, 2x2 pivot was used and pivot_2x2[i] stores
  //  the off-diagonal pivot entry (of the 2x2 inverse).
  std::vector<double> pivot_2x2_{};

  // any_swaps_[snStart(sn) + j] nonzero if block j of supernode sn has a
  // non-identical swap (see Numeric), computed when sn is factorised
  std::vector<char> any_swaps_{};

  // largest diagonal element in the original matrix and norms of columns
  double max_diag_{};
  double min_diag_{};
  double M_norm1_{};

  // regularisation
  std::vector<double> total_reg_{};

  // flag to stop computation
  std::atomic<bool> flag_stop_{false};

  const Logger* logger_;
  DataCollector& data_;
  const FHoptions& FH_opt_;

  CliqueStack* stack_;

  // sn_on_top_[sn] is the parity of the depth of sn in the tree: the part of
  // the CliqueStack that holds the clique of sn.
  std::vector<char> sn_on_top_{};

  void processTreeSerial();
  void processTreeParallel();
  void processTreeSubtrees();
  // st is the CliqueStack used for the cliques of the supernodes processed
  // serially (null if the tree is processed in parallel above the cutoff).
  // subtree_root is the root of the serial subtree being processed, or -1.
  void processSupernode(Int sn, CliqueStack* st = nullptr,
                        Int subtree_root = -1);
  void processSubtree(Int root);

  // serial_root_[sn] nonzero if sn is the root of a subtree processed serially
  // in one task when the tree is processed in parallel.
  // Cached in S_; empty unless the tree is processed in parallel.
  const std::vector<char>* serial_root_{nullptr};

  // With parallel_subtrees: the clique of a child that is a serial root is in
  // schur_contribution_, also when its parent is processed with the stack.
  bool subtree_cliques_{false};

  // supernodes assemble their children through the maps of pm_
  // (FHoptions::assembly_maps)
  bool maps_{false};

 public:
  Factorise(const Symbolic& S, Int n, Int nz, const Int* rowsM, const Int* ptrM,
            const double* valM, const FHoptions& FH_opt, const Logger* logger,
            DataCollector& data, SnColumns& sn_columns,
            CliqueStack* stack, PermutedMatrix& pm, Int64 pattern_id = 0);

  bool run(Numeric& num);
};

}  // namespace hipo

#endif
