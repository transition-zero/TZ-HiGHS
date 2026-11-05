#include "Factorise.h"

#include <algorithm>
#include <fstream>

#include "DataCollector.h"
#include "FactorHighsSettings.h"
#include "FormatHandler.h"
#include "HybridHybridFormatHandler.h"
#include "ReturnValues.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "parallel/HighsParallel.h"

namespace hipo {

// Build the permuted matrix pattern and the map from input positions to
// permuted positions. The input values are replaced by their positions, so that
// the same permute-and-sort code gives the map.
static void buildPermutedMatrix(PermutedMatrix& pm, const Symbolic& S, Int n,
                                Int nz_in, const Int* rowsM, const Int* ptrM,
                                bool one_indexing) {
  pm.S = &S;
  pm.one_indexing = one_indexing;
  pm.in_ptr.assign(ptrM, ptrM + n + 1);
  pm.in_rows.assign(rowsM, rowsM + nz_in);
  pm.in_iperm = S.iperm();

  std::vector<Int> ptr = pm.in_ptr;
  std::vector<Int> rows = pm.in_rows;

  // adjust data if one-based indexing is used
  if (one_indexing) {
    for (Int& i : rows) --i;
    for (Int& i : ptr) --i;
  }

  std::vector<double> idx(nz_in);
  for (Int k = 0; k < nz_in; ++k) idx[k] = k;

  // This also removes any entry not in the lower triangle.
  permuteSym(S.iperm(), ptr, rows, idx, true);

  const Int nz = ptr.back();

  // Double transpose to sort columns
  std::vector<Int> temp_ptr(n + 1);
  std::vector<Int> temp_rows(nz);
  std::vector<double> temp_val(nz);
  transpose(ptr, rows, idx, temp_ptr, temp_rows, temp_val);
  pm.ptr.assign(n + 1, 0);
  pm.rows.assign(nz, 0);
  idx.assign(nz, 0.0);
  transpose(temp_ptr, temp_rows, temp_val, pm.ptr, pm.rows, idx);

  pm.map.assign(nz_in, -1);
  for (Int p = 0; p < nz; ++p) pm.map[static_cast<Int>(idx[p])] = p;

  pm.val.assign(nz, 0.0);
  pm.one_norm_cols.assign(n, 0.0);
  pm.valid = true;
}

static bool permutedMatrixMatches(const PermutedMatrix& pm, const Symbolic& S,
                                  Int n, Int nz_in, const Int* rowsM,
                                  const Int* ptrM, bool one_indexing) {
  return pm.valid && pm.S == &S && pm.one_indexing == one_indexing &&
         static_cast<Int>(pm.in_ptr.size()) == n + 1 &&
         static_cast<Int>(pm.in_rows.size()) == nz_in &&
         std::equal(pm.in_ptr.begin(), pm.in_ptr.end(), ptrM) &&
         std::equal(pm.in_rows.begin(), pm.in_rows.end(), rowsM) &&
         pm.in_iperm == S.iperm();
}

Factorise::Factorise(const Symbolic& S, Int n, Int nz, const Int* rowsM,
                     const Int* ptrM, const double* valM,
                     const FHoptions& FH_opt, const Logger* logger,
                     DataCollector& data,
                     std::vector<std::vector<double>>& sn_columns,
                     CliqueStack* stack, PermutedMatrix& pm)
    : pm_{pm},
      rowsM_{pm.rows},
      ptrM_{pm.ptr},
      valM_{pm.val},
      S_{S},
      sn_columns_{sn_columns},
      logger_{logger},
      data_{data},
      FH_opt_{FH_opt},
      stack_{stack} {
  // Input the symmetric matrix to be factorised in CSC format and the symbolic
  // factorisation coming from Analyse.
  // Only the lower triangular part of the matrix is used.
  // Diagonal entries must be stored for each column, even if zero.

  n_ = n;

  if (n_ != S_.size()) {
    if (logger_)
      logger_->printInfo(
          "Matrix provided to Factorise has size incompatible with symbolic "
          "object.\n");
    return;
  }

  // The permuted matrix has fixed pattern. Build it the first time, then only
  // scatter the new values.
  if (!permutedMatrixMatches(pm_, S_, n, nz, rowsM, ptrM,
                             FH_opt_.one_indexing))
    buildPermutedMatrix(pm_, S_, n, nz, rowsM, ptrM, FH_opt_.one_indexing);

  for (Int k = 0; k < nz; ++k) {
    const Int pos = pm_.map[k];
    if (pos >= 0) pm_.val[pos] = valM[k];
  }

  nzM_ = ptrM_.back();

  // create linked lists of children in supernodal elimination tree
  childrenLinkedList(S_.snParent(), first_child_, next_child_);

  // create reverse linked lists of children
  first_child_reverse_ = first_child_;
  next_child_reverse_ = next_child_;
  reverseLinkedList(first_child_reverse_, next_child_reverse_);

  // compute largest diagonal entry in absolute value
  max_diag_ = 0.0;
  min_diag_ = kHighsInf;
  for (Int col = 0; col < n_; ++col) {
    double val = std::abs(valM_[ptrM_[col]]);
    max_diag_ = std::max(max_diag_, val);
    min_diag_ = std::min(min_diag_, val);
  }

  // one norm of columns of M
  std::vector<double>& one_norm_cols = pm_.one_norm_cols;
  std::fill(one_norm_cols.begin(), one_norm_cols.end(), 0.0);
  for (Int col = 0; col < n_; ++col) {
    for (Int el = ptrM_[col]; el < ptrM_[col + 1]; ++el) {
      Int row = rowsM_[el];
      double val = valM_[el];
      one_norm_cols[col] += std::abs(val);
      if (row != col) one_norm_cols[row] += std::abs(val);
    }
  }
  M_norm1_ = *std::max_element(one_norm_cols.begin(), one_norm_cols.end());

  data_.setNorms(M_norm1_, max_diag_);
}

void Factorise::processSupernode(Int sn) {
  // Assemble frontal matrix for supernode sn, perform partial factorisation and
  // store the result.

  highs::parallel::TaskGroup tg;
  HIPO_CLOCK_CREATE;

  const bool parallel = FH_opt_.parallel_tree;
  const bool serial = !parallel;

  if (flag_stop_.load(std::memory_order_relaxed)) return;

  if (parallel) {
    // spawn children of this supernode in forward order
    Int child_to_spawn = first_child_[sn];
    while (child_to_spawn != -1) {
      tg.spawn([=]() { processSupernode(child_to_spawn); });
      child_to_spawn = next_child_[child_to_spawn];
    }

    // wait for first child to finish, before starting the parent (if there is a
    // first child)
    if (first_child_[sn] != -1) tg.sync();
  }

  // ===================================================
  // Supernode information
  // ===================================================
  HIPO_CLOCK_START(2);
  // first and last+1 column of the supernodes
  const Int sn_begin = S_.snStart(sn);
  const Int sn_end = S_.snStart(sn + 1);
  const Int sn_size = sn_end - sn_begin;

  // When the tree is processed in serial, use CliqueStack to store the cliques.
  // Otherwise, use local storage in FormatHandler.
  double* clique_ptr = nullptr;
  if (serial) {
    bool reallocation = false;
    clique_ptr = stack_->setup(S_.cliqueSize(sn), reallocation);
    if (reallocation && logger_)
      logger_->printInfo("Reallocation of CliqueStack\n");
  }

  // initialise the format handler
  // this also allocates space for the frontal matrix and schur complement
  HybridHybridFormatHandler FH_obj(S_, sn, data_, sn_columns_[sn], clique_ptr,
                                   FH_opt_, total_reg_.data(), swaps_[sn],
                                   pivot_2x2_[sn]);
  FormatHandler* FH = &FH_obj;

  HIPO_CLOCK_STOP(2, data_, kTimeFactorisePrepare);

  // ===================================================
  // Assemble original matrix M into frontal
  // ===================================================
  HIPO_CLOCK_START(2);
  // j is relative column index in the frontal matrix
  for (Int j = 0; j < sn_size; ++j) {
    // column index in the original matrix
    const Int col = sn_begin + j;

    // go through the column
    for (Int el = ptrM_[col]; el < ptrM_[col + 1]; ++el) {
      // relative row index in the frontal matrix
      const Int i = S_.relindCols(el);

      FH->assembleFrontal(i, j, valM_[el]);
    }
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseAssembleOriginal);

  // ===================================================
  // Assemble frontal matrices of children
  // ===================================================
  Int child_sn = first_child_reverse_[sn];
  while (child_sn != -1) {
    // Child contribution is found:
    // - in cliquestack, if we are processing the tree in serial.
    // - in schur_contribution_ if we are processing the tree in parallel.
    // Children are always summed from last to first.

    const double* child_clique;

    if (parallel) {
      // sync with spawned child, apart from the first one
      if (child_sn != first_child_reverse_[sn]) tg.sync();

      if (flag_stop_.load(std::memory_order_relaxed)) return;

      TSAN_ANNOTATE_HAPPENS_AFTER(&schur_contribution_[child_sn]);

      child_clique = schur_contribution_[child_sn].data();

      if (!child_clique) {
        if (logger_)
          logger_->printInfo("Missing child supernode contribution\n");
        flag_stop_.store(true, std::memory_order_relaxed);
        return;
      }
    } else {
      Int child;
      child_clique = stack_->getChild(child);
      assert(child == child_sn);
    }

    FH->assembleChild(child_sn, child_clique);

    // Schur contribution of the child is no longer needed
    if (parallel) {
      freeVector(schur_contribution_[child_sn]);
    } else {
      stack_->popChild();
    }

    // move on to the next child
    child_sn = next_child_reverse_[child_sn];
  }

  if (flag_stop_.load(std::memory_order_relaxed)) return;

  // ===================================================
  // Partial factorisation
  // ===================================================
  HIPO_CLOCK_START(2);
  // threshold for regularisation
  // const double reg_thresh = max_diag_ * kDynamicDiagCoeff;
  const double reg_thresh = M_norm1_ * kDynamicDiagCoeff;

  if (Int flag = FH->denseFactorise(reg_thresh)) {
    flag_stop_.store(true, std::memory_order_relaxed);

    if (logger_ && flag == kRetInvalidInput)
      logger_->printInfo("DenseFact: invalid input\n");
    else if (logger_ && flag == kRetInvalidPivot)
      logger_->printInfo("DenseFact: invalid pivot\n");

    return;
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseDenseFact);

  HIPO_CLOCK_START(2);
  // compute largest elements in factorisation
  FH->extremeEntries();

  // terminate the format handler
  FH->terminate(schur_contribution_[sn]);

  if (serial) stack_->pushWork(sn);

  TSAN_ANNOTATE_HAPPENS_BEFORE(&schur_contribution_[sn]);

  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseTerminate);
}

void Factorise::processTreeSerial() {
  if (!stack_) {
    // processing the tree in serial requires a CliqueStack
    flag_stop_.store(true, std::memory_order_relaxed);
    return;
  }
  if (stack_->empty()) stack_->init(S_.maxStackSize());
  for (Int sn = 0; sn < S_.sn(); ++sn) {
    processSupernode(sn);
  }
}

void Factorise::processTreeParallel() {
  highs::parallel::TaskGroup tg;
  // spawn roots
  for (Int sn = 0; sn < S_.sn(); ++sn) {
    if (S_.snParent(sn) == -1) {
      tg.spawn([=]() { processSupernode(sn); });
    }
  }
  tg.taskWait();
}

bool Factorise::run(Numeric& num) {
  HIPO_CLOCK_CREATE;

  // Reuse the memory of the previous factorisation held by num (if any): the
  // per-supernode swaps and 2x2 pivots are rewritten (and zeroed) in place by
  // each supernode, total_reg is zeroed here, so the values are the same as
  // with fresh vectors.
  total_reg_ = std::move(num.total_reg_);
  swaps_ = std::move(num.swaps_);
  pivot_2x2_ = std::move(num.pivot_2x2_);

  total_reg_.assign(n_, 0.0);

  // allocate space
  schur_contribution_.resize(S_.sn());
  swaps_.resize(S_.sn());
  pivot_2x2_.resize(S_.sn());

  // This should actually allocate only the first time, then sn_columns_ reuses
  // the memory of previous factorisations.
  sn_columns_.resize(S_.sn());

  if (FH_opt_.parallel_tree) {
    processTreeParallel();
  } else {
    processTreeSerial();
  }

  if (flag_stop_.load(std::memory_order_relaxed)) {
    // give the memory back, so that num keeps vectors of the right shape
    num.total_reg_ = std::move(total_reg_);
    num.swaps_ = std::move(swaps_);
    num.pivot_2x2_ = std::move(pivot_2x2_);
    return true;
  }

  permuteVector(total_reg_, S_.iperm());

  // move factorisation to numerical object
  num.S_ = &S_;
  num.sn_columns_ = &sn_columns_;
  num.total_reg_ = std::move(total_reg_);
  num.swaps_ = std::move(swaps_);
  num.pivot_2x2_ = std::move(pivot_2x2_);
  num.data_ = &data_;
  num.options_ = &FH_opt_;

  if (num.prepare()) return true;

  HIPO_CLOCK_STOP(1, data_, kTimeFactorise);

  return false;
}

}  // namespace hipo
