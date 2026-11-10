#ifndef FACTORHIGHS_NUMERIC_H
#define FACTORHIGHS_NUMERIC_H

#include <memory>
#include <vector>

#include "DataCollector.h"
#include "FactorHighsOptions.h"
#include "SolveHandler.h"
#include "Symbolic.h"
#include "ipm/hipo/auxiliary/IntConfig.h"

// Numeric allows to perform solve, though a pointer to the numerical factor,
// that is stored in FHsolver. It also holds auxiliary data about swaps,
// pivots...

namespace hipo {

class Numeric {
  // columns of factorisation, stored by supernode
  const SnColumns* sn_columns_ = nullptr;

  // Per-supernode data, stored contiguously with one entry per column:
  // supernode sn owns the range starting at S_->snStart(sn).

  // swaps of columns for each supernode, ordered locally within a block
  std::vector<Int> swaps_{};

  // any_swaps_[snStart(sn) + j] indicates whether block j of columns of
  // supernode sn has any non-identical swap
  std::vector<char> any_swaps_{};
  // true if any_swaps_ was filled by the factorisation that produced swaps_
  bool any_swaps_ready_{false};

  std::vector<double> pivot_2x2_{};
  const Symbolic* S_;
  DataCollector* data_ = nullptr;
  const FHoptions* options_;
  std::unique_ptr<SolveHandler> SH_;
  // what SH_ was built from; it is reused while these do not change
  Int64 SH_symbolic_id_{-1};
  const void* SH_key_[3]{};
  bool SH_parallel_[2]{};

  friend class Factorise;

  // dynamic regularisation applied to the matrix
  std::vector<double> total_reg_{};

  // Storage kept between factorisations, so that Factorise does not allocate
  // and free it every time: the contributions of the supernodes (all empty
  // when a factorisation ends).
  std::vector<std::vector<double>> schur_contribution_{};
  // the regularisation of the previous factorisation, reused as the buffer
  // into which total_reg_ is permuted
  std::vector<double> total_reg_scratch_{};

  void computeAnySwaps();

 public:
  Int prepare();

  Int solve(double* x) const;
  Int solve(double* x, Int k) const;
  Int solvePermuted(double* x) const;

  Int forwardSolve(double* x) const;
  Int diagSolve(double* x) const;
  Int backwardSolve(double* x) const;

  Int forwardSolve(double* x, Int k) const;
  Int diagSolve(double* x, Int k) const;
  Int backwardSolve(double* x, Int k) const;

  void getReg(double* reg);
  void inertia(Int& pos, Int& neg, Int& zero, double tol) const;
};

}  // namespace hipo

#endif
