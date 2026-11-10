#include "Numeric.h"

#include <algorithm>

#include "DataCollector.h"
#include "FactorHighsSettings.h"
#include "HybridSolveHandler.h"
#include "ReturnValues.h"
#include "Timing.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/VectorOperations.h"
#include "util/HighsCDouble.h"
#include "util/HighsRandom.h"

namespace hipo {

void Numeric::computeAnySwaps() {
  // compute which blocks of columns require swaps
  any_swaps_.resize(swaps_.size());
  const Int nb = options_->nb;
  for (Int sn = 0; sn < S_->sn(); ++sn) {
    const Int sn_start = S_->snStart(sn);
    const Int sn_size = S_->snStart(sn + 1) - sn_start;
    const Int n_blocks = (sn_size - 1) / nb + 1;
    char* any_swaps = any_swaps_.data() + sn_start;
    const Int* swaps = swaps_.data() + sn_start;
    std::fill_n(any_swaps, n_blocks, 0);

    for (Int j = 0; j < n_blocks; ++j) {
      const Int jb = std::min(nb, sn_size - nb * j);
      for (Int i = 0; i < jb; ++i) {
        if (swaps[nb * j + i] != i) {
          any_swaps[j] = 1;
          break;
        }
      }
    }
  }
}

Int Numeric::prepare() {
  if (!sn_columns_ || !S_ || !data_ || !options_) return kRetInvalidPointer;
  // The solve handler depends only on the symbolic factorisation, the options
  // and references to the factors (whose storage is kept between
  // factorisations): rebuild it only if one of these changed.
  const bool reuse = SH_ && SH_symbolic_id_ == S_->id() &&
                     SH_key_[0] == S_ && SH_key_[1] == sn_columns_ &&
                     SH_key_[2] == data_ &&
                     SH_parallel_[0] == options_->parallel_forward &&
                     SH_parallel_[1] == options_->parallel_backward;
  if (!reuse) {
    SH_.reset(new HybridSolveHandler(*S_, *sn_columns_, swaps_, any_swaps_,
                                     pivot_2x2_, *data_, *options_));
    if (!SH_) return kRetGeneric;
    SH_symbolic_id_ = S_->id();
    SH_key_[0] = S_;
    SH_key_[1] = sn_columns_;
    SH_key_[2] = data_;
    SH_parallel_[0] = options_->parallel_forward;
    SH_parallel_[1] = options_->parallel_backward;
  }
  if (options_->pivoting && !any_swaps_ready_) computeAnySwaps();
  return kRetOk;
}

// Same as permuteVectorInverse / permuteVector, with a thread-local copy of x
// instead of a fresh n-sized allocation per call (a solve performs two).
static std::vector<double>& permuteScratchBuffer() {
  thread_local std::vector<double> temp;
  return temp;
}

static void permuteInverseScratch(double* x, const std::vector<Int>& iperm) {
  std::vector<double>& temp = permuteScratchBuffer();
  const Int n = iperm.size();
  temp.assign(x, x + n);
  for (Int i = 0; i < n; ++i) x[iperm[i]] = temp[i];
}

static void permuteScratch(double* x, const std::vector<Int>& perm) {
  std::vector<double>& temp = permuteScratchBuffer();
  const Int n = perm.size();
  temp.assign(x, x + n);
  for (Int i = 0; i < n; ++i) x[i] = temp[perm[i]];
}

Int Numeric::solve(double* x) const {
  // Return the number of solves performed

  if (!SH_) return kRetGeneric;

  HIPO_CLOCK_CREATE;

  // permute rhs
  HIPO_CLOCK_START(2);
  permuteInverseScratch(x, S_->iperm());
  HIPO_CLOCK_STOP(2, *data_, kTimeSolvePrepare);

  // solve
  HIPO_CLOCK_START(2);
  SH_->forwardDiagSolve(x);
  SH_->backwardSolve(x);
  HIPO_CLOCK_STOP(2, *data_, kTimeSolveSolve);

  // unpermute solution
  HIPO_CLOCK_START(2);
  permuteScratch(x, S_->iperm());
  HIPO_CLOCK_STOP(2, *data_, kTimeSolvePrepare);

  HIPO_CLOCK_STOP(1, *data_, kTimeSolve);
  return kRetOk;
}

Int Numeric::solvePermuted(double* x) const {
  // Same as solve, for a rhs already permuted with iperm (x[iperm[i]] holds
  // entry i); the solution is returned in the same permuted order.
  if (!SH_) return kRetGeneric;

  HIPO_CLOCK_CREATE;
  HIPO_CLOCK_START(2);
  SH_->forwardDiagSolve(x);
  SH_->backwardSolve(x);
  HIPO_CLOCK_STOP(2, *data_, kTimeSolveSolve);

  HIPO_CLOCK_STOP(1, *data_, kTimeSolve);
  return kRetOk;
}

Int Numeric::forwardSolve(double* x) const {
  if (!SH_) return kRetGeneric;
  permuteInverseScratch(x, S_->iperm());
  SH_->forwardSolve(x);
  return kRetOk;
}
Int Numeric::diagSolve(double* x) const {
  if (!SH_) return kRetGeneric;
  SH_->diagSolve(x);
  return kRetOk;
}
Int Numeric::backwardSolve(double* x) const {
  if (!SH_) return kRetGeneric;
  SH_->backwardSolve(x);
  permuteScratch(x, S_->iperm());
  return kRetOk;
}

#define SOLVE_MULTIPLE(f)                                        \
  if (k == 1)                                                    \
    return f(x);                                                 \
  else {                                                         \
    highs::parallel::TaskGroup tg;                               \
    const Int n = S_->size();                                    \
    std::atomic<bool> fail{false};                               \
    for (Int i = 0; i < k; ++i) {                                \
      tg.spawn([=, &fail]() {                                    \
        Int status = f(&x[i * n]);                               \
        if (status) fail.store(true, std::memory_order_relaxed); \
      });                                                        \
    }                                                            \
    tg.taskWait();                                               \
    return fail;                                                 \
  }

Int Numeric::solve(double* x, Int k) const { SOLVE_MULTIPLE(solve); }
Int Numeric::forwardSolve(double* x, Int k) const {
  SOLVE_MULTIPLE(forwardSolve);
}
Int Numeric::diagSolve(double* x, Int k) const { SOLVE_MULTIPLE(diagSolve); }
Int Numeric::backwardSolve(double* x, Int k) const {
  SOLVE_MULTIPLE(backwardSolve);
}

void Numeric::getReg(double* reg) {
  std::memcpy(reg, total_reg_.data(), total_reg_.size() * sizeof(double));
}

void Numeric::inertia(Int& pos, Int& neg, Int& zero, double tol) const {
  if (!SH_) return;
  SH_->inertia(pos, neg, zero, tol);
}

}  // namespace hipo