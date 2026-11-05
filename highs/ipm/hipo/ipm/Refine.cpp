#include "Solver.h"

#include <algorithm>

#include "parallel/HighsParallel.h"

// Iterative refinement on the 6x6 system

namespace hipo {

void Solver::refine(NewtonDir& delta, double tol, Int max_iter) {
  Clock clock;

  // work space kept between calls: correction is cleared before each use,
  // temp is overwritten
  NewtonDir& correction = refine_correction_;
  NewtonDir& temp = refine_temp_;
  if (static_cast<Int>(temp.x.size()) != n_ ||
      static_cast<Int>(temp.y.size()) != m_) {
    correction = NewtonDir(m_, n_);
    temp = NewtonDir(m_, n_);
  }

  // Parallel residuals/omega only pay off when a factorisation is much more
  // expensive than a pass over A (otherwise iterations are short and the idle
  // threads' spinning outweighs the gain)
  it_->refine_factor_heavy =
      LS_->flops() >= kParallelRefineMinFlopsPerNnz * model_.A().numNz();

  // columns with finite bounds, for the bound blocks of computeOmega
  if (!it_->bound_cols_valid) {
    it_->lb_cols.clear();
    it_->ub_cols.clear();
    for (Int j = 0; j < n_; ++j) {
      if (model_.hasLb(j)) it_->lb_cols.push_back(j);
      if (model_.hasUb(j)) it_->ub_cols.push_back(j);
    }
    it_->bound_cols_valid = true;
  }

  // compute the residuals of the linear system in it_->ires
  clock.start();
  it_->residuals6x6(delta);
  info_.times[kRefinementResTime] += clock.stop();

  // finiteness of delta from the pass of residuals6x6 (when it computed it),
  // for solveNewtonSystem
  const bool stats = it_->dir_stats_valid;
  refine_dir_finite_ = stats ? (it_->dir_finite ? 1 : 0) : -1;

  clock.start();
  double omega = computeOmega(delta);
  info_.times[kRefinementOmegaTime] += clock.stop();

  double old_omega{};

  for (Int iter = 0; iter < max_iter; ++iter) {
    if (omega < tol) break;

    // solve6x6 overwrites every entry of correction when it succeeds and
    // none when it fails; then correction is zero, as when it was cleared
    // before the solve
    solve6x6(correction, it_->ires);
    if (info_.error) correction.clear();

    // temp = delta + correction (same values as copy and add), elementwise
    it_->forBlocks(n_, [&](Int begin, Int end) {
      for (Int i = begin; i < end; ++i) {
        temp.x[i] = delta.x[i] + correction.x[i];
        temp.xl[i] = delta.xl[i] + correction.xl[i];
        temp.xu[i] = delta.xu[i] + correction.xu[i];
        temp.zl[i] = delta.zl[i] + correction.zl[i];
        temp.zu[i] = delta.zu[i] + correction.zu[i];
      }
    });
    it_->forBlocks(m_, [&](Int begin, Int end) {
      for (Int i = begin; i < end; ++i)
        temp.y[i] = delta.y[i] + correction.y[i];
    });

    clock.start();
    it_->residuals6x6(temp);
    info_.times[kRefinementResTime] += clock.stop();
    const int temp_finite =
        it_->dir_stats_valid ? (it_->dir_finite ? 1 : 0) : -1;

    old_omega = omega;

    // The step is rejected as soon as omega(temp) >= old_omega is certain, so
    // computeOmega may stop early: its value is then only used for that test
    clock.start();
    omega = computeOmega(temp, old_omega);
    info_.times[kRefinementOmegaTime] += clock.stop();

    if (omega < old_omega) {
      // delta = temp; temp is overwritten before its next use
      delta.swap(temp);
      refine_dir_finite_ = temp_finite;
    } else {
      omega = old_omega;
      break;
    }
  }

  // save worst residual seen in this ipm iteration
  it_->data.back().omega = std::max(it_->data.back().omega, omega);
}

double Solver::refineTol() const {
  // Inexact Newton: the direction only needs a backward error that is small
  // compared with how far the iterate still is from convergence. Tolerance
  // kRefineForcing * max(pinf, dinf, gap), clamped to [kRefineTol,
  // kRefineTolMax]; near convergence it tightens to kRefineTol.
  //
  // Full refinement (kRefineTol) where the directions are fragile or cheap:
  // - the first iteration, and after a short step (bad iteration);
  // - near a linear-solver breakdown (window of inaccurate iterations) and
  //   after a breakdown retry, where the directions are those of a more
  //   regularised system and refinement against the true system is needed;
  // - when the previous iteration's refinement did not reach kRefineTolMax
  //   (ill-conditioned KKT system);
  // - when the factorisation is cheap compared with a pass over A: there a
  //   refinement step costs little, and the small instances in this class
  //   have fragile (chaotic) stall tails.
  if (iter_ <= 1 || it_->bad_iter_ > 0) return kRefineTol;
  if (!it_->refine_factor_heavy) return kRefineTol;
  if (breakdown_iter_ > 0 || breakdown_retries_ > 0) return kRefineTol;
  const std::vector<IpmIterData>& rec = it_->data.record;
  if (rec.size() >= 2 && rec[rec.size() - 2].omega > kRefineTolMax)
    return kRefineTol;

  const double measure = std::max({it_->pinf, it_->dinf, it_->pdgap});
  return std::max(kRefineTol, std::min(kRefineTolMax, kRefineForcing * measure));
}

// Replace omega by max(omega, num / den), skipping the division when its
// result certainly cannot exceed omega (the maximum rarely increases, and the
// divisions dominate the cost of computeOmega). The result is the same as
// always dividing: rounding is monotone, so fl(num/den) > omega implies
// num > omega*den (exactly) > fl(fl(omega*den)*c), c = 1 - 2^-50, as long as
// omega*den is in the normal range (p >= 1e-290). An overflow of omega*den to
// inf implies num/den < omega. A NaN in num or p leads to the division.
static inline void maxQuotient(double& omega, double num, double den) {
  const double p = omega * den * (1.0 - 8.8817841970012523233890533447265625e-16);
  if (!(num < p) || p < 1e-290) omega = std::max(omega, num / den);
}

static void updateOmega(double tau, double& omega1, double& omega2, double num,
                        double den1, double den2, double den3) {
  if (den1 + den2 > tau) {
    maxQuotient(omega1, num, den1 + den2);
  } else {
    maxQuotient(omega2, num, den1 + den3);
  }
}

double Solver::computeOmega(const NewtonDir& delta, double stop_at) const {
  // Evaluate iterative refinement progress. Based on "Solving sparse linear
  // systems with sparse backward error", Arioli, Demmel, Duff.

  // |A| * |dx| and |A^T| * |dy| are computed by residuals6x6 in its pass over
  // A. If it was not called just before on this direction, compute them here.
  const bool from_residuals = it_->abs_prod_dir == &delta;
  if (!from_residuals) {
    it_->abs_prod_A.assign(m_, 0.0);
    it_->abs_prod_At.assign(n_, 0.0);
    for (Int col = 0; col < n_; ++col) {
      for (Int el = model_.A().start_[col]; el < model_.A().start_[col + 1];
           ++el) {
        Int row = model_.A().index_[el];
        double val = model_.A().value_[el];
        it_->abs_prod_A[row] += std::abs(val) * std::abs(delta.x[col]);
        it_->abs_prod_At[col] += std::abs(val) * std::abs(delta.y[row]);
      }
    }
  }
  // the products are valid for one call only
  it_->abs_prod_dir = nullptr;
  const std::vector<double>& abs_prod_A = it_->abs_prod_A;
  const std::vector<double>& abs_prod_At = it_->abs_prod_At;

  double inf_norm_delta{};
  if (from_residuals && it_->dir_stats_valid) {
    // computed by residuals6x6 in its pass over delta
    inf_norm_delta = it_->dir_norm;
  } else {
    inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.x));
    inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.xl));
    inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.xu));
    inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.y));
    inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.zl));
    inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.zu));
  }

  // rhs is in it_->res
  // residual of linear system is in it_->ires

  // tau_i =
  // tau_const * (inf_norm_rows(big 6x6 matrix)_i * inf_norm_delta + |rhs_i|)

  const double tau_const = 1000.0 * (5 * n_ + m_) * 1e-16;
  double omega_1{}, omega_2{};

  assert(it_->Rd || m_ == 0);

  // First block on rows [begin, end)
  auto row_part = [&](Int begin, Int end, double& o1, double& o2) {
    double w1 = o1, w2 = o2;
    for (Int i = begin; i < end; ++i) {
      const double tau =
          tau_const * (std::max(model_.infNormRows(i), std::abs(it_->Rd[i])) *
                           inf_norm_delta +
                       std::abs(it_->res.r1[i]));
      updateOmega(
          tau, w1, w2,
          // numerator
          std::abs(it_->ires.r1[i]),
          // denominators
          abs_prod_A[i] + std::abs(it_->Rd[i]) * std::abs(delta.y[i]),
          std::abs(it_->res.r1[i]),
          (model_.oneNormRows(i) + std::abs(it_->Rd[i])) * inf_norm_delta);
    }
    o1 = w1;
    o2 = w2;
  };

  // Blocks two to six on columns [begin, end)
  auto col_part = [&](Int begin, Int end, double& o1, double& o2) {
    double w1 = o1, w2 = o2;
    // The bound blocks run over the columns in [begin, end) with that bound
    const std::vector<Int>& lb = it_->lb_cols;
    const std::vector<Int>& ub = it_->ub_cols;
    const Int* lb_first =
        std::lower_bound(lb.data(), lb.data() + lb.size(), begin);
    const Int* lb_last =
        std::lower_bound(lb_first, lb.data() + lb.size(), end);
    const Int* ub_first =
        std::lower_bound(ub.data(), ub.data() + ub.size(), begin);
    const Int* ub_last =
        std::lower_bound(ub_first, ub.data() + ub.size(), end);

    // Second block
    for (const Int* p = lb_first; p < lb_last; ++p) {
      const Int i = *p;
      const double tau =
          tau_const * (1.0 * inf_norm_delta + std::abs(it_->res.r2[i]));
      updateOmega(tau, w1, w2,
                  // numerator
                  std::abs(it_->ires.r2[i]),
                  // denominators
                  std::abs(delta.x[i]) + std::abs(delta.xl[i]),
                  std::abs(it_->res.r2[i]), 2 * inf_norm_delta);
    }

    // Third block
    for (const Int* p = ub_first; p < ub_last; ++p) {
      const Int i = *p;
      const double tau =
          tau_const * (1.0 * inf_norm_delta + std::abs(it_->res.r3[i]));
      updateOmega(tau, w1, w2,
                  // numerator
                  std::abs(it_->ires.r3[i]),
                  // denominators
                  std::abs(delta.x[i]) + std::abs(delta.xu[i]),
                  std::abs(it_->res.r3[i]), 2 * inf_norm_delta);
    }

    // Fourth block
    for (Int i = begin; i < end; ++i) {
      double reg_p = it_->Rp ? it_->Rp[i] : regul_.primal;

      const double tau =
          tau_const *
          (std::max(std::max(model_.infNormCols(i), 1.0), std::abs(reg_p)) *
               inf_norm_delta +
           std::abs(it_->res.r4[i]));

      double denom1 = abs_prod_At[i];
      // delta.zl (delta.zu) is zero where there is no lower (upper) bound
      // (see Solver::recoverDirection), and adding +0 leaves denom1 unchanged
      denom1 += std::abs(delta.zl[i]);
      denom1 += std::abs(delta.zu[i]);
      denom1 += std::abs(reg_p) * std::abs(delta.x[i]);

      updateOmega(tau, w1, w2,
                  // numerator
                  std::abs(it_->ires.r4[i]),
                  // denominators
                  denom1, std::abs(it_->res.r4[i]),
                  (model_.oneNormCols(i) + 2 + std::abs(reg_p)) * inf_norm_delta);
    }

    // Fifth block
    for (const Int* p = lb_first; p < lb_last; ++p) {
      const Int i = *p;
      const double tau =
          tau_const * (std::max(std::abs(it_->xl[i]), std::abs(it_->zl[i])) *
                           inf_norm_delta +
                       std::abs(it_->res.r5[i]));

      updateOmega(
          tau, w1, w2,
          // numerator
          std::abs(it_->ires.r5[i]),
          // denominators
          std::abs(it_->zl[i]) * std::abs(delta.xl[i]) +
              std::abs(it_->xl[i]) * std::abs(delta.zl[i]),
          std::abs(it_->res.r5[i]),
          (std::abs(it_->zl[i]) + std::abs(it_->xl[i])) * inf_norm_delta);
    }

    // Sixth block
    for (const Int* p = ub_first; p < ub_last; ++p) {
      const Int i = *p;
      const double tau =
          tau_const * (std::max(std::abs(it_->xu[i]), std::abs(it_->zu[i])) *
                           inf_norm_delta +
                       std::abs(it_->res.r6[i]));

      updateOmega(
          tau, w1, w2,
          // numerator
          std::abs(it_->ires.r6[i]),
          // denominators
          std::abs(it_->zu[i]) * std::abs(delta.xu[i]) +
              std::abs(it_->xu[i]) * std::abs(delta.zu[i]),
          std::abs(it_->res.r6[i]),
          (std::abs(it_->zu[i]) + std::abs(it_->xu[i])) * inf_norm_delta);
    }
    o1 = w1;
    o2 = w2;
  };

  if (!it_->parallelRefine()) {
    // Same blocks as the parallel path, in order. omega_1 and omega_2 only
    // grow and floating point addition is monotone, so a partial sum
    // omega_1 + omega_2 >= stop_at proves that the full one is >= stop_at.
    for (Int begin = 0; begin < m_; begin += kParallelRefineBlock) {
      row_part(begin, std::min(m_, begin + kParallelRefineBlock), omega_1,
               omega_2);
      if (omega_1 + omega_2 >= stop_at) return omega_1 + omega_2;
    }
    for (Int begin = 0; begin < n_; begin += kParallelRefineBlock) {
      col_part(begin, std::min(n_, begin + kParallelRefineBlock), omega_1,
               omega_2);
      if (omega_1 + omega_2 >= stop_at) return omega_1 + omega_2;
    }
  } else {
    // fixed blocks; omega_1 and omega_2 are maxima, so the result does not
    // depend on the blocks or on the number of threads
    const Int col_blocks = (n_ + kParallelRefineBlock - 1) / kParallelRefineBlock;
    const Int row_blocks = (m_ + kParallelRefineBlock - 1) / kParallelRefineBlock;
    std::vector<double> part_1(col_blocks + row_blocks, 0.0);
    std::vector<double> part_2(col_blocks + row_blocks, 0.0);
    highs::parallel::for_each(
        0, col_blocks + row_blocks,
        [&](Int start, Int end) {
          for (Int block = start; block < end; ++block) {
            if (block < col_blocks) {
              const Int begin = block * kParallelRefineBlock;
              col_part(begin, std::min(n_, begin + kParallelRefineBlock),
                       part_1[block], part_2[block]);
            } else {
              const Int begin = (block - col_blocks) * kParallelRefineBlock;
              row_part(begin, std::min(m_, begin + kParallelRefineBlock),
                       part_1[block], part_2[block]);
            }
          }
        },
        1);
    for (Int block = 0; block < col_blocks + row_blocks; ++block) {
      omega_1 = std::max(omega_1, part_1[block]);
      omega_2 = std::max(omega_2, part_2[block]);
    }
  }

  return omega_1 + omega_2;
}

}  // namespace hipo