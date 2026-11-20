#ifndef HIPO_ITERATE_H
#define HIPO_ITERATE_H

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "Info.h"
#include "IpmData.h"
#include "LinearSolver.h"
#include "Model.h"
#include "Parameters.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "parallel/HighsParallel.h"

namespace hipo {

// Holds the Newton direction Delta(x,y,xl,xu,zl,zu)
struct NewtonDir {
  std::vector<double> x{};
  std::vector<double> y{};
  std::vector<double> xl{};
  std::vector<double> xu{};
  std::vector<double> zl{};
  std::vector<double> zu{};

  NewtonDir(Int m, Int n);
  void clear();
  void add(const NewtonDir& d);
  // *this = a + b (same values as *this = a; add(b)); sizes must match
  void setSum(const NewtonDir& a, const NewtonDir& b);
  void swap(NewtonDir& d);
};

struct Residuals {
  std::vector<double> r1, r2, r3, r4, r5, r6;
};

struct Iterate {
  Model& model;
  Info& info;
  IpmData data;
  std::vector<double> x, xl, xu, y, zl, zu;
  Residuals res;
  NewtonDir delta;
  double pobj, dobj, pinf, dinf, pdgap;
  double mu;
  std::vector<double> scaling;
  double best_mu;
  const Regularisation& regul;
  std::vector<double> total_reg;
  double* Rp;
  double* Rd;
  Residuals ires;  // residuals for iterative refinement

  // By-products of residuals6x6, used by Solver::computeOmega for the same
  // direction: |A|*|dx| and |A^T|*|dy|.
  std::vector<double> abs_prod_A, abs_prod_At;
  const NewtonDir* abs_prod_dir = nullptr;
  // Also by-products of residuals6x6 (parallel path, LP only; dir_stats_valid
  // says whether they were computed by the last call): the infinity norm of
  // the direction (the same value as the maximum of infNorm over the blocks,
  // as infNorm skips NaNs), and whether every entry of the direction is
  // finite.
  bool dir_stats_valid = false;
  bool dir_finite = true;
  double dir_norm = 0.0;
  // per block of residuals6x6Parallel: dir norm and finiteness
  std::vector<double> blk_norms_;
  std::vector<char> blk_finite_;

  // Infinity norm and finiteness of the direction *pre_dir, taken by the pass
  // that wrote it (Solver::recoverDirection, the trial direction of
  // Solver::refine), so that residuals6x6 and the backward error can be
  // computed in one pass (residualsOmegaParallel). nullptr: not known.
  const NewtonDir* pre_dir = nullptr;
  double pre_norm = 0.0;
  bool pre_finite = true;
  std::vector<double> pre_blk_norm_;
  std::vector<char> pre_blk_finite_;
  // per block of residualsOmegaParallel: the two backward error maxima
  std::vector<double> omega_blk_;

  // res7 of a right-hand side, built by the pass that wrote that right-hand
  // side (residual56, Solver::residualsMcc, residualsOmegaParallel with
  // build_res7) while its entries are in cache, with the expressions of
  // residual7. Valid for *res7_pre_for only; the next Solver::solve2x2 uses it
  // instead of calling residual7 and resets res7_pre_for. nullptr: not built.
  std::vector<double> res7_pre;
  const Residuals* res7_pre_for = nullptr;
  // residualCols also builds res7_pre for ires (set by residualsOmegaParallel)
  bool res7_fuse = false;

  // Columns with a finite lower/upper bound, in increasing order, built by the
  // first Solver::refine for Solver::computeOmega. Which bounds are finite does
  // not change during the iterations (Model::adjustFreeVars and resetBounds
  // move finite bounds of free columns to other finite values).
  std::vector<Int> lb_cols, ub_cols;
  bool bound_cols_valid = false;

  // Row-wise copy of A, for the parallel residuals (rows in fixed blocks)
  std::vector<HighsInt> At_start_, At_index_;
  std::vector<double> At_value_;

  // statistics for stagnation
  Int bad_iter_{};
  // true if the last stagnation test fired only because of short steps
  bool stagnation_short_steps_only_{};
  double largest_dx_x_{}, largest_dy_y_{};
  double best_pinf_ = kHighsInf, best_dinf_ = kHighsInf;

  double best_violation = kHighsInf;
  double best_excess = kHighsInf;
  Int best_iter = -1;
  std::vector<double> best_x, best_xl, best_xu, best_y, best_zl, best_zu;
  // The current iterate is the best one and has not been copied: best_x, ...
  // hold stale values (spare storage). The next makeStepAndIndicators writes
  // the new point into them and swaps, so the current point becomes best_*
  // without a copy; any other change of the current iterate, and any reader
  // of best_*, calls settleBest() first, which copies.
  bool best_pending_ = false;
  void settleBest();
  // makeStepAndIndicators with best_pending_: swap the current point into
  // best_* (sizing the spare buffers); the step then reads the old point from
  // best_* and writes the new one into x, ...
  void rotateBest();
  // set by makeStepAndIndicators: the old point is in best_*
  bool step_from_best_ = false;

  // copy of the best iterate taken by saveFallback
  double fallback_violation = kHighsInf;
  double fallback_excess = kHighsInf;
  Int fallback_iter = -1;
  std::vector<double> fallback_x, fallback_xl, fallback_xu, fallback_y,
      fallback_zl, fallback_zu;

  // ===================================================================================
  // Functions to construct, clear and check for nan or inf
  // ===================================================================================
  Iterate(Model& model_input, Info& info_input, Regularisation& r);

  // clear existing data
  void clearIter();
  void clearRes();
  void clearDir();
  void clearIres();

  // check if any component is nan or infinite
  bool isNan() const;
  bool isInf() const;
  bool isResNan() const;
  bool isResInf() const;
  bool isDirNan(const NewtonDir& d) const;
  bool isDirInf(const NewtonDir& d) const;
  // false iff isDirNan(d) || isDirInf(d), in one pass per vector
  bool isDirFinite(const NewtonDir& d) const;
  // no nan or inf in the iterate
  bool isFinite() const;
  // a component of xl, xu, zl, zu with a finite bound is negative
  bool hasNegativeComponent() const;

  // ===================================================================================
  // makeStep, residual1234, computeMu and indicators in one pass over the
  // columns (LP only; QP calls the separate functions). Same expressions,
  // same summation order: bitwise identical results. It also records
  // isFinite() and hasNegativeComponent() of the new iterate, which the next
  // checkIterate takes once instead of two more passes (step_checks_valid).
  // ===================================================================================
  void makeStepAndIndicators(double alpha_primal, double alpha_dual);
  // The same with parallelLarge(): the elementwise and order-free work over
  // fixed row / column blocks in parallel, the ordered sums (b'y, mu, c'x,
  // dual objective) in one serial pass in index order, alongside A * x.
  void makeStepAndIndicatorsParallel(double alpha_primal, double alpha_dual);
  bool step_checks_valid = false;
  bool step_finite = true;
  bool step_negative = false;

  // By-products of makeStepAndIndicators for the next prepareIter, valid for
  // the iterate it made only (invalidateStepCache on any other change):
  // - scaling_next: computeScaling() of the new iterate, when computeScaling
  //   would run serially (computed in the column loop, same expressions);
  // - step_dx_x_max / step_dy_y_max: the largest finite |dx_i / x_i| and
  //   |dy_i / y_i| of stagnation();
  // - absorbed_diag: diagonal of A Theta A^T of Solver::checkAbsorbedRows, if
  //   absorbed_armed (set by the solver), from the same pass over A as res4.
  std::vector<double> scaling_next;
  bool scaling_next_valid = false;
  double step_dx_x_max = 0.0, step_dy_y_max = 0.0;
  bool step_ratios_valid = false;
  bool absorbed_armed = false;
  std::vector<double> absorbed_diag;
  bool absorbed_diag_valid = false;
  void invalidateStepCache() {
    scaling_next_valid = false;
    step_ratios_valid = false;
    absorbed_diag_valid = false;
  }
  // computeScaling() from scaling_next (when valid)
  void useScalingNext();

  // min / max theta and the complementarity products are only read by the
  // debug log; skip their passes when it is off.
  bool diagnostics = true;

  // ===================================================================================
  // Compute:
  //  mu = \sum xl(i) * zl(i) + \sum xu(j) * zu(j)
  // for variables: i with a finite lower bound
  //                j with a finite upper bound
  // ===================================================================================
  void computeMu();

  // ===================================================================================
  // Compute diagonal scaling Theta^{-1}
  //  Theta^{-1}_{ii} = zl(i) / xl(i) + zu(i) / xu(i)
  // Theta^{-1} only considers the terms above if the corresponding upper/lower
  // bound is finite.
  // ===================================================================================
  void computeScaling();
  // min / max theta of the trace and debug log (diagnostics only)
  void scalingDiagnostics();
  // whether computeScaling runs over a single block (serially)
  bool scalingSerial() const;

  // ===================================================================================
  // Compute convergence indicators
  // - primal and dual objectives, and primal-dual relative gap
  // - primal and dual infeasibilities (either scaled or unscaled)
  // - complementairy products
  // ===================================================================================
  void indicators();

  // objectives
  void primalObj();
  void dualObj();
  void pdGap();

  // infeasibilities
  void primalInfeas();
  void dualInfeas();
  void primalInfeasUnscaled();
  void dualInfeasUnscaled();
  double infeasAfterDropping() const;

  // complementarity products
  void products();

  // ===================================================================================
  // Compute:
  //  res1 = rhs - A * x
  //  res2 = lower - x + xl
  //  res3 = upper - x - xu
  //  res4 = c - A^T * y - zl + zu + Q * x
  // Components of residuals 2,3 are set to zero if the corresponding
  // upper/lower bound is not finite.
  // ===================================================================================
  void residual1234();

  // ===================================================================================
  // Compute:
  //  res5 = sigma * mu * e - Xl * Zl * e
  //  res6 = sigma * mu * e - Xu * Zu * e
  // Components of residuals 5,6 are set to zero if the corresponding
  // upper/lower bound is not finite.
  // ===================================================================================
  void residual56(double sigma);

  // ===================================================================================
  // Compute:
  //  res7 = res4 - Xl^{-1} * (res5 + Zl * res2) + Xu^{-1} * (res6 - Zu * res3)
  // (the computation of res7 takes into account only the components for which
  // the correspoding upper/lower bounds are finite)
  // ===================================================================================
  void residual7(const Residuals& r, std::vector<double>& res7) const;
  // the entries [begin, end) of residual7, stored at res7[i]
  void residual7Range(const Residuals& r, double* res7, Int begin,
                      Int end) const;

  // ===================================================================================
  // Compute:
  //  res8 = res1 + A * Theta * res7
  // ===================================================================================
  // res8 and temp are work space of the caller (temp = Theta * res7)
  void residual8(const Residuals& r, const std::vector<double>& res7,
                 std::vector<double>& res8, std::vector<double>& temp);

  // Build At_start_, At_index_, At_value_ if not built yet
  void buildRowCopy();

  // y = y0 + alpha * A * v, row by row over fixed blocks of rows in parallel.
  // Same values as y = y0; A.alphaProductPlusY(alpha, v, y): the rows of the
  // row-wise copy hold their entries in increasing column order, the order in
  // which the column-wise product adds them.
  void productRowsParallel(double alpha, const std::vector<double>& v,
                           const std::vector<double>& y0,
                           std::vector<double>& y);

  // ===================================================================================
  // Construct a complementary point (x,y,z), such that for each j, either xj is
  // at one of the bounds (lower or upper), or zj is zero.
  // ===================================================================================
  void dropToComplementarity(std::vector<double>& x_cmp,
                             std::vector<double>& y_cmp,
                             std::vector<double>& z_cmp) const;

  void finalResiduals() const;

  // ===================================================================================
  // Compute residual of 6x6 linear system for iterative refinement.
  // In the same pass over A, compute abs_prod_A and abs_prod_At for
  // Solver::computeOmega.
  // ===================================================================================
  void residuals6x6(const NewtonDir& d);

  // Whether residuals6x6 and Solver::computeOmega run over fixed blocks in
  // parallel. Results are bitwise identical to the serial code.
  // Also on factor-light models with nnz(A) >= kParallelNEMinNnz (off with
  // HIPO_PARVEC_LIGHT=0).
  bool parallelRefine() const;
  bool refine_factor_heavy = false;

  // Grain of the parallel vector passes over `blocks` fixed blocks. Factor-
  // heavy models: one task per block. Factor-light models: at most about
  // kParallelVecLightTasks tasks (HIPO_PARVEC_THREADS=N overrides, never
  // above the thread count), so only a few workers are woken and spin
  // between the short passes. Blocks are fixed, so results are bitwise
  // identical for any grain.
  Int parvecGrain(Int blocks) const;

  // Whether the products with A of makeStepAndIndicators and residual8 run
  // over fixed row/column blocks in parallel: only on the normal equations
  // path (set by Solver::solve2x2), with parallelRefine() and a large A, where
  // one product costs milliseconds. Results are bitwise identical to the
  // serial code.
  bool parallelNE() const;
  bool normal_eq = false;

  // Whether the per-iteration tails over n and m (makeStepAndIndicators'
  // column and row passes and both products with A, the step to boundary)
  // run over fixed blocks in parallel on either path: parallelRefine(), a
  // large A (nnz >= kParallelNEMinNnz) and n, m spanning at least two
  // blocks. Results are bitwise identical to the serial code.
  bool parallelLarge() const;
  void residuals6x6Parallel(const NewtonDir& d);

  // residuals6x6Parallel and the backward error of Solver::computeOmega in
  // one pass over fixed blocks, for an LP direction d whose infinity norm is
  // inf_norm_delta; returns omega. Same values, bit for bit, as
  // residuals6x6 followed by computeOmega.
  // Without parallelRefine() the blocks run in turn on this thread, and the
  // pass may stop as soon as the backward error is >= stop_at (the value
  // returned then is only good for that test, and ires is incomplete).
  // With build_res7, also builds res7_pre for ires (res7_pre_for = &ires
  // when the pass completes).
  double residualsOmegaParallel(const NewtonDir& d, double inf_norm_delta,
                                double stop_at = kHighsInf,
                                bool build_res7 = false);

  // The blocks of the backward error (Refine.cpp) on rows / columns
  // [begin, end); abs_A / abs_At hold |A|*|dx| / |A^T|*|dy| at index i - off.
  // o1, o2 are the running maxima.
  void omegaRows(const NewtonDir& d, double inf_norm_delta, Int begin,
                 Int end, const double* abs_A, Int off, double& o1,
                 double& o2) const;
  void omegaCols(const NewtonDir& d, double inf_norm_delta, Int begin,
                 Int end, const double* abs_At, Int off, double& o1,
                 double& o2) const;
  double omegaTauConst() const;

  // Columns / rows [begin, end) of residuals6x6Parallel: ires2-6 and
  // |A^T|*|dy| / ires1 and |A|*|dx|, the products stored at abs_out[i - off].
  void residualCols(const NewtonDir& d, Int begin, Int end, double* abs_out,
                    Int off);
  void residualRows(const NewtonDir& d, Int begin, Int end, double* abs_out,
                    Int off);

  // pre_blk_norm_ / pre_blk_finite_: blocks slots of 0 / true, filled by the
  // passes over the direction; preNormReduce takes their maxima / conjunction
  // into pre_norm / pre_finite and sets pre_dir = d.
  void preNormSlots(Int blocks);
  void preNormReduce(const NewtonDir* d);

  // Run f(begin, end) over [0, len): in fixed blocks of kParallelRefineBlock
  // entries in parallel when parallelRefine() holds and len spans at least
  // two blocks, otherwise once over the whole range. Only for elementwise
  // loops (entry i depends on entry i only): results are then bitwise
  // identical to the serial loop for any number of threads.
  template <typename F>
  void forBlocks(Int len, const F& f) const {
    if (len < 2 * kParallelRefineBlock || !parallelRefine()) {
      f(0, len);
      return;
    }
    const Int blocks = (len + kParallelRefineBlock - 1) / kParallelRefineBlock;
    highs::parallel::for_each(
        0, blocks,
        [&](Int start, Int end) {
          for (Int block = start; block < end; ++block) {
            const Int begin = block * kParallelRefineBlock;
            f(begin, std::min(len, begin + kParallelRefineBlock));
          }
        },
        parvecGrain(blocks));
  }

  void makeStep(double alpha_primal, double alpha_dual);

  void saveBest(double feas_tol, double opt_tol, Int iter);
  bool resetBest(Int iter);
  // keep a copy of the best iterate, and make that copy the best again
  void saveFallback();
  void restoreFallback();

  bool stagnation(std::stringstream& log_stream);

  void getReg(LinearSolver& LS, const std::string& nla);

  void assertConsistency(Int n, Int m) const;
};

}  // namespace hipo

#endif