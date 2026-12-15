#include "Solver.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "UpLookingSolver.h"
#include "ipm/IpxWrapper.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "lp_data/HighsSolution.h"
#include "parallel/HighsParallel.h"

namespace hipo {

Int Solver::load(const HighsLp& lp, const HighsHessian& Q) {
  if (model_.init(lp, Q, options_.feasibility_tol,
                  options_.scaling_implied_bounds)) {
    logger_.printInfo("Error with model\n");
    return kErrorModel;
  }
  return kOk;
}

void Solver::chooseAllowedParallelism(const HighsOptions& Hoptions) {
  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
    options_.parallel[i] = ParallelType::kChoose;

  // set default based on option `parallel`
  options_.setParallel(ParallelTechnique::kAnalyse, ParallelType::kOn);
  options_.setParallel(ParallelTechnique::kOrderNE, ParallelType::kOn);
  options_.setParallel(ParallelTechnique::kOrderAS, ParallelType::kOn);
  if (Hoptions.parallel == kHighsOffString) {
    options_.setParallel(ParallelTechnique::kTree, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kNode, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kForwardSolve, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kDiagonalSolve, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kBackwardSolve, ParallelType::kOff);
  }

  // override with option `hipo_parallel_type`
  if (Hoptions.parallel == kHighsOnString) {
    if (Hoptions.hipo_parallel_type == kHipoTreeString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOn);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOff);
    } else if (Hoptions.hipo_parallel_type == kHipoNodeString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOff);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOn);
    } else if (Hoptions.hipo_parallel_type == kHipoBothString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOn);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOn);
    }
  }

  // override if threads is 1
  if (highs::parallel::num_threads() == 1) {
    for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
      options_.parallel[i] = ParallelType::kOff;
  }

  // override with option `hipo_parallel_force` or `hipo_parallel_forbid`
  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i) {
    bool force = testParallelBit(Hoptions.hipo_parallel_force, i);
    bool forbid = testParallelBit(Hoptions.hipo_parallel_forbid, i);
    if (force && forbid) continue;
    if (force) options_.parallel[i] = ParallelType::kOn;
    if (forbid) options_.parallel[i] = ParallelType::kOff;
  }
}

void Solver::setOptions(const HighsOptions& highs_options) {
  options_.display = highs_options.output_flag;
  options_.log_options = &highs_options.log_options;

  // Debug option is already considered through log_options.log_dev_level in
  // hipo::Logger::debug

  options_.timeless_log = highs_options.timeless_log;
  options_.feasibility_tol =
      std::min(highs_options.primal_feasibility_tolerance,
               highs_options.dual_feasibility_tolerance);
  options_.optimality_tol = highs_options.ipm_optimality_tolerance;
  options_.crossover_tol = highs_options.start_crossover_tolerance;

  if (highs_options.kkt_tolerance != kDefaultKktTolerance) {
    options_.feasibility_tol = highs_options.kkt_tolerance;
    options_.optimality_tol = 1e-1 * highs_options.kkt_tolerance;
    options_.crossover_tol = 1e-1 * highs_options.kkt_tolerance;
  }

  // hipo uses same timer as highs, so it is fine to pass the same time limit
  options_.time_limit = highs_options.time_limit;

  options_.max_iter = highs_options.ipm_iteration_limit;
  options_.crossover = highs_options.run_crossover;
  options_.stop_if_no_memory = highs_options.hipo_stop_if_no_memory;
  options_.nla = highs_options.hipo_system;
  options_.ordering = highs_options.hipo_ordering;
  options_.factor = highs_options.hipo_factor;
  options_.block_size = highs_options.hipo_block_size;
  options_.scaling_implied_bounds =
      highs_options.hipo_scaling_implied_bounds;
  options_.random_seed = highs_options.random_seed + 42;
  chooseAllowedParallelism(highs_options);

  options_orig_ = options_;
  Hoptions_ = highs_options;
  resetOptions();
}

void Solver::resetOptions() {
  options_ = options_orig_;
  if (options_.display) logger_.setOptions(options_.log_options);
  control_.setOptions(options_);
}
void Solver::setCallback(HighsCallback& callback) {
  control_.setCallback(callback);
}
void Solver::setTimer(const HighsTimer& timer) { control_.setTimer(timer); }

void Solver::reset() {
  m_ = model_.m();
  n_ = model_.n();

  info_ = Info{};

  info_.ipx_used = false;
  info_.m_solver = m_;
  info_.n_solver = n_;
  info_.m_original = model_.m_orig();
  info_.n_original = model_.n_orig();

  resetOptions();

  iter_ = 0;
  resetBreakdown();
  breakdown_retries_ = 0;
  dropping_bad_pivots_ = false;
  skip_ipm_handoff_ = false;
  stagnation_accepted_ = false;
  exit_certified_ = false;
  exit_cert_failed_ = false;
  absorbed_rows_found_ = false;
  absorbed_large_residual_ = true;
  alpha_primal_ = 0.0;
  alpha_dual_ = 0.0;
  sigma_ = 0.0;
  regul_ = Regularisation{};
  stall_pinf_.clear();
  stall_alpha_.clear();

  LS_.reset();
  it_.reset();
}

void Solver::solve() {
  doSolve();
  info_.ipm_iter = iter_;
  finaliseStatus();
  printSummary();
}

void Solver::doSolve() {
  if (!model_.ready()) {
    info_.error = kErrorModel;
    return;
  }

  if (!HighsTaskExecutor::isRunning()) {
    info_.error = kErrorScheduler;
    return;
  }

  reset();

  // iterate object needs to be initialised before potentially interrupting
  it_.reset(new Iterate(model_, info_, regul_));
  if (!it_) {
    info_.error = kErrorFailedAllocation;
    return;
  }
  it_->diagnostics = logger_.debug(1);

  if (checkInterrupt()) return;

  printInfo();

  runIpm();
  // A factorisation stopped by the time limit is reported by finaliseStatus
  if (errorOrInterrupt()) return;

  if (objectiveScaledRestartWanted()) {
    restartObjectiveScaled();
    runIpm();
    iter_ += iter_before_restart_;
    if (errorOrInterrupt()) return;
  }

  runIpx();
  if (errorOrInterrupt()) return;

  it_->finalResiduals();
}

void Solver::runIpm() {
  // After a speculative start on AS (FactorHighsSolver::chooseNla), the
  // choice of Newton system (or of AS ordering) is made as soon as NE analyse
  // (or the other AS orderings) has finished, at the latest at iteration
  // kNlaSpeculativeMaxIter or when the ipm stops. If it picks NE (or another
  // ordering), the ipm restarts from scratch on it.
  for (;;) {
    nla_restart_ = false;
    if (initialise()) {
      if (nla_restart_ || (pendingNla() && settleNla())) {
        restartFresh();
        continue;
      }
      return;
    }

    bool restart = false;
    while (iter_ < options_.max_iter) {
      if (FactorHighsSolver* fhs = pendingNla()) {
        if ((fhs->nlaReady() || iter_ >= kNlaSpeculativeMaxIter) &&
            settleNla()) {
          restart = true;
          break;
        }
      }
      if (prepareIter()) break;
      bool fail = predictor();
      for (Int pass = 0; !fail && pass < kGuardPasses && shortStepGuard();
           ++pass)
        fail = predictor();
      if (fail) break;
      if (correctors()) break;
      makeStep();
      printOutput();
    }
    // best_* in full from here on (polishDual, IPX and restarts change or
    // replace the current iterate)
    it_->settleBest();
    if (!restart && pendingNla()) restart = settleNla();
    if (!restart) break;
    restartFresh();
  }
  guard_cols_.clear();
  for (Int k = 0; k < kMaxDualPolish && !info_.error; ++k)
    if (!polishDual()) break;
  certifyOptimalExit();
}

void Solver::certifyOptimalExit() {
  // An optimal exit without crossover (normal exit, after the dual polish)
  // is declared optimal only if the iterate passes the exit certificate;
  // otherwise it takes the frozen near-optimal route: crossover with IPX from
  // it, without IPX iterations.
  if (model_.qp() || crossoverIsOn() || info_.error ||
      getStatus1() != kStatusOptimal || exit_certified_)
    return;
  if (exitCertificate("exit")) {
    exit_certified_ = true;
    return;
  }
  logger_.print("HiPO optimal exit fails the exit certificate: crossover\n");
  setStatus1(kStatusNoProgress);
  skip_ipm_handoff_ = frozenNearOptimal();
}

double Solver::dualResidualComponentwise() const {
  // Largest dual residual relative to the column's own terms,
  // |r4_j| / (1 + max(|c_j|, (|A|^T |y|)_j)), in unscaled terms. The
  // termination test measures the dual residual relative to ||c||_inf, which
  // allows much larger residuals on columns with small costs.
  const HighsSparseMatrix& A = model_.A();
  const std::vector<double>& c = model_.c();
  double worst = 0.0;
  for (Int j = 0; j < n_; ++j) {
    double aty = 0.0;
    for (Int el = A.start_[j]; el < A.start_[j + 1]; ++el)
      aty += std::abs(A.value_[el] * it_->y[A.index_[el]]);
    const double cs = model_.colScale(j);
    const double denom = cs + std::max(std::abs(c[j]), aty);
    worst = std::max(worst, std::abs(it_->res.r4[j]) / denom);
  }
  return worst;
}

bool Solver::polishDual() {
  // After convergence, the dual residual can still be large relative to the
  // terms of single columns: on nearly free columns (Theta^-1 << Rp) the
  // regularisation leaves an error Rp * dx in the dual equation at every
  // iteration, which a short dual step does not remove. Columns of the
  // presolved LP with implied bounds are free in the original model, so the
  // residual becomes a dual infeasibility after postsolve. Steps on the dual
  // residual alone (x kept, complementarity products kept) move y to remove
  // it, solved with one factorisation in which those columns are free and
  // refined against the unregularised dual equation of those columns. The
  // point is kept only if it is still accepted by the KKT check and the
  // componentwise dual residual falls.
  if (model_.qp() || crossoverIsOn() || getStatus1() != kStatusOptimal ||
      info_.ipx_used)
    return false;
  const double before = dualResidualComponentwise();
  if (before <= options_.feasibility_tol) return false;

  const std::vector<double> x = it_->x, xl = it_->xl, xu = it_->xu,
                            y = it_->y, zl = it_->zl, zu = it_->zu;
  auto restore = [&]() {
    it_->x = x;
    it_->xl = xl;
    it_->xu = xu;
    it_->y = y;
    it_->zl = zl;
    it_->zu = zu;
    it_->residual1234();
    it_->computeMu();
    it_->indicators();
  };

  // Columns whose Theta^-1 is below the x-block regularisation are interior:
  // their tiny z cannot absorb a change in A^T y (the cut below would leave
  // the error in place), and they are often free in the original model. For
  // the polish they are treated as free (z = 0 in the system, so dz = 0, and
  // their pivot only preconditions refinement): the step then puts the dual
  // residual of these columns into y and moves it onto columns at their
  // bounds, whose z absorbs it. Their z is restored before the step.
  Int num_free = 0;
  std::vector<char> polish_free(n_, 0);
  for (Int j = 0; j < n_; ++j) {
    double s = 0.0;
    if (model_.hasLb(j)) s += it_->zl[j] / it_->xl[j];
    if (model_.hasUb(j)) s += it_->zu[j] / it_->xu[j];
    if (s < kRegAugmentedFactorHighsPrimal) {
      polish_free[j] = 1;
      ++num_free;
    }
  }

  // Up to two stages, each with its own factorisation and up to
  // kDualPolishSolves solves on it. Each solve has the dual residual of the
  // current point as right-hand side and the factorised system (z of the
  // stage start), so later solves correct the error the previous one left;
  // they go on while the componentwise residual falls after the first, and the
  // best point is kept.
  // The first stage factorises the free columns with the regularisation
  // only. The solve's multiplier dx on them is about their residual divided by
  // that pivot, and refinement leaves an error of order omega * |A| * |dx| in
  // their dual equation, which on some paths is as large as the residual being
  // removed: the stage then gains little. Only in that case, the second stage
  // refactorises with a free-column pivot of kDualPolishFreePivot * Rp, which
  // keeps dx small (refinement still targets 0 on them, and converges more
  // slowly, so it is not the first choice).
  double best = before;
  Int num_cut = 0, solves = 0, best_solves = 0, stages = 0;
  std::vector<double> best_y = y, best_zl = zl, best_zu = zu;
  for (Int stage = 0; stage < 2; ++stage) {
    if (stage > 0 && (best <= options_.feasibility_tol ||
                      best <= kDualPolishFallbackRatio * before))
      break;
    it_->y = best_y;
    it_->zl = best_zl;
    it_->zu = best_zu;
    it_->residual1234();
    const std::vector<double> zls = it_->zl, zus = it_->zu;

    it_->clearDir();
    LS_->clear();
    it_->data.append();
    it_->data.back().factorisation_used = LS_->type();
    it_->computeScaling();
    const double pivot =
        stage == 0 ? 0.0 : kDualPolishFreePivot * kRegAugmentedFactorHighsPrimal;
    for (Int j = 0; j < n_; ++j)
      if (polish_free[j]) it_->scaling[j] = pivot;
    ++stages;

    double current = best;
    for (Int k = 0; k < kDualPolishSolves; ++k) {
      std::vector<double> zlk = it_->zl, zuk = it_->zu;
      it_->zl = zls;
      it_->zu = zus;
      for (Int j = 0; j < n_; ++j)
        if (polish_free[j]) {
          if (model_.hasLb(j)) it_->zl[j] = 0.0;
          if (model_.hasUb(j)) it_->zu[j] = 0.0;
        }

      // Right-hand side: the dual residual only. The primal point is kept,
      // so x moves only virtually (dx), and z absorbs Theta^-1 * dx.
      Residuals& res = it_->res;
      res.r1.assign(m_, 0.0);
      res.r2.assign(n_, 0.0);
      res.r3.assign(n_, 0.0);
      res.r5.assign(n_, 0.0);
      res.r6.assign(n_, 0.0);
      it_->res7_pre_for = nullptr;

      it_->clearDir();
      solve6x6(it_->delta, it_->res);
      // Refinement targets the unregularised x block on the free columns (the
      // factor is only a preconditioner there), so that their dual equation
      // is solved, not only up to the polish pivot times dx.
      if (!info_.error && it_->Rp)
        for (Int j = 0; j < n_; ++j)
          if (polish_free[j]) it_->Rp[j] = 0.0;
      if (!info_.error) refine(it_->delta, kRefineTol, kDualPolishRefineIter);
      it_->zl = zlk;
      it_->zu = zuk;
      if (info_.error || !it_->isDirFinite(it_->delta)) {
        info_.error = 0;
        logger_.printInfo("Dual polish: no direction\n");
        break;
      }

      // Full step in y; z keeps at least a tenth of its value (on columns
      // away from their bounds z is tiny, so the cut leaves an error of order
      // z).
      const NewtonDir& d = it_->delta;
      vectorAdd(it_->y, 1.0, d.y, 1.0);
      Int cut = 0;
      for (Int j = 0; j < n_; ++j) {
        if (model_.hasLb(j)) {
          double v = it_->zl[j] + d.zl[j];
          if (v < 0.1 * it_->zl[j]) { v = 0.1 * it_->zl[j]; ++cut; }
          it_->zl[j] = v;
        }
        if (model_.hasUb(j)) {
          double v = it_->zu[j] + d.zu[j];
          if (v < 0.1 * it_->zu[j]) { v = 0.1 * it_->zu[j]; ++cut; }
          it_->zu[j] = v;
        }
      }
      it_->residual1234();
      const double now = dualResidualComponentwise();
      ++solves;
      if (now < best) {
        best = now;
        best_solves = solves;
        num_cut = cut;
        best_y = it_->y;
        best_zl = it_->zl;
        best_zu = it_->zu;
      }
      if (now <= options_.feasibility_tol) break;
      if (k > 0 && !(now < current)) break;
      current = now;
    }
  }
  it_->y = best_y;
  it_->zl = best_zl;
  it_->zu = best_zu;
  it_->residual1234();
  it_->computeMu();
  it_->indicators();

  const double after = dualResidualComponentwise();
  bool keep = best_solves > 0 && after < before &&
              it_->pinf < options_.feasibility_tol &&
              it_->dinf < options_.feasibility_tol &&
              it_->pdgap < options_.optimality_tol && checkTerminationKkt() &&
              exitCertificate("polish");
  logger_.printInfo("Dual polish: componentwise dual residual %.2e -> %.2e, "
                    "%d free columns, %d stages, %d solves (best %d), %d z "
                    "cut, %s\n",
                    before, after, (int)num_free, (int)stages, (int)solves,
                    (int)best_solves, (int)num_cut,
                    keep ? "kept" : "rejected");
  if (!keep) restore();
  else exit_certified_ = true;
  return keep;
}

isFailure Solver::initialise() {
  Clock clock;

  start_time_ = control_.elapsed();

  // a restart on NE keeps the NE structure already built
  if (!nla_adopt_) {
    kkt_.reset(new KktMatrix(model_, regul_, info_, logger_, options_));
    if (!kkt_) {
      info_.error = kErrorFailedAllocation;
      return true;
    }
  }

  if (initialiseLinearSolver()) return true;

  // bounds that the ipm may move, to restart it if NE is chosen later
  if (pendingNla()) nla_bounds_ = model_.boundsState();

  it_->data.append();
  it_->data.back().factorisation_used = LS_->type();

  if (checkInterrupt()) return true;

  chooseNumberOfCorrectors();

  if (startingPoint()) return true;
  it_->invalidateStepCache();

  if (!model_.qp()) {
    start_x_ = it_->x;
    start_xl_ = it_->xl;
    start_xu_ = it_->xu;
    start_y_ = it_->y;
    start_zl_ = it_->zl;
    start_zu_ = it_->zu;
  }

  it_->residual1234();
  it_->computeMu();
  it_->indicators();

  printOutput();

  if (checkInterrupt()) return true;

  info_.times[kInitialiseTime] += clock.stop();
  return false;
}

shouldTerminate Solver::prepareIter() {
  Clock clock;

  it_->saveBest(options_.feasibility_tol, options_.optimality_tol, iter_);
  progress_hist_.push_back({it_->pinf, it_->dinf, it_->pdgap});
  obj_hist_.push_back({it_->pobj, it_->dobj});
  if (checkIterate()) return true;
  // An iterate within the tolerances terminates (subject to the KKT check)
  // before the stagnation/breakdown tests, which judge the last direction
  // and would otherwise hand a converged point to IPX.
  if (checkTermination()) return true;
  if (checkBadIter()) return true;
  if (earlyObjectiveScaledRestart()) return true;
  if (checkInterrupt()) return true;

  ++iter_;

  // the best iterate is the one before the adjustment
  if (it_->best_pending_ && model_.freeVarsWouldMove(it_->x)) it_->settleBest();
  const Int num_free_adjusted =
      model_.adjustFreeVars(it_->x, it_->xl, it_->xu, logger_);

  // no clearDir: a successful solve6x6 writes every entry of delta, and every
  // failure clears it before solving again (solveNewtonSystem) or ends the
  // iterations (handOffAfterNan); polishDual clears it itself

  LS_->clear();

  it_->data.append();
  it_->data.back().factorisation_used = LS_->type();

  // Theta^-1 (and the diagonal of checkAbsorbedRows) from the last step,
  // unless a free-variable bound moved since
  const bool step_cache = it_->scaling_next_valid && num_free_adjusted == 0;
  if (step_cache)
    it_->useScalingNext();
  else
    it_->computeScaling();
  checkAbsorbedRows(step_cache && it_->absorbed_diag_valid);
  it_->invalidateStepCache();
  keepGuardColumns();

  info_.times[kPrepareTime] += clock.stop();
  return false;
}

void Solver::checkAbsorbedRows(bool diag_cached) {
  // Augmented system with FactorHighs only: the up-looking factorisation and
  // the normal equations use regul_ instead.
  if (options_.nla == kHipoNormalEqString || LS_->type() == kUpLookingType)
    return;
  if (absorbed_rows_found_) {
    // also after a change of linear solver
    LS_->setDualRegScale(kAbsorbedRowRegScale);
    return;
  }
  // rows with a residual above the tolerance: without one, the count below
  // is zero whatever the diagonal is
  bool large_residual = false;
  for (Int i = 0; i < m_; ++i) {
    if (std::abs(it_->res.r1[i]) >
        options_.feasibility_tol * (1.0 + std::abs(model_.b()[i]))) {
      large_residual = true;
      break;
    }
  }
  // speed only: the next step computes the diagonal in its pass over A while
  // the residual stays large
  absorbed_large_residual_ = large_residual;
  if (!large_residual) return;

  // diagonal of A Theta A^T, with Theta^-1 as in the factorised matrix
  // (makeStepAndIndicators computes it with the same expressions and order)
  std::vector<double>& diag = diag_cached ? it_->absorbed_diag : absorbed_work_;
  if (!diag_cached) {
    const HighsSparseMatrix& A = model_.A();
    diag.assign(m_, 0.0);
    for (Int j = 0; j < n_; ++j) {
      const double theta =
          1.0 / (it_->scaling[j] + kRegAugmentedFactorHighsPrimal);
      for (Int el = A.start_[j]; el < A.start_[j + 1]; ++el)
        diag[A.index_[el]] += A.value_[el] * A.value_[el] * theta;
    }
  }
  Int num_rows = 0;
  for (Int i = 0; i < m_; ++i)
    if (diag[i] < kRegAugmentedFactorHighsDual &&
        std::abs(it_->res.r1[i]) >
            options_.feasibility_tol * (1.0 + std::abs(model_.b()[i])))
      ++num_rows;
  if (num_rows == 0) return;
  // dual objective already diverging on these rows: a smaller Rd would only
  // speed it up (checked again at the next iteration)
  if (it_->dobj - it_->pobj >
      kAbsorbedDivergeGap * (1.0 + std::abs(it_->pobj)))
    return;
  absorbed_rows_found_ = true;
  std::vector<double>().swap(absorbed_work_);
  std::vector<double>().swap(it_->absorbed_diag);
  LS_->setDualRegScale(kAbsorbedRowRegScale);
  logger_.print(
      "%d rows with residual absorbed by the regularisation at iteration %d: "
      "y-block regularisation scaled by %.1e\n",
      (int)num_rows, (int)iter_, kAbsorbedRowRegScale);
}

isFailure Solver::predictor() {
  Clock clock;

  if (checkInterrupt()) return true;

  guard_alpha_valid_ = false;
  sigmaAffine();
  it_->residual56(sigma_);

  if (solveNewtonSystem(it_->delta)) return true;

  info_.times[kPredictorTime] += clock.stop();
  return false;
}

isFailure Solver::correctors() {
  Clock clock;

  if (checkInterrupt()) return true;

  sigmaCorrectors();
  if (centralityCorrectors()) return true;

  info_.times[kCorrectorsTime] += clock.stop();
  return false;
}

isFailure Solver::prepareIpx(bool skip_ipm) {
  assert(!model_.qp());

  ipx::Parameters ipx_param;
  ipx_param.display = options_.display;
  ipx_param.highs_logging = true;
  ipx_param.log_options = options_.log_options;
  ipx_param.dualize = 0;

  if (options_.crossover == kHighsOnString)
    ipx_param.run_crossover = 1;
  else if (options_.crossover == kHighsOffString)
    ipx_param.run_crossover = 0;
  else
    ipx_param.run_crossover = -1;

  ipx_param.ipm_feasibility_tol = options_.feasibility_tol;
  ipx_param.ipm_optimality_tol = options_.optimality_tol;
  ipx_param.start_crossover_tol = options_.crossover_tol;
  ipx_param.time_limit = options_.time_limit;
  ipx_param.timeless_log = options_.timeless_log;
  ipx_param.ipm_maxiter = options_.max_iter - iter_;
  // IPX continues from a stalled HiPO iterate. If its IPM cannot make
  // progress either, recover a basis by crossover from its final iterate, so
  // that simplex clean-up can start from it rather than from scratch.
  ipx_param.crossover_on_no_progress = 1;
  ipx_param.ipm_skip_from_start = skip_ipm ? 1 : 0;
  ipx_lps_.SetParameters(ipx_param);

  ipx_lps_.SetCallback(control_.callback());

  Int load_status = model_.loadIntoIpx(ipx_lps_);

  if (load_status) {
    logger_.printInfo("Error loading model into IPX\n");
    return true;
  }
  return false;
}

isFailure Solver::prepareIpxStartingPoint() {
  std::vector<double> x, xl, xu, slack, y, zl, zu;
  // IPX starts from the slack-multiplier mapping of the duals
  getInteriorSolution(x, xl, xu, slack, y, zl, zu, false);

  Int start_point_status = ipx_lps_.LoadIPMStartingPoint(
      x.data(), xl.data(), xu.data(), slack.data(), y.data(), zl.data(),
      zu.data());

  if (start_point_status) {
    logger_.printInfo("Error loading starting point into IPX\n");
    return true;
  }

  return false;
}

isFailure Solver::prepareIpxHipoStart() {
  // load HiPO's starting point into IPX, leaving the iterate unchanged
  if (start_x_.empty()) return true;
  std::swap(it_->x, start_x_);
  std::swap(it_->xl, start_xl_);
  std::swap(it_->xu, start_xu_);
  std::swap(it_->y, start_y_);
  std::swap(it_->zl, start_zl_);
  std::swap(it_->zu, start_zu_);
  const isFailure failure = prepareIpxStartingPoint();
  std::swap(it_->x, start_x_);
  std::swap(it_->xl, start_xl_);
  std::swap(it_->xu, start_xu_);
  std::swap(it_->y, start_y_);
  std::swap(it_->zl, start_zl_);
  std::swap(it_->zu, start_zu_);
  return failure;
}

void Solver::runIpx() {
  if (checkInterrupt()) return;

  if (statusNeedsRefinement() && refinementIsOn()) {
    logger_.print("\nRestarting with IPX\n");
    releaseLinearSolver();
    refineWithIpx();
  } else if (statusAllowsCrossover() && crossoverIsOn()) {
    logger_.print("\nRunning crossover with IPX\n");
    releaseLinearSolver();
    crossoverWithIpx();
  }
}

void Solver::releaseLinearSolver() {
  // IPX does not use HiPO's factorisation or KKT matrix: free them before
  // the hand-off, so that the peak memory is that of HiPO or IPX, not both.
  LS_.reset();
  kkt_.reset();
#if defined(__GLIBC__)
  malloc_trim(0);
#endif
}

void Solver::refineWithIpx() {
  // After a stall with long steps the best iterate is (nearly) a fixed point
  // of the Newton iteration: complementarity has converged while a residual
  // that the regularisation absorbs stays (rows whose columns sit at their
  // bounds, A Theta A^T << Rd: the direction moves y instead of x). IPX's IPM
  // from that point takes zero steps until its own no-progress test stops
  // it. Skip it: build IPX's starting basis at the point and cross over.
  const bool skip_ipm = skip_ipm_handoff_;
  if (prepareIpx(skip_ipm)) return;
  if (prepareIpxStartingPoint()) return;
  ipx_lps_.Solve();
  info_.ipx_info = ipx_lps_.GetInfo();

  // Crossover from the starting basis did not produce a basis: run IPX's IPM
  // from the same point as without the skip.
  if (skip_ipm && info_.ipx_info.status_crossover != IPX_STATUS_optimal &&
      info_.ipx_info.status_crossover != IPX_STATUS_imprecise) {
    logger_.print("Crossover without IPX iterations failed: running IPX\n");
    if (prepareIpx(false)) return;
    if (prepareIpxStartingPoint()) return;
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
  } else if (!skip_ipm &&
             info_.ipx_info.status_ipm == IPX_STATUS_failed &&
             options_.crossover != kHighsOffString) {
    // IPX's IPM failed from HiPO's iterate (after a breakdown the point can
    // be too ill-conditioned for its first KKT solve): without a basis, the
    // clean-up would be simplex from scratch. Cross over from the point
    // instead, as after a stall.
    logger_.print("IPX failed from HiPO's iterate: crossover from it\n");
    if (prepareIpx(true)) return;
    if (prepareIpxStartingPoint()) return;
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
  }

  // HiPO stopped without detecting infeasibility, so an infeasibility verdict
  // that IPX reaches from HiPO's (possibly poorly centred) iterate is not
  // trusted: confirm it by solving with IPX from its own starting point.
  if (info_.ipx_info.status_ipm == IPX_STATUS_primal_infeas ||
      info_.ipx_info.status_ipm == IPX_STATUS_dual_infeas) {
    logger_.print(
        "IPX reports infeasibility from HiPO's iterate; verifying with IPX "
        "from its own starting point\n");
    const ipxint warm_iter = info_.ipx_info.iter;
    ipx_lps_.ClearIPMStartingPoint();
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
    info_.ipx_info.iter += warm_iter;
  }

  // Crossover after an IPX IPM without progress is only a recovery attempt:
  // if it does not produce a basis, discard it, so that the outcome is the
  // same as without it (no progress, no basis).
  if (info_.ipx_info.status_ipm == IPX_STATUS_no_progress &&
      info_.ipx_info.status_crossover == IPX_STATUS_failed)
    info_.ipx_info.status_crossover = IPX_STATUS_not_run;

  // IPX's IPM made no progress from HiPO's stalled iterate and no basis was
  // recovered from it: the point itself is the obstacle (IPX's own iterates
  // stay where HiPO stopped). Solve again with IPX from HiPO's starting point
  // before giving up with no progress.
  if (info_.ipx_info.status_ipm == IPX_STATUS_no_progress &&
      info_.ipx_info.status_crossover != IPX_STATUS_optimal &&
      info_.ipx_info.status_crossover != IPX_STATUS_imprecise &&
      !start_x_.empty()) {
    logger_.print(
        "IPX made no progress from HiPO's iterate: solving with IPX from "
        "HiPO's starting point\n");
    const ipxint warm_iter = info_.ipx_info.iter;
    if (prepareIpx(false)) return;
    if (prepareIpxHipoStart()) return;
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
    info_.ipx_info.iter += warm_iter;
    if (info_.ipx_info.status_ipm == IPX_STATUS_no_progress &&
        info_.ipx_info.status_crossover == IPX_STATUS_failed)
      info_.ipx_info.status_crossover = IPX_STATUS_not_run;
  }

  // Hipo status_1 is no progress. If ipx fails, leave current hipo status,
  // because no progress is better than failed status.

  const bool ipx_status_usable =
      info_.ipx_info.status_ipm != IPX_STATUS_not_run &&
      info_.ipx_info.status_ipm != IPX_STATUS_failed;

  if (ipx_status_usable) {
    info_.ipx_used = true;
    setStatus1(IpxToHipoStatus(info_.ipx_info.status_ipm));

    const bool crossover_status_usable =
        info_.ipx_info.status_crossover != IPX_STATUS_not_run &&
        info_.ipx_info.status_crossover != IPX_STATUS_failed;

    if (crossover_status_usable)
      setStatus2(IpxToHipoStatus(info_.ipx_info.status_crossover));
  }
}

void Solver::crossoverWithIpx() {
  // at the moment this is almost identical to refineWithIpx, but in the
  // future it will use ipx_lps_.CrossoverFromStartingPoint
  //
  // HiPO accepted a stagnated iterate (checkBadIter): IPX's IPM from that
  // point cannot improve on it (HiPO has just stagnated there) and moves away
  // from it before its own no-progress test stops it, so crossover would start
  // from a worse point. Skip it: build IPX's starting basis at HiPO's point and
  // cross over, as refineWithIpx does after a long-step stall.
  const bool skip_ipm = stagnation_accepted_;
  if (prepareIpx(skip_ipm)) return;
  if (prepareIpxStartingPoint()) return;

  ipx_lps_.Solve();
  info_.ipx_info = ipx_lps_.GetInfo();

  // Crossover from the starting basis did not produce a basis: run IPX's IPM
  // from the same point as without the skip.
  if (skip_ipm && info_.ipx_info.status_crossover != IPX_STATUS_optimal &&
      info_.ipx_info.status_crossover != IPX_STATUS_imprecise) {
    logger_.print("Crossover without IPX iterations failed: running IPX\n");
    if (prepareIpx(false)) return;
    if (prepareIpxStartingPoint()) return;
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
  }

  // Hipo status_1 is optimal. If ipx fails, leave current hipo status,
  // because optimal without crossover is better than failed status.

  const bool ipx_status_usable =
      info_.ipx_info.status_ipm != IPX_STATUS_not_run &&
      info_.ipx_info.status_ipm != IPX_STATUS_failed;

  if (ipx_status_usable) {
    info_.ipx_used = true;
    setStatus2(IpxToHipoStatus(info_.ipx_info.status_ipm));

    const bool crossover_status_usable =
        info_.ipx_info.status_crossover != IPX_STATUS_not_run &&
        info_.ipx_info.status_crossover != IPX_STATUS_failed;

    if (crossover_status_usable)
      setStatus2(IpxToHipoStatus(info_.ipx_info.status_crossover));
  }
}

isFailure Solver::solveNewtonSystem(NewtonDir& delta) {
  solve6x6(delta, it_->res);
  bool terminate = info_.error;

  if (!terminate) {
    refine(delta, refineTol());
    const bool finite = refine_dir_finite_ >= 0 ? refine_dir_finite_ == 1
                                                : it_->isDirFinite(delta);
    if (finite) {
      // usual case: neither nan nor inf
    } else if (it_->isDirNan(delta)) {
      logger_.printInfo("Direction is nan\n");
      terminate = true;
      info_.error = kErrorNan;
    } else if (it_->isDirInf(delta)) {
      logger_.printInfo("Direction is inf\n");
      terminate = true;
      info_.error = kErrorNan;
    }
  }

  // If the time limit is reached, the failure may be due to the factorisation
  // being interrupted, so don't try again with another factorisation.
  if (terminate && !control_.timeLimitReached()) {
    if (switchToMultifrontal()) {
      // try FactorHighs factorisation before giving up
      it_->data.back().factorisation_used = LS_->type();
      logger_.printInfo("Switching to FactorHighs because of bad direction\n");
      resetToBestIter(iter_ - 1);

      // Solve again. This does not create an infinite loop, as
      // switchToMultifrontal() is false in the second solve.
      delta.clear();
      it_->data.back().omega = 0.0;
      terminate = solveNewtonSystem(delta);
    } else {
      handOffAfterNan();
    }
  }

  return terminate;
}

void Solver::solve2x2(NewtonDir& delta, const Residuals& rhs) {
  Clock clock;

  std::vector<double>& theta_inv = it_->scaling;

  // res7 as built by the pass that wrote rhs (same values), else here
  std::vector<double>& res7 = res7_;
  if (it_->res7_pre_for == &rhs && (Int)it_->res7_pre.size() == n_)
    res7.swap(it_->res7_pre);
  else
    it_->residual7(rhs, res7);
  it_->res7_pre_for = nullptr;

  it_->normal_eq = options_.nla == kHipoNormalEqString;

  // NORMAL EQUATIONS
  if (options_.nla == kHipoNormalEqString) {
    std::vector<double>& res8 = res8_;
    it_->residual8(rhs, res7, res8, res8_temp_);

    if (!LS_->valid_) {
      LS_->setFusedRhsNE(res8);
      info_.error = LS_->factorNE(theta_inv);
      if (info_.error) {
        logger_.printInfo("Error while factorising normal equations\n");
        return;
      }
      it_->getReg(*LS_, options_.nla);
    }

    info_.error = LS_->solveNE(res8, delta.y);
    if (info_.error) {
      logger_.printInfo("Error while solving normal equations\n");
      return;
    }

    // Compute delta.x, column by column in one pass (same expressions and
    // order as delta.x = res7; A.alphaProductPlusY(-1.0, delta.y, delta.x,
    // true) followed by the scaling loop)
    // Deltax = A^T * Deltay - res7;
    // Deltax = (Theta^-1+Rp+Q)^-1 * (-Deltax)
    const HighsSparseMatrix& A = model_.A();
    const HighsInt* A_start = A.start_.data();
    const HighsInt* A_index = A.index_.data();
    const double* A_value = A.value_.data();
    const double* dy = delta.y.data();
    const double alpha = -1.0;
    delta.x.resize(n_);
    it_->forBlocks(n_, [&](Int begin, Int end) {
      for (Int i = begin; i < end; ++i) {
        double x_i = res7[i];
        for (HighsInt el = A_start[i]; el < A_start[i + 1]; ++el)
          x_i += alpha * A_value[el] * dy[A_index[el]];
        double v = x_i * -1.0;
        double denom = theta_inv[i] + regul_.primal;
        if (model_.qp()) denom += model_.Q().diag(i);
        delta.x[i] = v / denom;
      }
    });

  }

  // AUGMENTED SYSTEM
  else {
    if (!LS_->valid_) {
      LS_->setFusedRhsAS(res7, rhs.r1);
      const double guard_reg = kGuardReg * kRegAugmentedFactorHighsPrimal;
      if (guard_cols_.empty()) {
        info_.error = LS_->factorAS(theta_inv);
      } else {
        guard_scaling_ = theta_inv;
        for (Int j : guard_cols_) guard_scaling_[j] += guard_reg;
        info_.error = LS_->factorAS(guard_scaling_);
      }
      if (info_.error) {
        logger_.printInfo("Error while factorising augmented system\n");
        return;
      }
      it_->getReg(*LS_, options_.nla);
      // the guard's regularisation is part of the system that refinement
      // targets
      for (Int j : guard_cols_) it_->Rp[j] += guard_reg;
    }

    info_.error = LS_->solveAS(res7, rhs.r1, delta.x, delta.y);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return;
    }
  }

  info_.times[kSolve2x2Time] += clock.stop();
}

void Solver::solve6x6(NewtonDir& delta, const Residuals& rhs) {
  it_->pre_dir = nullptr;
  solve2x2(delta, rhs);
  if (info_.error) return;
  recoverDirection(delta, rhs);
}

void Solver::recoverDirection(NewtonDir& delta, const Residuals& rhs) {
  Clock clock;

  const std::vector<double>& xl = it_->xl;
  const std::vector<double>& xu = it_->xu;
  const std::vector<double>& zl = it_->zl;
  const std::vector<double>& zu = it_->zu;
  const std::vector<double>& res2 = rhs.r2;
  const std::vector<double>& res3 = rhs.r3;
  const std::vector<double>& res4 = rhs.r4;
  const std::vector<double>& res5 = rhs.r5;
  const std::vector<double>& res6 = rhs.r6;

  if (!model_.qp() && recover_sum_) {
    // refine's trial direction sum = base + delta (same expressions as the
    // entrywise add after recovering delta: an entry of delta without its
    // bound is 0.0), with its infinity norm and finiteness per block; the
    // bound entries of delta are not written
    NewtonDir& sum = *recover_sum_;
    const NewtonDir& base = *recover_base_;
    const Int col_blocks = std::max<Int>(
        1, (n_ + kParallelRefineBlock - 1) / kParallelRefineBlock);
    const Int row_blocks = std::max<Int>(
        1, (m_ + kParallelRefineBlock - 1) / kParallelRefineBlock);
    it_->preNormSlots(col_blocks + row_blocks);
    it_->forBlocks(n_, [&](Int begin, Int end) {
      double dn{};
      bool fin = true;
      for (Int i = begin; i < end; ++i) {
        const double dx = delta.x[i];
        const double vx = base.x[i] + dx;
        sum.x[i] = vx;
        dn = std::max(dn, std::fabs(vx));
        fin &= std::isfinite(vx);
        if (model_.hasLb(i)) {
          const double dxl = dx - res2[i];
          const double dzl = (res5[i] - zl[i] * dxl) / xl[i];
          const double vxl = base.xl[i] + dxl;
          const double vzl = base.zl[i] + dzl;
          sum.xl[i] = vxl;
          sum.zl[i] = vzl;
          dn = std::max(dn, std::fabs(vxl));
          dn = std::max(dn, std::fabs(vzl));
          fin &= std::isfinite(vxl) & std::isfinite(vzl);
        } else {
          const double vxl = base.xl[i] + 0.0;
          const double vzl = base.zl[i] + 0.0;
          sum.xl[i] = vxl;
          sum.zl[i] = vzl;
          dn = std::max(dn, std::fabs(vxl));
          dn = std::max(dn, std::fabs(vzl));
          fin &= std::isfinite(vxl) & std::isfinite(vzl);
        }
      }
      model_.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
        if (has_ub) {
          for (Int i = s0; i < s1; ++i) {
            const double dxu = res3[i] - delta.x[i];
            const double dzu = (res6[i] - zu[i] * dxu) / xu[i];
            const double vxu = base.xu[i] + dxu;
            const double vzu = base.zu[i] + dzu;
            sum.xu[i] = vxu;
            sum.zu[i] = vzu;
            dn = std::max(dn, std::fabs(vxu));
            dn = std::max(dn, std::fabs(vzu));
            fin &= std::isfinite(vxu) & std::isfinite(vzu);
          }
        } else {
          for (Int i = s0; i < s1; ++i) {
            const double vxu = base.xu[i] + 0.0;
            const double vzu = base.zu[i] + 0.0;
            sum.xu[i] = vxu;
            sum.zu[i] = vzu;
            dn = std::max(dn, std::fabs(vxu));
            dn = std::max(dn, std::fabs(vzu));
            fin &= std::isfinite(vxu) & std::isfinite(vzu);
          }
        }
      });
      const Int slot = begin / kParallelRefineBlock;
      it_->pre_blk_norm_[slot] = dn;
      it_->pre_blk_finite_[slot] = fin;
    });
    it_->forBlocks(m_, [&](Int begin, Int end) {
      double dn{};
      bool fin = true;
      for (Int i = begin; i < end; ++i) {
        const double vy = base.y[i] + delta.y[i];
        sum.y[i] = vy;
        dn = std::max(dn, std::fabs(vy));
        fin &= std::isfinite(vy);
      }
      const Int slot = col_blocks + begin / kParallelRefineBlock;
      it_->pre_blk_norm_[slot] = dn;
      it_->pre_blk_finite_[slot] = fin;
    });
    it_->preNormReduce(&sum);
    info_.times[kRecoverTime] += clock.stop();
    return;
  }

  if (!model_.qp()) {
    // the same direction, with its infinity norm and finiteness per block
    // (std::max(norm, nan) keeps norm, as in infNorm), for the fused
    // residuals + backward error of refine
    // at least one slot each: forBlocks calls f(0, 0) on an empty range
    const Int col_blocks = std::max<Int>(
        1, (n_ + kParallelRefineBlock - 1) / kParallelRefineBlock);
    const Int row_blocks = std::max<Int>(
        1, (m_ + kParallelRefineBlock - 1) / kParallelRefineBlock);
    it_->preNormSlots(col_blocks + row_blocks);
    it_->forBlocks(n_, [&](Int begin, Int end) {
      double dn{};
      bool fin = true;
      for (Int i = begin; i < end; ++i) {
        const double dx = delta.x[i];
        dn = std::max(dn, std::fabs(dx));
        fin &= std::isfinite(dx);
        if (model_.hasLb(i)) {
          const double dxl = dx - res2[i];
          const double dzl = (res5[i] - zl[i] * dxl) / xl[i];
          delta.xl[i] = dxl;
          delta.zl[i] = dzl;
          dn = std::max(dn, std::fabs(dxl));
          dn = std::max(dn, std::fabs(dzl));
          fin &= std::isfinite(dxl) & std::isfinite(dzl);
        } else {
          delta.xl[i] = 0.0;
          delta.zl[i] = 0.0;
        }
      }
      model_.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
        if (has_ub) {
          for (Int i = s0; i < s1; ++i) {
            const double dxu = res3[i] - delta.x[i];
            const double dzu = (res6[i] - zu[i] * dxu) / xu[i];
            delta.xu[i] = dxu;
            delta.zu[i] = dzu;
            dn = std::max(dn, std::fabs(dxu));
            dn = std::max(dn, std::fabs(dzu));
            fin &= std::isfinite(dxu) & std::isfinite(dzu);
          }
        } else {
          for (Int i = s0; i < s1; ++i) {
            delta.xu[i] = 0.0;
            delta.zu[i] = 0.0;
          }
        }
      });
      const Int slot = begin / kParallelRefineBlock;
      it_->pre_blk_norm_[slot] = dn;
      it_->pre_blk_finite_[slot] = fin;
    });
    it_->forBlocks(m_, [&](Int begin, Int end) {
      double dn{};
      bool fin = true;
      for (Int i = begin; i < end; ++i) {
        dn = std::max(dn, std::fabs(delta.y[i]));
        fin &= std::isfinite(delta.y[i]);
      }
      const Int slot = col_blocks + begin / kParallelRefineBlock;
      it_->pre_blk_norm_[slot] = dn;
      it_->pre_blk_finite_[slot] = fin;
    });
    it_->preNormReduce(&delta);
    info_.times[kRecoverTime] += clock.stop();
    return;
  }

  it_->forBlocks(n_, [&](Int begin, Int end) {
    for (Int i = begin; i < end; ++i) {
      if (model_.hasLb(i)) {
        delta.xl[i] = delta.x[i] - res2[i];
        delta.zl[i] = (res5[i] - zl[i] * delta.xl[i]) / xl[i];
      } else {
        delta.xl[i] = 0.0;
        delta.zl[i] = 0.0;
      }
    }
    model_.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
      if (has_ub) {
        for (Int i = s0; i < s1; ++i) {
          delta.xu[i] = res3[i] - delta.x[i];
          delta.zu[i] = (res6[i] - zu[i] * delta.xu[i]) / xu[i];
        }
      } else {
        for (Int i = s0; i < s1; ++i) {
          delta.xu[i] = 0.0;
          delta.zu[i] = 0.0;
        }
      }
    });
  });

  info_.times[kRecoverTime] += clock.stop();
}

double Solver::stepToBoundary(const std::vector<double>& x,
                              const std::vector<double>& dx,
                              const std::vector<double>* cor, double weight,
                              bool lo, Int* block) const {
  // Compute the largest alpha s.t. x + alpha * dx >= 0.
  // If cor is valid, consider x + alpha * (dx + w * cor) instead.
  // Use lo=1 for xl and zl, lo=0 for xu and zu.
  // Return the blocking index in block.
  const StepVec v{&x, &dx, cor, lo};
  double alpha;
  Int bl;
  stepsToBoundaryMulti(1, &v, weight, &alpha, &bl);
  if (block) *block = bl;
  return alpha;
}

void Solver::stepsToBoundaryMulti(Int num, const StepVec* v, double weight,
                                  double* alpha, Int* bl) const {
  for (Int k = 0; k < num; ++k) {
    alpha[k] = 1.0;
    bl[k] = -1;
  }

  if (!it_->parallelLarge()) {
    for (Int k = 0; k < num; ++k)
      stepToBoundaryRange(*v[k].x, *v[k].dx, v[k].cor, weight, v[k].lo, 0, n_,
                          alpha[k], bl[k]);
    return;
  }

  // Two phases, bitwise identical to the serial loop.
  // Phase 1 (parallel): each block runs the serial loop over its own entries
  // from alpha = 1 and keeps the entries that updated its local alpha, plus
  // those that are not finite or have x < 0 (the only ones whose test is not
  // monotone in alpha), with the local alpha after each.
  // Phase 2 (serial): replay the kept entries in index order with the serial
  // loop body. A finite entry with x >= 0 that did not update the local alpha
  // la does not update a global alpha g in [0, la] either: for s < 0,
  // fl(x + g * s) >= fl(x + la * s) >= 0; for s >= 0, x + g * s >= 0. So as
  // long as g stays in [0, la] at every kept entry and block start, the
  // skipped entries do not fire and the result is that of the serial loop;
  // otherwise, fall back to the serial loop.
  // Phase 1 of the num vectors runs in one parallel pass over the blocks
  // (each vector has its own kept lists, alpha and replay).
  const double damp = 1.0 - 1e3 * std::numeric_limits<double>::epsilon();
  const Int blocks = (n_ + kParallelRefineBlock - 1) / kParallelRefineBlock;
  if ((Int)step_kept_.size() < num * blocks) step_kept_.resize(num * blocks);
  highs::parallel::for_each(
      0, blocks,
      [&](Int start, Int stop) {
        for (Int b = start; b < stop; ++b) {
          const Int begin = b * kParallelRefineBlock;
          const Int end = std::min(n_, begin + kParallelRefineBlock);
          for (Int k = 0; k < num; ++k) {
            std::vector<std::pair<Int, double>>& kept =
                step_kept_[k * blocks + b];
            kept.clear();
            const std::vector<double>& x = *v[k].x;
            const std::vector<double>& dx = *v[k].dx;
            const std::vector<double>* cor = v[k].cor;
            double la = 1.0;
            auto entry = [&](Int i) {
              double c = (cor ? (*cor)[i] * weight : 0.0);
              if (x[i] + la * (dx[i] + c) < 0.0) {
                la = -(x[i] * damp) / (dx[i] + c);
                kept.emplace_back(i, la);
              } else if (!(x[i] >= 0.0) || !std::isfinite(x[i]) ||
                         !std::isfinite(dx[i] + c)) {
                kept.emplace_back(i, la);
              }
            };
            if (v[k].lo) {
              for (Int i = begin; i < end; ++i)
                if (model_.hasLb(i)) entry(i);
            } else {
              model_.forUbRuns(begin, end, [&](Int s0, Int s1) {
                for (Int i = s0; i < s1; ++i) entry(i);
              });
            }
          }
        }
      },
      it_->parvecGrain(blocks));

  for (Int k = 0; k < num; ++k) {
    const std::vector<double>& x = *v[k].x;
    const std::vector<double>& dx = *v[k].dx;
    const std::vector<double>* cor = v[k].cor;
    double a = 1.0;
    Int blk = -1;
    bool ok = true;
    for (Int b = 0; b < blocks && ok; ++b) {
      if (!(a >= 0.0 && a <= 1.0)) {
        ok = false;
        break;
      }
      for (const std::pair<Int, double>& e : step_kept_[k * blocks + b]) {
        const Int i = e.first;
        double c = (cor ? (*cor)[i] * weight : 0.0);
        if (x[i] + a * (dx[i] + c) < 0.0) {
          a = -(x[i] * damp) / (dx[i] + c);
          blk = i;
        }
        if (!(a >= 0.0 && a <= e.second)) {
          ok = false;
          break;
        }
      }
    }
    if (!ok) {
      a = 1.0;
      blk = -1;
      stepToBoundaryRange(x, dx, cor, weight, v[k].lo, 0, n_, a, blk);
    }
    alpha[k] = a;
    bl[k] = blk;
  }
}

void Solver::stepToBoundaryRange(const std::vector<double>& x,
                                 const std::vector<double>& dx,
                                 const std::vector<double>* cor,
                                 double weight, bool lo, Int begin, Int end,
                                 double& alpha, Int& bl) const {
  const double damp = 1.0 - 1e3 * std::numeric_limits<double>::epsilon();

  auto entry = [&](Int i) {
    double c = (cor ? (*cor)[i] * weight : 0.0);
    if (x[i] + alpha * (dx[i] + c) < 0.0) {
      alpha = -(x[i] * damp) / (dx[i] + c);
      bl = i;
    }
  };
  if (lo) {
    for (Int i = begin; i < end; ++i)
      if (model_.hasLb(i)) entry(i);
  } else {
    model_.forUbRuns(begin, end, [&](Int s0, Int s1) {
      for (Int i = s0; i < s1; ++i) entry(i);
    });
  }
}

void Solver::stepsToBoundary(double& alpha_primal, double& alpha_dual,
                             const NewtonDir& delta, const NewtonDir* cor,
                             double weight) const {
  // compute primal and dual steps to boundary, given direction, corrector and
  // weight.

  const StepVec v[4] = {
      {&it_->xl, &delta.xl, cor ? &(cor->xl) : nullptr, true},
      {&it_->xu, &delta.xu, cor ? &(cor->xu) : nullptr, false},
      {&it_->zl, &delta.zl, cor ? &(cor->zl) : nullptr, true},
      {&it_->zu, &delta.zu, cor ? &(cor->zu) : nullptr, false}};
  double a[4];
  Int bl[4];
  stepsToBoundaryMulti(4, v, weight, a, bl);
  const double axl = a[0], axu = a[1], azl = a[2], azu = a[3];

  alpha_primal = std::min(axl, axu);
  alpha_primal = std::min(alpha_primal, 1.0);
  alpha_dual = std::min(azl, azu);
  alpha_dual = std::min(alpha_dual, 1.0);
}

void Solver::stepSizes() {
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;
  std::vector<double>& dxl = it_->delta.xl;
  std::vector<double>& dxu = it_->delta.xu;
  std::vector<double>& dzl = it_->delta.zl;
  std::vector<double>& dzu = it_->delta.zu;

  // parameters for Mehrotra heuristic
  const double gamma_f = 0.9;
  const double gamma_a = 1.0 / (1.0 - gamma_f);

  // compute stepsizes and blocking components
  const StepVec v[4] = {{&xl, &dxl, nullptr, true},
                        {&xu, &dxu, nullptr, false},
                        {&zl, &dzl, nullptr, true},
                        {&zu, &dzu, nullptr, false}};
  double a[4];
  Int bl[4];
  stepsToBoundaryMulti(4, v, 0, a, bl);
  const double alpha_xl = a[0], alpha_xu = a[1], alpha_zl = a[2],
               alpha_zu = a[3];
  const Int block_xl = bl[0], block_xu = bl[1], block_zl = bl[2],
            block_zu = bl[3];

  double max_p = std::min(alpha_xl, alpha_xu);
  double max_d = std::min(alpha_zl, alpha_zu);

  // compute mu with current stepsizes (only read below when a step is
  // shorter than 1). The sum is an ordered chain, kept serial so that its
  // value does not change.
  double mu_full = 0.0;
  if (max_p < 1.0 || max_d < 1.0) {
    Int num_finite = 0;
    model_.forUbSegments(0, n_, [&](Int s0, Int s1, bool has_ub) {
      for (Int i = s0; i < s1; ++i) {
        if (model_.hasLb(i)) {
          mu_full += (xl[i] + max_p * dxl[i]) * (zl[i] + max_d * dzl[i]);
          ++num_finite;
        }
        if (has_ub) {
          mu_full += (xu[i] + max_p * dxu[i]) * (zu[i] + max_d * dzu[i]);
          ++num_finite;
        }
      }
    });
    mu_full /= num_finite;
    mu_full /= gamma_a;
  }

  // compute new stepsizes based on Mehrotra heuristic

  // primal
  double alpha_p = 1.0;
  Int block_p = -1;
  if (max_p < 1.0) {
    if (alpha_xl <= alpha_xu) {
      block_p = block_xl;
      double temp = mu_full / (zl[block_p] + max_d * dzl[block_p]);
      alpha_p = (temp - xl[block_p]) / dxl[block_p];
    } else {
      block_p = block_xu;
      double temp = mu_full / (zu[block_p] + max_d * dzu[block_p]);
      alpha_p = (temp - xu[block_p]) / dxu[block_p];
    }
    alpha_p = std::max(alpha_p, gamma_f * max_p);
    alpha_p = std::min(alpha_p, 1.0);
    assert(block_p >= 0);
  }

  // dual
  double alpha_d = 1.0;
  Int block_d = -1;
  if (max_d < 1.0) {
    if (alpha_zl <= alpha_zu) {
      block_d = block_zl;
      double temp = mu_full / (xl[block_d] + max_p * dxl[block_d]);
      alpha_d = (temp - zl[block_d]) / dzl[block_d];
    } else {
      block_d = block_zu;
      double temp = mu_full / (xu[block_d] + max_p * dxu[block_d]);
      alpha_d = (temp - zu[block_d]) / dzu[block_d];
    }
    alpha_d = std::max(alpha_d, gamma_f * max_d);
    alpha_d = std::min(alpha_d, 1.0);
    assert(block_d >= 0);
  }

  alpha_primal_ = std::min(alpha_p, 1.0 - 1e-4);
  alpha_dual_ = std::min(alpha_d, 1.0 - 1e-4);

  assert(alpha_primal_ > 0 && alpha_primal_ < 1 && alpha_dual_ > 0 &&
         alpha_dual_ < 1);
}

void Solver::makeStep() {
  Clock clock;
  stepSizes();
  // the next checkAbsorbedRows computes the diagonal of A Theta A^T (same
  // test as there, plus a large residual at the last check)
  it_->absorbed_armed = options_.nla != kHipoNormalEqString &&
                        LS_->type() != kUpLookingType &&
                        !absorbed_rows_found_ && absorbed_large_residual_;
  it_->makeStepAndIndicators(alpha_primal_, alpha_dual_);
  info_.times[kStepTime] += clock.stop();
}

isFailure Solver::startingPoint() {
  std::vector<double>& x = it_->x;
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& y = it_->y;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;

  // *********************************************************************
  // x starting point
  // *********************************************************************
  // compute feasible x
  for (Int i = 0; i < n_; ++i) {
    x[i] = 0.0;
    x[i] = std::max(x[i], model_.lb(i));
    x[i] = std::min(x[i], model_.ub(i));
  }

  const std::vector<double> empty_scaling;
  std::vector<double> temp_m(m_);

  // store b in y
  y = model_.b();
  if (norm2(y) < 1e-6) vectorAdd(y, 1e-3);

  if (options_.nla == kHipoNormalEqString) {
    // use y to store b-A*x
    model_.A().alphaProductPlusY(-1.0, x, y);

    // solve A*A^T * dx = b-A*x with factorisation and store the result in
    // temp_m

    // factorise A*A^T
    info_.error = LS_->factorNE(empty_scaling);
    if (info_.error) {
      logger_.printInfo("Error while factorising normal equations\n");
      return true;
    }

    info_.error = LS_->solveNE(y, temp_m);
    if (info_.error) {
      logger_.printInfo("Error while solving normal equations\n");
      return true;
    }

  } else if (options_.nla == kHipoAugmentedString) {
    // obtain solution of A*A^T * dx = b-A*x by solving
    // [ -I  A^T] [...] = [ -x]
    // [  A   0 ] [ dx] = [ b ]

    info_.error = LS_->factorAS(empty_scaling);
    if (info_.error) {
      logger_.printInfo("Error while factorising augmented system\n");
      return true;
    }

    std::vector<double> rhs_x(n_);
    for (Int i = 0; i < n_; ++i) rhs_x[i] = -x[i];
    std::vector<double> lhs_x(n_);
    info_.error = LS_->solveAS(rhs_x, y, lhs_x, temp_m);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return true;
    }
  }

  // compute dx = A^T * (A*A^T)^{-1} * (b-A*x) and store the result in xl
  xl.assign(n_, 0.0);
  model_.A().alphaProductPlusY(1.0, temp_m, xl, true);

  // x += dx;
  vectorAdd(x, 1.0, xl, 1.0);
  // *********************************************************************

  // *********************************************************************
  // xl, xu starting point
  // *********************************************************************
  // compute xl, xu that satisfy linear constraints
  {
    double violation{};
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        xl[i] = x[i] - model_.lb(i);
        violation = std::min(violation, xl[i]);
      } else {
        xl[i] = 0.0;
      }
      if (model_.hasUb(i)) {
        xu[i] = model_.ub(i) - x[i];
        violation = std::min(violation, xu[i]);
      } else {
        xu[i] = 0.0;
      }
    }

    // shift to be positive
    violation = 1.0 + std::max(0.0, -1.5 * violation);
    vectorAdd(xl, violation);
    vectorAdd(xu, violation);
  }
  // *********************************************************************

  // *********************************************************************
  // y starting point
  // *********************************************************************

  std::vector<double> cPlusQx = model_.c();
  if (norm2(cPlusQx) < 1e-6) vectorAdd(cPlusQx, 1e-3);
  if (model_.qp()) model_.Q().alphaProductPlusY(1.0, x, cPlusQx);

  double max_norm_x = std::max(infNorm(x), std::max(infNorm(xl), infNorm(xu)));
  if (infNorm(cPlusQx) > max_norm_x * 1e3) cPlusQx = model_.c();

  if (options_.nla == kHipoNormalEqString) {
    // compute A*(c+Qx)
    std::fill(temp_m.begin(), temp_m.end(), 0.0);
    model_.A().alphaProductPlusY(1.0, cPlusQx, temp_m);

    info_.error = LS_->solveNE(temp_m, y);
    if (info_.error) {
      logger_.printInfo("Error while solvingF normal equations\n");
      return true;
    }

  } else if (options_.nla == kHipoAugmentedString) {
    // obtain solution of A*A^T * y = A*(c+Qx) by solving
    // [ -I  A^T] [...] = [ c+Qx ]
    // [  A   0 ] [ y ] = [   0  ]

    std::vector<double> rhs_y(m_, 0.0);
    std::vector<double> lhs_x(n_);

    info_.error = LS_->solveAS(cPlusQx, rhs_y, lhs_x, y);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return true;
    }
  }
  // *********************************************************************

  // *********************************************************************
  // zl, zu starting point
  // *********************************************************************
  // compute c + Q * x - A^T * y and store in zl
  zl = cPlusQx;
  model_.A().alphaProductPlusY(-1.0, y, zl, true);

  // split result between zl and zu
  {
    double violation = 0.0;
    for (Int i = 0; i < n_; ++i) {
      double val = zl[i];
      zl[i] = 0.0;
      zu[i] = 0.0;

      if (model_.hasLb(i) && model_.hasUb(i)) {
        zl[i] = 0.5 * val;
        zu[i] = -0.5 * val;
      } else if (model_.hasLb(i)) {
        zl[i] = val;
      } else if (model_.hasUb(i)) {
        zu[i] = -val;
      }

      violation = std::min(violation, zl[i]);
      violation = std::min(violation, zu[i]);
    }

    // shift to be positive

    violation = 1.0 + std::max(0.0, -1.5 * violation);
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        zl[i] += violation;
      }
      if (model_.hasUb(i)) {
        zu[i] += violation;
      }
    }
  }
  // *********************************************************************

  // *********************************************************************
  // improve centrality
  // *********************************************************************
  {
    double xsum{1.0};
    double zsum{1.0};
    double mu{1.0};

    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        xsum += xl[i];
        zsum += zl[i];
        mu += xl[i] * zl[i];
      }
      if (model_.hasUb(i)) {
        xsum += xu[i];
        zsum += zu[i];
        mu += xu[i] * zu[i];
      }
    }

    double dx = 0.5 * mu / zsum;
    double dz = 0.5 * mu / xsum;

    vectorAdd(xl, dx);
    vectorAdd(xu, dx);
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        zl[i] += dz;
      }
      if (model_.hasUb(i)) {
        zu[i] += dz;
      }
    }
  }
  // *********************************************************************

  return false;
}

void Solver::sigmaAffine() {
  sigma_ = kSigmaAffine;

  it_->data.back().sigma_aff = sigma_;
}

void Solver::sigmaCorrectors() {
  if ((alpha_primal_ > 0.5 && alpha_dual_ > 0.5) || iter_ == 1) {
    sigma_ = 0.01;
  } else if (alpha_primal_ > 0.2 && alpha_dual_ > 0.2) {
    sigma_ = 0.1;
  } else if (alpha_primal_ > 0.1 && alpha_dual_ > 0.1) {
    sigma_ = 0.25;
  } else if (alpha_primal_ > 0.05 && alpha_dual_ > 0.05) {
    sigma_ = 0.5;
  } else {
    sigma_ = 0.9;
  }

  it_->data.back().sigma = sigma_;
}

void Solver::residualsMcc(const double* alpha_known) {
  Clock clock;

  // compute right-hand side for multiple centrality correctors
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;
  std::vector<double>& res5 = it_->res.r5;
  std::vector<double>& res6 = it_->res.r6;
  double& mu = it_->mu;
  Residuals& res = it_->res;
  res.r1.resize(m_);
  res.r2.resize(n_);
  res.r3.resize(n_);
  res.r4.resize(n_);
  res5.resize(n_);
  res6.resize(n_);
  // res7 of res is built in the same blocks, while res5 / res6 are in cache
  it_->res7_pre.resize(n_);
  double* res7 = it_->res7_pre.data();

  // res1 to res4 are zero for the correctors (as after clearRes); res5 and
  // res6 start from zero in the loop below
  it_->forBlocks(m_, [&](Int begin, Int end) {
    std::fill(res.r1.begin() + begin, res.r1.begin() + end, 0.0);
  });

  // stepsizes of current direction (given by the caller when it has just
  // computed them for the same direction)
  double alpha_p, alpha_d;
  if (alpha_known) {
    alpha_p = alpha_known[0];
    alpha_d = alpha_known[1];
  } else {
    stepsToBoundary(alpha_p, alpha_d, it_->delta);
  }

  // compute increased stepsizes
  alpha_p = std::max(1.0, alpha_p + kMccIncreaseAlpha);
  alpha_d = std::max(1.0, alpha_d + kMccIncreaseAlpha);

  // compute the trial point (same expression as vectorAdd(xlt, 1.0, dxl,
  // alpha_p) on a copy of xl) and the right-hand side for mcc, entry by entry
  const std::vector<double>& dxl = it_->delta.xl;
  const std::vector<double>& dxu = it_->delta.xu;
  const std::vector<double>& dzl = it_->delta.zl;
  const std::vector<double>& dzu = it_->delta.zu;
  it_->forBlocks(n_, [&](Int begin, Int end) {
    std::fill(res.r2.begin() + begin, res.r2.begin() + end, 0.0);
    std::fill(res.r3.begin() + begin, res.r3.begin() + end, 0.0);
    std::fill(res.r4.begin() + begin, res.r4.begin() + end, 0.0);
    for (Int i = begin; i < end; ++i) res5[i] = 0.0;
    for (Int i = begin; i < end; ++i) res6[i] = 0.0;
    for (Int i = begin; i < end; ++i) {
      // res5
      if (model_.hasLb(i)) {
        const double xlt = 1.0 * xl[i] + alpha_p * dxl[i];
        const double zlt = 1.0 * zl[i] + alpha_d * dzl[i];
        double prod = xlt * zlt;
        if (prod < sigma_ * mu * kGammaCorrector) {
          // prod is small, we add something positive to res5

          double temp = sigma_ * mu * kGammaCorrector - prod;
          res5[i] += temp;

        } else if (prod > sigma_ * mu / kGammaCorrector) {
          // prod is large, we may subtract something large from res5.
          // limit the amount to subtract to -sigma*mu/gamma

          double temp = sigma_ * mu / kGammaCorrector - prod;
          temp = std::max(temp, -sigma_ * mu / kGammaCorrector);
          res5[i] += temp;
        }
      } else {
        res5[i] = 0.0;
      }
    }

    // res6 (zero above for the columns without an upper bound)
    model_.forUbRuns(begin, end, [&](Int s0, Int s1) {
      for (Int i = s0; i < s1; ++i) {
        const double xut = 1.0 * xu[i] + alpha_p * dxu[i];
        const double zut = 1.0 * zu[i] + alpha_d * dzu[i];
        double prod = xut * zut;
        if (prod < sigma_ * mu * kGammaCorrector) {
          // prod is small, we add something positive to res6

          double temp = sigma_ * mu * kGammaCorrector - prod;
          res6[i] += temp;

        } else if (prod > sigma_ * mu / kGammaCorrector) {
          // prod is large, we may subtract something large from res6.
          // limit the amount to subtract to -sigma*mu/gamma

          double temp = sigma_ * mu / kGammaCorrector - prod;
          temp = std::max(temp, -sigma_ * mu / kGammaCorrector);
          res6[i] += temp;
        }
      }
    });
    it_->residual7Range(res, res7, begin, end);
  });
  it_->res7_pre_for = &res;

  info_.times[kResidualsTime] += clock.stop();
}

bool Solver::shortStepGuard() {
  // Late in the solve, columns far from both bounds with tiny z (Theta^-1
  // far below the x-block regularisation scale) can form directions in which
  // A dx is nearly zero (e.g. flows around a loop of uncongested links). The
  // pivots of the x block give them almost no curvature, so the Newton
  // direction moves them by many times their distance to the bounds and the
  // step collapses to 1e-6..1e-3 for many iterations, each injecting
  // alpha * (solve error) into the residuals; refinement does not help, the
  // direction is accurate for its system. If the predictor's step is short
  // and such columns block it, give them a larger x-block regularisation
  // (a proximal term on those columns only) and solve the predictor again.
  if (options_.nla == kHipoNormalEqString || LS_->type() == kUpLookingType ||
      model_.qp())
    return false;
  double alpha_p, alpha_d;
  stepsToBoundary(alpha_p, alpha_d, it_->delta);
  // the predictor's steps, for centralityCorrectors while delta is unchanged
  guard_alpha_[0] = alpha_p;
  guard_alpha_[1] = alpha_d;
  guard_alpha_valid_ = true;
  if (std::min(alpha_p, alpha_d) >= kGuardAlpha) return false;

  const NewtonDir& d = it_->delta;
  const double near_free = kGuardNearFree * kRegAugmentedFactorHighsPrimal;
  guard_mark_.assign(n_, 0);
  for (Int j : guard_cols_) guard_mark_[j] = 1;
  Int added = 0;
  for (Int j = 0; j < n_; ++j) {
    if (guard_mark_[j] || !(it_->scaling[j] < near_free)) continue;
    double ratio = 1.0;
    if (model_.hasLb(j)) {
      if (d.xl[j] < 0) ratio = std::min(ratio, -it_->xl[j] / d.xl[j]);
      if (d.zl[j] < 0) ratio = std::min(ratio, -it_->zl[j] / d.zl[j]);
    }
    if (model_.hasUb(j)) {
      if (d.xu[j] < 0) ratio = std::min(ratio, -it_->xu[j] / d.xu[j]);
      if (d.zu[j] < 0) ratio = std::min(ratio, -it_->zu[j] / d.zu[j]);
    }
    if (ratio < kGuardRatio) {
      guard_cols_.push_back(j);
      ++added;
    }
  }
  if (added == 0) return false;
  // the predictor is solved again
  guard_alpha_valid_ = false;
  logger_.printInfo(
      "Short-step guard at iteration %d: steps %.1e/%.1e, %d columns (%d)\n",
      (int)iter_, alpha_p, alpha_d, (int)added, (int)guard_cols_.size());
  LS_->clear();
  return true;
}

void Solver::keepGuardColumns() {
  // the guard's columns keep their regularisation while they are nearly free
  if (guard_cols_.empty()) return;
  const double near_free = kGuardNearFree * kRegAugmentedFactorHighsPrimal;
  size_t k = 0;
  for (Int j : guard_cols_)
    if (it_->scaling[j] < near_free) guard_cols_[k++] = j;
  guard_cols_.resize(k);
}

isFailure Solver::centralityCorrectors() {
  // compute stepsizes of current direction
  // (computed by shortStepGuard for the same direction when it ran)
  double alpha_p_old, alpha_d_old;
  if (guard_alpha_valid_) {
    alpha_p_old = guard_alpha_[0];
    alpha_d_old = guard_alpha_[1];
  } else {
    stepsToBoundary(alpha_p_old, alpha_d_old, it_->delta);
  }
  guard_alpha_valid_ = false;

  // work space kept between calls, zero before each solve as when freshly
  // allocated
  NewtonDir& corrector = corrector_;
  if (static_cast<Int>(corrector.x.size()) != n_ ||
      static_cast<Int>(corrector.y.size()) != m_)
    corrector = NewtonDir(m_, n_);

  Int cor;
  for (cor = 0; cor < info_.correctors; ++cor) {
    // the first corrector starts from the direction whose steps were just
    // computed
    const double alpha_old[2] = {alpha_p_old, alpha_d_old};
    residualsMcc(cor == 0 ? alpha_old : nullptr);

    // no clear needed: a successful solve overwrites every entry of
    // corrector, and a failed one clears it before solving again
    if (solveNewtonSystem(corrector)) return true;

    double alpha_p, alpha_d;
    double wp = alpha_p_old * alpha_d_old;
    double wd = wp;
    bestWeight(it_->delta, corrector, wp, wd, alpha_p, alpha_d);

    if (alpha_p < alpha_p_old + kMccIncreaseAlpha * kMccIncreaseMin &&
        alpha_d < alpha_d_old + kMccIncreaseAlpha * kMccIncreaseMin) {
      // reject corrector
      break;
    }

    // accept the primal and / or dual corrector, elementwise with the same
    // expression as vectorAdd(v, 1.0, cor, w)
    const bool accept_p =
        alpha_p >= alpha_p_old + kMccIncreaseAlpha * kMccIncreaseMin;
    const bool accept_d =
        alpha_d >= alpha_d_old + kMccIncreaseAlpha * kMccIncreaseMin;
    NewtonDir& d = it_->delta;
    const double one = 1.0;
    it_->forBlocks(n_, [&](Int begin, Int end) {
      if (accept_p) {
        for (Int i = begin; i < end; ++i)
          d.x[i] = one * d.x[i] + wp * corrector.x[i];
        for (Int i = begin; i < end; ++i)
          d.xl[i] = one * d.xl[i] + wp * corrector.xl[i];
        for (Int i = begin; i < end; ++i)
          d.xu[i] = one * d.xu[i] + wp * corrector.xu[i];
      }
      if (accept_d) {
        for (Int i = begin; i < end; ++i)
          d.zl[i] = one * d.zl[i] + wd * corrector.zl[i];
        for (Int i = begin; i < end; ++i)
          d.zu[i] = one * d.zu[i] + wd * corrector.zu[i];
      }
    });
    if (accept_d) {
      it_->forBlocks(m_, [&](Int begin, Int end) {
        for (Int i = begin; i < end; ++i)
          d.y[i] = one * d.y[i] + wd * corrector.y[i];
      });
    }
    if (accept_p) alpha_p_old = alpha_p;
    if (accept_d) alpha_d_old = alpha_d;

    if (alpha_p > 0.95 && alpha_d > 0.95) {
      // stepsizes are large enough, stop
      ++cor;
      break;
    }

    // else, keep computing correctors
  }

  it_->data.back().correctors = cor;

  return false;
}

void Solver::bestWeight(const NewtonDir& delta, const NewtonDir& corrector,
                        double& wp, double& wd, double& alpha_p,
                        double& alpha_d) const {
  // Find the best primal and dual weights for the corrector in the interval
  // [alpha_p_old * alpha_d_old, 1].
  // Upon return, wp and wd are the optimal weights, alpha_p and alpha_d are
  // the corresponding stepsizes.

  // keep track of best stepsizes
  alpha_p = 0.0;
  alpha_d = 0.0;

  // initial weight
  double w = wp;

  // divide interval into 9 points
  const double step = (1.0 - w) / 8;

  // the weights, generated by the same loop as before the fusion
  constexpr Int kMaxWeights = 16;
  double weights[kMaxWeights];
  Int num_w = 0;
  for (; w <= 1.0; w += step) {
    if (num_w == kMaxWeights) break;
    weights[num_w++] = w;
    if (step == 0.0) break;
  }

  // steps to boundary for all weights, one pass per vector
  double axl[kMaxWeights], axu[kMaxWeights], azl[kMaxWeights],
      azu[kMaxWeights];
  stepsToBoundaryWeights<true>(num_w, weights, it_->xl, delta.xl, corrector.xl,
                               axl);
  stepsToBoundaryWeights<false>(num_w, weights, it_->xu, delta.xu,
                                corrector.xu, axu);
  stepsToBoundaryWeights<true>(num_w, weights, it_->zl, delta.zl, corrector.zl,
                               azl);
  stepsToBoundaryWeights<false>(num_w, weights, it_->zu, delta.zu,
                                corrector.zu, azu);

  // for each weight, save best stepsizes
  for (Int k = 0; k < num_w; ++k) {
    double ap = std::min(axl[k], axu[k]);
    ap = std::min(ap, 1.0);
    double ad = std::min(azl[k], azu[k]);
    ad = std::min(ad, 1.0);
    if (ap > alpha_p) {
      alpha_p = ap;
      wp = weights[k];
    }
    if (ad > alpha_d) {
      alpha_d = ad;
      wd = weights[k];
    }
  }

  // more weights than expected (only if step is tiny): the remaining ones one
  // pass at a time
  if (num_w == kMaxWeights) {
    for (w = weights[kMaxWeights - 1] + step; w <= 1.0; w += step) {
      double ap, ad;
      stepsToBoundary(ap, ad, delta, &corrector, w);
      if (ap > alpha_p) {
        alpha_p = ap;
        wp = w;
      }
      if (ad > alpha_d) {
        alpha_d = ad;
        wd = w;
      }
    }
  }
}

template <bool lo>
void Solver::stepsToBoundaryWeights(Int num_w, const double* w,
                                    const std::vector<double>& x,
                                    const std::vector<double>& dx,
                                    const std::vector<double>& cor,
                                    double* alpha) const {
  // Same as stepToBoundary(x, dx, &cor, w[k], lo) for k = 0..num_w-1, in one
  // pass over the vectors: each alpha[k] goes through the same updates in the
  // same order, with the same expressions, so the results are identical.
  const double damp = 1.0 - 1e3 * std::numeric_limits<double>::epsilon();
  for (Int k = 0; k < num_w; ++k) alpha[k] = 1.0;

  // Most entries cannot block for any weight; they are skipped after one test.
  // The weights are non-decreasing and rounding is monotone, so
  // s_k = dxi + fl(ci * w[k]) is smallest at the first weight (ci >= 0) or at
  // the last one (ci < 0). While every alpha[k] is in [0, 1], xi >= 0 and
  // fl(xi + s_min) >= 0 imply xi + alpha[k] * s_k >= 0 for every k, with or
  // without a fused multiply-add, so the test below is false for all k. NaNs
  // fail the comparisons and take the full path.
  const double w_first = w[0];
  const double w_last = w[num_w - 1];

  // the serial loop over [begin, end) from the given alphas and in_range;
  // with kept, also record the entries that update an alpha or whose test is
  // not monotone in alpha (x < 0 or not finite, or a step not finite), with
  // the alphas after each
  auto range = [&](Int begin, Int end, double* a, bool& in_range,
                   std::vector<Int>* kept, std::vector<double>* kept_a) {
    auto entries = [&](Int s0, Int s1) {
      for (Int i = s0; i < s1; ++i) {
        if (lo && !model_.hasLb(i)) continue;
        const double xi = x[i];
        const double dxi = dx[i];
        const double ci = cor[i];
        const double c_min = ci * (ci >= 0.0 ? w_first : w_last);
        const double s_min = dxi + c_min;
        const double t = xi + s_min;
        if (in_range && xi >= 0.0 && t >= 0.0) continue;
        bool keep = !(xi >= 0.0) || !std::isfinite(xi);
        for (Int k = 0; k < num_w; ++k) {
          double c = ci * w[k];
          if (xi + a[k] * (dxi + c) < 0.0) {
            a[k] = -(xi * damp) / (dxi + c);
            keep = true;
            if (!(a[k] >= 0.0 && a[k] <= 1.0)) in_range = false;
          } else if (!std::isfinite(dxi + c)) {
            keep = true;
          }
        }
        if (kept && keep) {
          kept->push_back(i);
          kept_a->insert(kept_a->end(), a, a + num_w);
        }
      }
    };
    if (lo)
      entries(begin, end);
    else
      model_.forUbRuns(begin, end, entries);
  };

  if (!it_->parallelLarge()) {
    bool in_range = true;
    range(0, n_, alpha, in_range, nullptr, nullptr);
    return;
  }

  // Two phases, bitwise identical to the serial loop (as in stepToBoundary).
  // Phase 1 (parallel): each block runs the serial loop over its entries
  // from alpha = 1 and keeps the entries that may update an alpha. Phase 2
  // (serial): replay the kept entries in index order with the serial loop
  // body. A finite entry with x >= 0 and a finite step that did not update
  // the local alpha la[k] does not update a global alpha g[k] in [0, la[k]]
  // either, and the skip test above holds for any alphas in [0, 1]. So as
  // long as every g[k] stays in [0, la[k]] at every kept entry (and in
  // [0, 1] at every block start), the result is that of the serial loop;
  // otherwise, fall back to the serial loop.
  const Int blocks = (n_ + kParallelRefineBlock - 1) / kParallelRefineBlock;
  if ((Int)weights_kept_.size() < blocks) {
    weights_kept_.resize(blocks);
    weights_kept_alpha_.resize(blocks);
  }
  std::vector<char> block_ok(blocks, 1);
  highs::parallel::for_each(
      0, blocks,
      [&](Int start, Int stop) {
        for (Int b = start; b < stop; ++b) {
          weights_kept_[b].clear();
          weights_kept_alpha_[b].clear();
          const Int begin = b * kParallelRefineBlock;
          const Int end = std::min(n_, begin + kParallelRefineBlock);
          double la[16];
          for (Int k = 0; k < num_w; ++k) la[k] = 1.0;
          bool in_range = true;
          range(begin, end, la, in_range, &weights_kept_[b],
                &weights_kept_alpha_[b]);
          block_ok[b] = in_range;
        }
      },
      it_->parvecGrain(blocks));

  bool ok = true;
  for (Int b = 0; b < blocks && ok; ++b) {
    if (!block_ok[b]) {
      ok = false;
      break;
    }
    for (Int k = 0; k < num_w; ++k)
      if (!(alpha[k] >= 0.0 && alpha[k] <= 1.0)) ok = false;
    const std::vector<Int>& kept = weights_kept_[b];
    const double* kept_a = weights_kept_alpha_[b].data();
    for (size_t e = 0; e < kept.size() && ok; ++e) {
      const Int i = kept[e];
      const double xi = x[i];
      const double dxi = dx[i];
      const double ci = cor[i];
      for (Int k = 0; k < num_w; ++k) {
        double c = ci * w[k];
        if (xi + alpha[k] * (dxi + c) < 0.0)
          alpha[k] = -(xi * damp) / (dxi + c);
        if (!(alpha[k] >= 0.0 && alpha[k] <= kept_a[e * num_w + k]))
          ok = false;
      }
    }
  }
  if (!ok) {
    for (Int k = 0; k < num_w; ++k) alpha[k] = 1.0;
    bool in_range = true;
    range(0, n_, alpha, in_range, nullptr, nullptr);
  }
}

shouldTerminate Solver::checkIterate() {
  bool terminate = false;

  // one branch-free pass per vector in the usual case of a finite iterate;
  // makeStepAndIndicators records both tests for the iterate it made
  const bool cached = it_->step_checks_valid;
  it_->step_checks_valid = false;
  const bool finite = cached ? it_->step_finite : it_->isFinite();

  if (!finite && it_->isNan()) {
    logger_.printInfo("\nIterate is nan\n");
    info_.error = kErrorNan;
    terminate = true;
  } else if (!finite && it_->isInf()) {
    logger_.printInfo("\nIterate is inf\n");
    info_.error = kErrorNan;
    terminate = true;
  } else if (!std::isfinite(it_->pinf) || !std::isfinite(it_->dinf) ||
             !std::isfinite(it_->pdgap) || !std::isfinite(it_->mu)) {
    logger_.printInfo("\nResiduals are nan or inf\n");
    info_.error = kErrorNan;
    terminate = true;
  } else if (cached ? it_->step_negative : it_->hasNegativeComponent()) {
    for (Int i = 0; i < n_; ++i) {
      if ((model_.hasLb(i) && it_->xl[i] < 0) ||
          (model_.hasLb(i) && it_->zl[i] < 0) ||
          (model_.hasUb(i) && it_->xu[i] < 0) ||
          (model_.hasUb(i) && it_->zu[i] < 0)) {
        logger_.printInfo("\nIterate has negative component\n");
        info_.error = kErrorNegativeComponent;
        terminate = true;
      }
    }
  }

  if (info_.error == kErrorNan) handOffAfterNan();

  return terminate;
}

void Solver::handOffAfterNan() {
  // A nan or inf iterate or direction is a breakdown of the linear algebra,
  // like stagnation: hand the best (finite) iterate stored so far to IPX
  // instead of failing. Without a stored iterate, or if IPX is not used, keep
  // the error.
  if (info_.error != kErrorNan || it_->best_iter < 0 || !refinementIsOn())
    return;
  if (getStatus2() != kStatusNotSet) return;

  logger_.print("Nan or inf detected, restarting from the best iterate\n");
  info_.error = kOk;
  if (getStatus1() == kStatusOptimal) {
    assert(crossoverIsOn());
    setStatus2(kStatusNoProgress);
  } else {
    setStatus1(kStatusNoProgress);
  }
  // Force the reset: the current iterate (or its free-variable adjustment)
  // may be the one that failed, even when it was stored as the best.
  resetToBestIter(-1);
}

shouldTerminate Solver::checkStagnation() {
  std::stringstream log_stream;
  bool stagnation = it_->stagnation(log_stream);
  logger_.printInfo(log_stream.str().c_str());
  return stagnation;
}

bool Solver::primalInfeasibilityCertified() const {
  // Farkas: Ax = b, lb <= x <= ub is infeasible if b^T y > sup y^T A x over
  // the bounds. The free variables' bounds are artificial (adjustFreeVars
  // moves them): infinite here.
  const std::vector<double>& y = it_->y;
  double y_norm = 0.0;
  for (Int i = 0; i < m_; ++i) y_norm = std::max(y_norm, std::abs(y[i]));
  if (!(y_norm > 0.0) || !std::isfinite(y_norm)) return false;

  std::vector<HighsBool> is_free(n_, false);
  for (Int j : model_.freeVars()) is_free[j] = true;

  const HighsSparseMatrix& A = model_.A();
  double sup = 0.0;
  for (Int j = 0; j < n_; ++j) {
    double w = 0.0;
    for (Int el = A.start_[j]; el < A.start_[j + 1]; ++el)
      w += A.value_[el] * y[A.index_[el]];
    const double lb = is_free[j] ? -kHighsInf : model_.lb(j);
    const double ub = is_free[j] ? kHighsInf : model_.ub(j);
    const double bound = w > 0.0 ? ub : lb;
    if (std::isfinite(bound)) {
      sup += w * bound;
      continue;
    }
    // no bound on this side: the ray needs (A^T y)_j = 0 there, up to the
    // c_j and the dual residual r4_j of A^T y = c - zl + zu - r4 (z = 0 on
    // this side), which y / |y| loses as y grows
    const double c = model_.c()[j];
    const double tol =
        kInfeasCertZeroTol * y_norm * std::max(1.0, model_.infNormCols(j)) +
        std::abs(it_->res.r4[j]);
    if (w > std::max(c, 0.0) + tol || w < std::min(c, 0.0) - tol)
      return false;
  }

  double by = 0.0;
  double b_norm = 0.0;
  for (Int i = 0; i < m_; ++i) {
    by += model_.b()[i] * y[i];
    b_norm = std::max(b_norm, std::abs(model_.b()[i]));
  }
  return by - sup > kInfeasCertMargin * y_norm * (1.0 + b_norm);
}

bool Solver::dualInfeasibilityCertified() const {
  // Ray: A d = 0, c^T d < 0, d in the recession cone of the bounds (d_j >= 0
  // with only a lower bound, <= 0 with only an upper bound, 0 if boxed). The
  // candidate is the last primal direction projected onto that cone. The
  // free variables' bounds are artificial (adjustFreeVars moves them):
  // infinite here.
  const std::vector<double>& dx = it_->delta.x;
  if ((Int)dx.size() != n_) return false;

  std::vector<HighsBool> is_free(n_, false);
  for (Int j : model_.freeVars()) is_free[j] = true;

  std::vector<double> d(n_, 0.0);
  double d_norm = 0.0;
  double c_norm = 0.0;
  double cd = 0.0;
  for (Int j = 0; j < n_; ++j) {
    const bool has_lb = !is_free[j] && std::isfinite(model_.lb(j));
    const bool has_ub = !is_free[j] && std::isfinite(model_.ub(j));
    double v = dx[j];
    if (has_lb && has_ub)
      v = 0.0;
    else if (has_lb)
      v = std::max(v, 0.0);
    else if (has_ub)
      v = std::min(v, 0.0);
    d[j] = v;
    d_norm = std::max(d_norm, std::abs(v));
    c_norm = std::max(c_norm, std::abs(model_.c()[j]));
    cd += model_.c()[j] * v;
  }
  if (!(d_norm > 0.0) || !std::isfinite(d_norm)) return false;
  if (!(cd < -kInfeasCertMargin * d_norm * std::max(1.0, c_norm)))
    return false;

  const HighsSparseMatrix& A = model_.A();
  std::vector<double> ad(m_, 0.0);
  std::vector<double> row_norm(m_, 0.0);
  for (Int j = 0; j < n_; ++j) {
    for (Int el = A.start_[j]; el < A.start_[j + 1]; ++el) {
      const Int i = A.index_[el];
      ad[i] += A.value_[el] * d[j];
      row_norm[i] = std::max(row_norm[i], std::abs(A.value_[el]));
    }
  }
  for (Int i = 0; i < m_; ++i) {
    if (std::abs(ad[i]) >
        kInfeasCertZeroTol * d_norm * std::max(1.0, row_norm[i]))
      return false;
  }
  return true;
}

void Solver::resetBreakdown() {
  breakdown_iter_ = 0;
  breakdown_short_step_ = false;
}

bool Solver::checkBreakdown() {
  // Breakdown of the linear solver: if the backward error of the Newton
  // system after iterative refinement stays large and, over these
  // iterations, none of the measures that are not yet within tolerance
  // (pinf, dinf, gap) gets meaningfully closer to it, the directions are not
  // useful (even if the step lengths are not short): treat it as stagnation.
  const double value[3] = {it_->pinf, it_->dinf, it_->pdgap};
  const double tol[3] = {options_.feasibility_tol, options_.feasibility_tol,
                         options_.optimality_tol};
  const double omega = it_->data.back().omega;

  if (omega <= kOmegaBreakdown) {
    breakdown_iter_ = 0;
    return false;
  }

  bool improved = false;
  if (breakdown_iter_ > 0) {
    for (Int k = 0; k < 3; ++k)
      if (value[k] > tol[k] &&
          value[k] < kBreakdownProgress * breakdown_ref_[k])
        improved = true;
  }

  if (breakdown_iter_ == 0 || improved) {
    // start a new window of inaccurate iterations from this iterate
    for (Int k = 0; k < 3; ++k) breakdown_ref_[k] = value[k];
    breakdown_iter_ = 1;
    breakdown_short_step_ = false;
    return false;
  }

  ++breakdown_iter_;
  // a short step inside the window of inaccurate iterations
  if (it_->bad_iter_ > 0) {
    breakdown_short_step_ = true;
    dropBadPivots();
  }
  if (breakdown_iter_ > kMaxBadIter) {
    logger_.print("Linear solver breakdown, backward error %.1e\n", omega);
    return true;
  }
  return false;
}

void Solver::dropBadPivots() {
  // An inaccurate direction that blocks the step, on the normal equations:
  // from now on, factorise A Theta A^T with the pivots that dynamic
  // regularisation would perturb (a column below the threshold: rows whose
  // columns are all at their bounds) replaced by a huge value. The threshold
  // value amplifies the components of dy along them (directions of 1e9-1e19
  // that block the step after a few e-14 of it); the huge value drops them
  // (Wright 1999).
  if (dropping_bad_pivots_ || options_.nla != kHipoNormalEqString) return;
  if (!LS_->dropBadPivots()) return;
  dropping_bad_pivots_ = true;
  logger_.print("Inaccurate short steps: dropping bad pivots\n");
}

bool Solver::stillProgressing() {
  // Short steps can still make slow but steady progress: over the last
  // 2*kMaxBadIter iterations every measure that is not yet within tolerance
  // (pinf, dinf, gap) fell below kBreakdownProgress times its value (the same
  // notion of meaningful progress as in checkBreakdown). Postpone the
  // stagnation stop while this holds, up to kMaxIterDefault iterations.
  const Int window = 2 * kMaxBadIter;
  const Int len = progress_hist_.size();
  if (len <= window || iter_ >= kMaxIterDefault) return false;

  const double tol[3] = {options_.feasibility_tol, options_.feasibility_tol,
                         options_.optimality_tol};
  const std::array<double, 3>& now = progress_hist_.back();
  const std::array<double, 3>& old = progress_hist_[len - 1 - window];

  bool progressing = false;
  for (Int k = 0; k < 3; ++k) {
    if (now[k] <= tol[k]) continue;
    if (!(now[k] < kBreakdownProgress * old[k])) return false;
    progressing = true;
  }

  if (progressing && !postponed_) {
    postponed_ = true;
    logger_.print("Short steps, but still converging: continue\n");
  }
  return progressing;
}

shouldTerminate Solver::checkBadIter() {
  bool terminate = false;
  bool stagnation = iter_ > 0 ? checkStagnation() : false;
  const bool breakdown = iter_ > 0 && checkBreakdown();
  if (breakdown) stagnation = true;
  const bool no_progress_after_retry =
      !stagnation && noProgressAfterRetry();
  if (no_progress_after_retry) stagnation = true;
  const bool long_step_stall =
      iter_ > 0 && !stagnation && noProgressLongSteps();
  if (long_step_stall) stagnation = true;

  // Short steps alone do not stop the ipm while it is still converging at a
  // rate that reaches the tolerances soon (an IPX restart costs more).
  // Postponing only pays when stopping now would hand the iterate to IPX: if
  // the stop would end the ipm and HiGHS accepts the iterate (KKT check, as
  // below), stop now.
  bool kkt_checked = false;
  bool kkt_ok = false;
  if (stagnation && !breakdown && it_->stagnation_short_steps_only_) {
    const bool stop_ends_ipm =
        !canSwitchToMultifrontal() && getStatus1() != kStatusOptimal;
    if (stop_ends_ipm) {
      kkt_checked = true;
      kkt_ok = checkTerminationKkt() && stagnatedIterateAcceptable();
    }
    if (!kkt_ok && stillProgressing()) stagnation = false;
  }

  // check for infeasibility
  bool mu_is_large =
      it_->best_mu > 0.0 ? it_->mu > it_->best_mu * kDivergeTol : false;
  bool pobj_is_very_large =
      it_->pobj <
      -std::max(std::abs(it_->dobj) * kDivergeTol * kDivergeTol, 1.0);
  bool dobj_is_very_large =
      it_->dobj >
      std::max(std::abs(it_->pobj) * kDivergeTol * kDivergeTol, 1.0);
  bool clearly_infeasible =
      iter_ > 5 && (pobj_is_very_large || dobj_is_very_large);

  if (stagnation || mu_is_large || clearly_infeasible) {
    bool pobj_is_larger =
        it_->pobj < -std::max(std::abs(it_->dobj) * kDivergeTol, 1.0);
    bool dobj_is_larger =
        it_->dobj > std::max(std::abs(it_->pobj) * kDivergeTol, 1.0);

    // A diverging dual objective also comes from y growing by r1 / Rd on
    // rows whose residual the regularisation absorbs, on a feasible problem:
    // without a Farkas certificate, handle the iterate as a stagnation
    if (!pobj_is_larger && dobj_is_larger && !primalInfeasibilityCertified()) {
      logger_.print(
          "Dual objective diverging without an infeasibility certificate\n");
      dobj_is_larger = false;
      stagnation = true;
    }

    // Likewise a diverging primal objective needs a primal ray (LPs only)
    if (pobj_is_larger && !model_.qp() && !dualInfeasibilityCertified()) {
      logger_.print(
          "Primal objective diverging without an unboundedness certificate\n");
      pobj_is_larger = false;
      stagnation = true;
    }

    if (pobj_is_larger) {
      // problem is likely to be primal unbounded, i.e. dual infeasible
      logger_.print("=== Dual infeasible\n");
      setStatus(kStatusDualInfeasible);
      terminate = true;
    } else if (dobj_is_larger) {
      // problem is likely to be dual unbounded, i.e. primal infeasible
      logger_.print("=== Primal infeasible\n");
      setStatus(kStatusPrimalInfeasible);
      terminate = true;
    } else if (stagnation) {
      if (switchToMultifrontal()) {
        logger_.printInfo("Switching to FactorHighs because of no progress\n");
        resetToBestIter(iter_);
      } else if (breakdown && retryWithLargerReg()) {
        resetToBestIter(iter_);
      } else {
        if (getStatus1() == kStatusOptimal) {
          assert(crossoverIsOn());
          setStatus2(kStatusNoProgress);
          resetToBestIter(iter_);
        } else {
          // After a breakdown of the linear solver the iterate is stuck
          // short of the tolerances; do not accept it without a basis, hand
          // it to IPX (whose crossover recovers one) instead.
          bool accept =
              !breakdown &&
              (kkt_checked ? kkt_ok
                           : checkTerminationKkt() &&
                                 stagnatedIterateAcceptable());
          // An iterate frozen after a breakdown retry outside the guard's
          // limits: the next retry, if one is left, before handing off to
          // IPX
          if (!accept && !breakdown && breakdown_retries_ > 0 &&
              retryWithLargerReg(true)) {
            resetToBestIter(iter_);
            return false;
          }
          if (accept) {
            logger_.printw(
                "HiPO stagnated but HiGHS considers the solution "
                "acceptable\n");
            logger_.print("=== Primal-dual feasible point found\n");
            setStatus1(kStatusOptimal);
            stagnation_accepted_ = true;
            exit_certified_ = true;
          } else {
            setStatus1(kStatusNoProgress);
            // A breakdown, or no progress after a retry, means kMaxBadIter
            // iterations without progress: the iterate is frozen. If its
            // best point is near-optimal, IPX's IPM from it is as stuck as
            // HiPO (or fails on its first KKT solve): cross over from it
            // directly, as after a long-step stall. Crossover only builds a
            // basis from the point, so a point computed with the larger
            // regularisation of a retry is kept: it is the closest one.
            skip_ipm_handoff_ = long_step_stall;
            if (!long_step_stall && (breakdown || no_progress_after_retry)) {
              resetToBestIter(iter_);
              skip_ipm_handoff_ = frozenNearOptimal();
            }
            if (!skip_ipm_handoff_ || long_step_stall)
              resetToBestBeforeRetry();
          }
        }

        terminate = true;
      }
    }
  }

  return terminate;
}

shouldTerminate Solver::checkTermination() {
  bool feasible = it_->pinf < options_.feasibility_tol &&
                  it_->dinf < options_.feasibility_tol;
  bool optimal = it_->pdgap < options_.optimality_tol;

  bool terminate = false;

  if (feasible && optimal) {
    if (crossoverIsOn()) {
      if (getStatus1() != kStatusOptimal) {
        logger_.print("=== Primal-dual feasible point found\n");
        setStatus1(kStatusOptimal);
      }
      // Hand over only a point that IPX's start test accepts (else IPX runs
      // IPM iterations of its own), and not before HiPO's own estimate says
      // so: on its own, IPX's test can accept earlier iterates, from which
      // crossover ends imprecise and the simplex clean-up is long.
      bool ready_for_crossover =
          it_->infeasAfterDropping() < options_.crossover_tol &&
          ipxStartDropResidual() < options_.crossover_tol;
      if (ready_for_crossover) {
        logger_.print("=== Ready for crossover\n");
        terminate = true;
      }

    } else {
      // An iterate that meets the tolerances only after a breakdown retry
      // solves the system perturbed by the larger regularisation: pinf
      // (relative to the norm of the rhs) and the KKT check can pass while
      // single rows are violated well above the tolerance. Handing it to
      // IPX, whose IPM accepts it on its own norm-relative residuals and
      // then skips crossover, returned those rows as an optimal solution.
      // Judge it like every other optimal exit: if it passes the KKT check,
      // the exit certificate (certifyOptimalExit, after the dual polish)
      // decides, and a failing point crosses over from the iterate without
      // IPX iterations (the frozen near-optimal route).
      if (breakdown_retries_ > 0 && !model_.qp()) {
        logger_.print("Tolerances met after breakdown retry\n");
        if (checkTerminationKkt()) {
          logger_.print("=== Primal-dual feasible point found\n");
          setStatus1(kStatusOptimal);
          return true;
        }
        setStatus1(kStatusNoProgress);
        skip_ipm_handoff_ = frozenNearOptimal();
        if (!skip_ipm_handoff_) resetToBestBeforeRetry();
        return true;
      }
      terminate = model_.qp() ? true : checkTerminationKkt();
      if (terminate) {
        logger_.print("=== Primal-dual feasible point found\n");
        setStatus1(kStatusOptimal);
      }
    }
  }

  return terminate;
}

isSuccess Solver::checkTerminationKkt() {
  if (model_.qp()) {
    // Not yet implemented for QP
    logger_.printInfo("kktCheck skipped for QP\n");
    return false;

  } else {
    // LP check
    logger_.printInfo("Solution may be optimal, perform kktCheck\n");
    HighsModelStatus model_status = HighsModelStatus::kOptimal;
    HighsInfo highs_info;
    HighsSolution highs_solution;

    // Allow kktCheck to print only in debug mode (this is a copy of highs
    // options, not the original)
    Hoptions_.output_flag = logger_.debug(2);

    if (!model_.lpOrig()) return false;

    // Column duals zl - zu as the solver holds them (false): this check is a
    // termination test and keeps its own measure of the dual residual
    getHipoNonVertexSolution(Hoptions_, *model_.lpOrig(), model_.n_orig(),
                             model_.m_orig(), model_.rhsOrig(),
                             model_.constraintsOrig(), *this, model_status,
                             highs_solution, false);

    lpNoBasisKktCheck(model_status, highs_info, *model_.lpOrig(),
                      highs_solution, Hoptions_, "During HiPO solve");

    if (model_status == HighsModelStatus::kOptimal) {
      logger_.printInfo("Check successful\n");
      return true;
    } else
      logger_.printInfo("Check failed\n");
  }

  return false;
}

bool Solver::stagnatedIterateAcceptable() {
  return exitCertificate("stagnation");
}

bool Solver::exitCertificate(const char* where) {
  // HiGHS's KKT check judges residuals relative to whole-vector norms, so on
  // rows or columns with large terms or tiny bounds it accepts iterates whose
  // row violation, column dual infeasibility or objective gap is well above
  // the tolerances. Recompute them on the original lp, each row's violation
  // relative to the size of its terms and each column's dual infeasibility
  // relative to the size of its own terms.
  const HighsLp* lp = model_.lpOrig();
  if (!lp || model_.qp()) return false;

  HighsSolution sol;
  getHipoNonVertexSolution(Hoptions_, *lp, model_.n_orig(), model_.m_orig(),
                           model_.rhsOrig(), model_.constraintsOrig(), *this,
                           HighsModelStatus::kOptimal, sol);
  const HighsInt n = lp->num_col_;
  const HighsInt m = lp->num_row_;
  if ((HighsInt)sol.col_value.size() != n ||
      (HighsInt)sol.row_dual.size() != m)
    return false;

  const std::vector<double>& x = sol.col_value;
  const std::vector<double>& y = sol.row_dual;
  const double sense = lp->sense_ == ObjSense::kMaximize ? -1.0 : 1.0;

  // activity, sum |a_ij x_j| per row, z = c - A^T y and sum |a_ij y_i| per
  // column
  std::vector<double> ax(m, 0.0), axabs(m, 0.0), z(n), atyabs(n, 0.0);
  for (HighsInt j = 0; j < n; ++j) z[j] = lp->col_cost_[j];
  const HighsSparseMatrix& a = lp->a_matrix_;
  const bool colwise = a.isColwise();
  const HighsInt num_vec = colwise ? n : m;
  for (HighsInt k = 0; k < num_vec; ++k) {
    for (HighsInt el = a.start_[k]; el < a.start_[k + 1]; ++el) {
      const HighsInt i = colwise ? a.index_[el] : k;
      const HighsInt j = colwise ? k : a.index_[el];
      const double v = a.value_[el];
      ax[i] += v * x[j];
      axabs[i] += std::abs(v * x[j]);
      z[j] -= v * y[i];
      atyabs[j] += std::abs(v * y[i]);
    }
  }

  const double inf = kHighsInf;
  double row_res = 0.0, row_res_abs = 0.0, dual_res = 0.0;
  double dobj = 0.0;
  for (HighsInt i = 0; i < m; ++i) {
    const double lo = lp->row_lower_[i], hi = lp->row_upper_[i];
    double v = 0.0, scale = axabs[i];
    if (lo > -inf && lo - ax[i] > v) {
      v = lo - ax[i];
      scale = std::max(scale, std::abs(lo));
    }
    if (hi < inf && ax[i] - hi > v) {
      v = ax[i] - hi;
      scale = std::max(scale, std::abs(hi));
    }
    row_res_abs = std::max(row_res_abs, v);
    row_res = std::max(row_res, v / (1.0 + scale));
    const double yi = sense * y[i];
    if (lo > -inf && yi > 0) dobj += yi * lo;
    if (hi < inf && yi < 0) dobj += yi * hi;
    if (lo <= -inf && yi > 0) dual_res = std::max(dual_res, yi);
    if (hi >= inf && yi < 0) dual_res = std::max(dual_res, -yi);
  }
  // A bound that presolve implied (infinite in the original LP) excuses a
  // wrong-signed column dual only as far as postsolve can move it into a row
  // dual: the rest is dual infeasible in the original LP
  const std::vector<char>* implied =
      col_implied_bound_ && (HighsInt)col_implied_bound_->size() == n &&
              (HighsInt)sol.col_dual.size() == n
          ? col_implied_bound_
          : nullptr;
  const double dual_tol = kAcceptDualResMult * options_.feasibility_tol;
  HighsInt num_implied_fail = 0;
  // Stationarity of the column duals returned to HiGHS: their distance from
  // z = c - A^T y, per column relative to its dual scale (the returned
  // solution sets them to z, so this guards that the point certified is the
  // point returned)
  const bool have_col_dual = (HighsInt)sol.col_dual.size() == n;
  double stat_res = have_col_dual ? 0.0 : inf;
  double pobj = lp->offset_;
  for (HighsInt j = 0; j < n; ++j) {
    const double lo = lp->col_lower_[j], hi = lp->col_upper_[j];
    pobj += lp->col_cost_[j] * x[j];
    if (lo > -inf && lo - x[j] > 0)
      row_res = std::max(row_res, (lo - x[j]) / (1.0 + std::abs(lo)));
    if (hi < inf && x[j] - hi > 0)
      row_res = std::max(row_res, (x[j] - hi) / (1.0 + std::abs(hi)));
    const double zj = sense * z[j];
    const double dscale =
        1.0 + std::max(std::abs(lp->col_cost_[j]), atyabs[j]);
    if (have_col_dual)
      stat_res =
          std::max(stat_res, std::abs(z[j] - sol.col_dual[j]) / dscale);
    if (lo <= -inf && zj > 0) dual_res = std::max(dual_res, zj / dscale);
    if (hi >= inf && zj < 0) dual_res = std::max(dual_res, -zj / dscale);
    const char imp = implied ? (*implied)[j] : 0;
    if (imp) {
      // Postsolve moves only the solver's own column dual (zl - zu, if above
      // the dual feasibility tolerance) into the dual of the row that implied
      // the bound; the rest of z = c - A^T y stays on the column, whose
      // original bound on that side is infinite.
      double dj = sense * sol.col_dual[j];
      if (std::abs(dj) <= Hoptions_.dual_feasibility_tolerance) dj = 0.0;
      const double rest = zj - dj;
      double v = 0.0;
      if ((imp & 1) && dj >= 0 && rest > 0) v = rest;
      if ((imp & 2) && dj <= 0 && rest < 0) v = -rest;
      v /= dscale;
      dual_res = std::max(dual_res, v);
      if (v > dual_tol) ++num_implied_fail;
    }
    if (std::abs(zj) <= kCertZeroDualRel * dscale) continue;
    if (lo > -inf && zj > 0) dobj += zj * lo;
    if (hi < inf && zj < 0) dobj += zj * hi;
  }
  dobj = sense * (sense * lp->offset_ + dobj);
  const double gap =
      std::abs(pobj - dobj) / (1.0 + std::abs(pobj) + std::abs(dobj));

  const double row_tol = kAcceptRowResMult * options_.feasibility_tol;
  const double gap_tol = kAcceptGapMult * options_.optimality_tol;
  const bool ok = row_res <= row_tol && dual_res <= dual_tol &&
                  gap <= gap_tol && stat_res <= dual_tol;
  logger_.print(
      "HiPO exit certificate (%s): primal %.2e (abs %.2e, limit %.1e), "
      "dual %.2e (limit %.1e), gap %.2e (limit %.1e), returned column duals "
      "%.2e: %s\n",
      where, row_res, row_res_abs, row_tol, dual_res, dual_tol, gap, gap_tol,
      stat_res, ok ? "pass" : "fail");
  if (num_implied_fail)
    logger_.print("HiPO exit certificate (%s): %d columns dual infeasible "
                  "on bounds implied by presolve\n",
                  where, (int)num_implied_fail);
  if (!ok) exit_cert_failed_ = true;
  return ok;
}

shouldTerminate Solver::checkInterrupt() {
  bool terminate = false;
  Int status = control_.interruptCheck(iter_);
  if (status) {
    setStatus((Status)status);
    terminate = true;
  }
  return terminate;
}

void Solver::resetToBestIter(Int iter, bool print) {
  bool did_reset = it_->resetBest(iter);
  if (did_reset && print) printOutput(true);
}

void Solver::resetToBestBeforeRetry() {
  // Iterates computed with the larger regularisation of a breakdown retry
  // solve a perturbed system; IPX would accept a converged one as it is. Hand
  // IPX the best iterate from before the first retry instead.
  if (breakdown_retries_ > 0) it_->restoreFallback();
  resetToBestIter(iter_);
}

isFailure Solver::initialiseLinearSolver() {
  LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, regul_, info_,
                                  it_->data, logger_, control_));
  if (!LS_) {
    info_.error = kErrorFailedAllocation;
    return true;
  }
  if (nla_adopt_)
    static_cast<FactorHighsSolver*>(LS_.get())->adoptNla(std::move(nla_adopt_));
  info_.error = LS_->setup();
  if (info_.error) return true;

  LS_->clear();

  // Use uplooking factorisation instead of multifrontal, see
  // upLookingPreferred
  const bool should_switch_to_uplooking = upLookingPreferred(
      LS_->flops(), LS_->nz(), LS_->spops(), kkt_->n());

  bool do_switch;
  if (options_.factor == kHipoFactorMultifrontal)
    do_switch = false;
  else if (options_.factor == kHipoFactorUplooking)
    do_switch = true;
  else
    do_switch = should_switch_to_uplooking;

  // the up-looking solver replaces the multifrontal one, which must first
  // finish the choice of Newton system
  if (do_switch && pendingNla() && settleNla()) {
    nla_restart_ = true;
    return true;
  }

  // Up-looking may later switch to multifrontal, so check for that too
  LS_->checkMemory();

  if (do_switch) {
    LS_.reset(
        new UpLookingSolver(*kkt_, info_, it_->data, regul_, model_, control_));
    if (!LS_) {
      info_.error = kErrorFailedAllocation;
      return true;
    }
    LS_->setup();
    LS_->clear();
  }

  return false;
}

FactorHighsSolver* Solver::pendingNla() const {
  if (!LS_ || LS_->type() != kFactorHighsType) return nullptr;
  FactorHighsSolver* fhs = static_cast<FactorHighsSolver*>(LS_.get());
  return fhs->nlaPending() ? fhs : nullptr;
}

bool Solver::settleNla() {
  FactorHighsSolver* fhs = pendingNla();
  assert(fhs);
  const bool restart = fhs->resolveNla();
  if (!restart) nla_bounds_ = Model::BoundsState{};
  return restart;
}

bool Solver::objectiveScaledRestartWanted() const {
  // After the unscaled solve failed into a hand-off to IPX's IPM (no
  // progress, not a frozen near-optimal point), with costs far above the
  // reference after column scaling (measure > 8 x 1e6), solve again from
  // scratch with the objective scaled by 2^-k, in place of IPX's IPM, which
  // diverges from such points. A solve that converges in
  // HiPO, or hands off a frozen near-optimal point, never gets here.
  const double measure = model_.objMeasure();
  return !model_.qp() && statusNeedsRefinement() && refinementIsOn() &&
         !skip_ipm_handoff_ && model_.objScale() == 1.0 &&
         std::isfinite(measure) && measure > 8.0 * kObjScaleRef;
}

shouldTerminate Solver::earlyObjectiveScaledRestart() {
  // With costs far above the reference (the gate of the restart above), a
  // primal residual that stops falling under short steps does not recover in
  // the unscaled run: it crawls until the no-progress stop that starts the
  // objective-scaled restart anyway. End the unscaled run
  // at the first such stall instead: pinf above the feasibility tolerance and
  // fallen less than 2x over the last 15 iterations, with a median step
  // min(alpha_p, alpha_d) below 0.2 over them, from iteration 35 on.
  const Int kWindow = 15;
  const Int kMinIter = 35;
  const double measure = model_.objMeasure();
  if (model_.qp() || !refinementIsOn() || model_.objScale() != 1.0 ||
      !(std::isfinite(measure) && measure > 8.0 * kObjScaleRef))
    return false;

  if ((Int)stall_pinf_.size() <= iter_) {
    stall_pinf_.resize(iter_ + 1, kHighsInf);
    stall_alpha_.resize(iter_ + 1, kHighsInf);
  }
  stall_pinf_[iter_] = it_->pinf;
  stall_alpha_[iter_] = std::min(alpha_primal_, alpha_dual_);

  // Only while the run is still far from optimal: a relative primal-dual gap
  // above 1 (|pobj - dobj| above the mean of their magnitudes). A short-step
  // pinf plateau with a small gap is the end game of a run that usually still
  // converges in HiPO (the stall rule alone fires on such runs; with the gap
  // guard it fires only on unscaled runs that end in no progress).
  if (iter_ < kMinIter || getStatus1() == kStatusOptimal ||
      !(it_->pinf > options_.feasibility_tol) || !(it_->pdgap > 1.0))
    return false;
  const double old_pinf = stall_pinf_[iter_ - kWindow];
  if (!std::isfinite(old_pinf) ||
      !(old_pinf < 2.0 * std::max(it_->pinf, 1e-300)))
    return false;
  std::vector<double> alpha(stall_alpha_.begin() + (iter_ - kWindow + 1),
                            stall_alpha_.begin() + (iter_ + 1));
  std::nth_element(alpha.begin(), alpha.begin() + alpha.size() / 2,
                   alpha.end());
  if (!(alpha[alpha.size() / 2] < 0.2)) return false;

  logger_.print(
      "Primal stall with large costs: ending the unscaled run (pinf %.2e, "
      "%.2e %d iterations ago)\n",
      it_->pinf, old_pinf, (int)kWindow);
  setStatus1(kStatusNoProgress);
  skip_ipm_handoff_ = false;
  return true;
}

void Solver::restartObjectiveScaled() {
  const double measure = model_.objMeasure();
  const int k = static_cast<int>(std::ceil(std::log2(measure / kObjScaleRef)));
  const double s = std::ldexp(1.0, -k);
  const Int iter_before = iter_;
  logger_.print(
      "\nHiPO made no progress: restarting with the objective scaled by 2^%d "
      "(|c| measure %.3g)\n",
      -k, measure);

  model_.scaleObjective(s);

  // The objective scale changes no KKT entry pattern: keep the KKT structure
  // and its analyse (NE / AS choice, ordering, symbolic) for the scaled solve
  // instead of analysing again. The symbolic moves into the next
  // FactorHighsSolver (adoptNla), which is built on the new iterate's data.
  std::unique_ptr<NlaChoice> kept;
  if (kkt_ && !kkt_->S.empty() && (kkt_->isAS() || kkt_->isNE())) {
    kept.reset(new NlaChoice);
    kept->keep_analysis = true;
    kept->keep_on_AS = kkt_->isAS();
    const FactorHighsSolver* fhs =
        LS_ && LS_->type() == kFactorHighsType
            ? static_cast<const FactorHighsSolver*>(LS_.get())
            : nullptr;
    if (kept->keep_on_AS) {
      kept->symb_AS = std::move(kkt_->S);
      kept->ordering_AS_final = fhs ? fhs->orderingAS() : "kept";
    } else {
      kept->symb_NE = std::move(kkt_->S);
      kept->ordering_NE = fhs ? fhs->orderingNE() : "kept";
    }
    kkt_->S = Symbolic{};
    kkt_->hide_NE = false;
  }
  const double t_analyse = info_.times[kAnalyseTime];
  const double t_analyse_AS = info_.times[kAnalyseTime_AS];
  const double t_analyse_NE = info_.times[kAnalyseTime_NE];

  reset();
  if (kept) {
    info_.times[kAnalyseTime] = t_analyse;
    info_.times[kAnalyseTime_AS] = t_analyse_AS;
    info_.times[kAnalyseTime_NE] = t_analyse_NE;
  }
  breakdown_short_step_ = false;
  progress_hist_.clear();
  postponed_ = false;
  obj_hist_.clear();
  absorbed_work_.clear();
  refine_correction_ = NewtonDir{0, 0};
  refine_temp_ = NewtonDir{0, 0};
  corrector_ = NewtonDir{0, 0};
  res7_.clear();
  res8_.clear();
  res8_temp_.clear();
  guard_cols_.clear();
  guard_mark_.clear();
  guard_scaling_.clear();
  status_phase1 = kStatusNotSet;
  status_phase2 = kStatusNotSet;
  nla_adopt_ = std::move(kept);
  nla_bounds_ = Model::BoundsState{};

  it_.reset(new Iterate(model_, info_, regul_));
  it_->diagnostics = logger_.debug(1);
  iter_before_restart_ = iter_before;
}

void Solver::restartFresh() {
  // Start the ipm again from scratch, on NE or on another AS ordering, as if
  // it had been chosen before the first iteration: drop everything the
  // iterations on the speculative AS factor changed.
  nla_adopt_ = static_cast<FactorHighsSolver*>(LS_.get())->takeNla();
  const bool on_AS = nla_adopt_ && nla_adopt_->restart_ordering;
  // Nothing saved when the switch to the up-looking solver settled the
  // choice inside initialiseLinearSolver: the bounds have not moved yet.
  if (!nla_bounds_.lower.empty()) model_.restoreBoundsState(nla_bounds_);
  nla_bounds_ = Model::BoundsState{};

  const double t_analyse = info_.times[kAnalyseTime];
  const double t_analyse_AS = info_.times[kAnalyseTime_AS];
  const double t_analyse_NE = info_.times[kAnalyseTime_NE];
  reset();
  info_.times[kAnalyseTime] = t_analyse;
  info_.times[kAnalyseTime_AS] = t_analyse_AS;
  info_.times[kAnalyseTime_NE] = t_analyse_NE;

  breakdown_short_step_ = false;
  progress_hist_.clear();
  postponed_ = false;
  obj_hist_.clear();
  absorbed_work_.clear();
  refine_correction_ = NewtonDir{0, 0};
  refine_temp_ = NewtonDir{0, 0};
  corrector_ = NewtonDir{0, 0};
  res7_.clear();
  res8_.clear();
  res8_temp_.clear();
  guard_cols_.clear();
  guard_mark_.clear();
  guard_scaling_.clear();
  status_phase1 = kStatusNotSet;
  status_phase2 = kStatusNotSet;

  it_.reset(new Iterate(model_, info_, regul_));
  it_->diagnostics = logger_.debug(1);

  kkt_->S = Symbolic{};
  if (!on_AS) kkt_->freeASmemory();
  kkt_->hide_NE = false;

  logger_.print(on_AS ? "Restarting the ipm on the chosen AS ordering\n"
                      : "Restarting the ipm on NE\n");
}

bool Solver::retryWithLargerReg(bool frozen) {
  // After a breakdown of the linear solver that blocks the steps (a step in
  // the window of inaccurate iterations was short), or (frozen) after a
  // retry whose iterate froze outside the acceptance guard's limits,
  // refactorise from the best iterate with larger static
  // regularisation, up to kMaxBreakdownRetries times, before handing off to
  // IPX: it bounds the spread of the scaled matrix, at the cost of a less
  // accurate direction. A breakdown with full steps is an end-game floor that
  // regularisation does not lift. Only where the factorisation reads regul_
  // (normal equations, or the up-looking factorisation).
  if (breakdown_retries_ >= kMaxBreakdownRetries) return false;
  if (!frozen && !breakdown_short_step_) return false;
  if (options_.nla != kHipoNormalEqString && LS_->type() != kUpLookingType)
    return false;
  // the best iterate before the first retry, for a hand-off to IPX
  if (breakdown_retries_ == 0) it_->saveFallback();
  ++breakdown_retries_;
  regul_.primal *= kBreakdownRegMult;
  regul_.dual *= kBreakdownRegMult;
  logger_.print("Retrying with regularisation %.1e/%.1e\n", regul_.primal,
                regul_.dual);
  it_->bad_iter_ = 0;
  progress_hist_.clear();
  obj_hist_.clear();
  it_->best_pinf_ = kHighsInf;
  it_->best_dinf_ = kHighsInf;
  it_->largest_dx_x_ = 0;
  it_->largest_dy_y_ = 0;
  resetBreakdown();
  return true;
}

bool Solver::noProgressAfterRetry() const {
  // With the larger regularisation of a breakdown retry the directions can be
  // accurate and the steps long, yet stop improving the iterate (the
  // regularisation bounds the attainable accuracy). After a retry, treat
  // kMaxBadIter iterations in which no measure above its tolerance fell below
  // kBreakdownProgress times its value as stagnation (KKT check, else IPX).
  if (breakdown_retries_ == 0) return false;
  const Int len = progress_hist_.size();
  if (len <= kMaxBadIter) return false;

  const double tol[3] = {options_.feasibility_tol, options_.feasibility_tol,
                         options_.optimality_tol};
  const std::array<double, 3>& now = progress_hist_.back();
  const std::array<double, 3>& old = progress_hist_[len - 1 - kMaxBadIter];
  for (Int k = 0; k < 3; ++k)
    if (now[k] > tol[k] && now[k] < kBreakdownProgress * old[k]) return false;

  logger_.print("No progress after breakdown retry\n");
  return true;
}

bool Solver::noProgressLongSteps() const {
  // The ipm can stall without short steps or a breakdown of the linear
  // solver: the steps are long, but the iterate barely moves (in the end the
  // iterates are identical) and the gap is stuck. Treat 2*kMaxBadIter
  // iterations in which no measure above its tolerance (pinf, dinf, gap) fell
  // below kBreakdownProgress times its value as stagnation (KKT check, else
  // IPX), if the objectives also moved by less than (1 - kBreakdownProgress)
  // times the current gap |pobj - dobj| over them: early on, the gap can grow
  // while the objectives move a lot.
  const Int window = 2 * kMaxBadIter;
  const Int len = progress_hist_.size();
  if (len <= window || (Int)obj_hist_.size() != len) return false;
  // Only once the best iterate is older than the window: the stagnation
  // route hands the best iterate to IPX, and a later best one (e.g. more
  // dual feasible, below the tolerance) is a better start for crossover.
  if (it_->best_iter > iter_ - window) return false;

  const double tol[3] = {options_.feasibility_tol, options_.feasibility_tol,
                         options_.optimality_tol};
  const std::array<double, 3>& now = progress_hist_.back();
  const std::array<double, 3>& old = progress_hist_[len - 1 - window];
  bool converged = true;
  for (Int k = 0; k < 3; ++k) {
    if (now[k] <= tol[k]) continue;
    converged = false;
    if (now[k] < kBreakdownProgress * old[k]) return false;
  }
  if (converged) return false;

  const std::array<double, 2>& obj_now = obj_hist_.back();
  const std::array<double, 2>& obj_old = obj_hist_[len - 1 - window];
  const double moved = std::abs(obj_now[0] - obj_old[0]) +
                       std::abs(obj_now[1] - obj_old[1]);
  if (!(moved < (1.0 - kBreakdownProgress) *
                    std::abs(obj_now[0] - obj_now[1])))
    return false;

  logger_.print("No progress over %d iterations\n", (int)window);
  return true;
}

bool Solver::frozenNearOptimal() const {
  // The point handed to IPX after a frozen end game is near-optimal if it is
  // primal and dual feasible and its gap is within kFrozenHandoffGapMult
  // times the acceptance guard's gap limit (kAcceptGapMult * optimality_tol):
  // only the gap is missing, which crossover closes. A main-phase freeze
  // (gap orders of magnitude above) still runs IPX's IPM.
  const bool near_optimal =
      it_->pinf <= options_.feasibility_tol &&
      it_->dinf <= options_.feasibility_tol &&
      it_->pdgap <=
          kFrozenHandoffGapMult * kAcceptGapMult * options_.optimality_tol;
  if (near_optimal) {
    logger_.print(
        "Frozen near-optimal iterate: crossover without IPX iterations\n");
  }
  return near_optimal;
}

bool Solver::canSwitchToMultifrontal() const {
  return LS_->type() == kUpLookingType && options_.factor == kHighsChooseString;
}

isSuccess Solver::switchToMultifrontal() {
  bool switch_successful = false;

  if (canSwitchToMultifrontal()) {
    LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, regul_, info_,
                                    it_->data, logger_, control_));
    if (!LS_) {
      info_.error = kErrorFailedAllocation;
    } else {
      LS_->clear();
      it_->bad_iter_ = 0;
      progress_hist_.clear();
      obj_hist_.clear();
      it_->best_pinf_ = kHighsInf;
      it_->best_dinf_ = kHighsInf;
      it_->largest_dx_x_ = 0;
      it_->largest_dy_y_ = 0;
      resetBreakdown();
      info_.error = kOk;
      switch_successful = true;
    }
  }

  return switch_successful;
}

void Solver::printHeader() const {
  if (iter_ % 20 == 0) {
    logger_.print(
        " iter       primal obj         dual obj       pinf       dinf       "
        "gap");
    if (!options_.timeless_log) logger_.print("    time");
    if (logger_.debug(1)) {
      logger_.print(
          "     alpha p/d   sigma af/co   cor  solv  fact    static reg p/d  "
          "  "
          " minT     maxT  (xj * zj / mu)_range_&_num   max_res");
    }
    logger_.print("\n");
  }
}

void Solver::printOutput(bool reset) const {
  printHeader();

  if (!reset) {
    logger_.print("%5d ", iter_);
  } else {
    logger_.print(" Resetting to iteration %d\n", it_->best_iter);
    logger_.print("%5d ", it_->best_iter);
  }

  logger_.print("%16.8e %16.8e %10.2e %10.2e %9.2e", it_->pobj, it_->dobj,
                it_->pinf, it_->dinf, it_->pdgap);
  if (!options_.timeless_log) logger_.print(" %7.1f", control_.elapsed());
  if (logger_.debug(1) && !reset) {
    const IpmIterData& data = it_->data.back();
    logger_.print(
        " %6.2f %6.2f %6.2f %6.2f %5d %5d %5c %8.1e %8.1e %8.1e %8.1e %8.1e "
        "%8.1e %4d %4d %9.1e",
        alpha_primal_, alpha_dual_, data.sigma_aff, data.sigma, data.correctors,
        data.num_solves,
        LinearSolverTypeToString((LinearSolverType)data.factorisation_used)
            .front(),
        regul_.primal, regul_.dual, data.min_theta, data.max_theta,
        data.min_prod, data.max_prod, data.num_small_prod, data.num_large_prod,
        data.omega);
  }
  logger_.print("\n");
}

void Solver::printInfo() const {
  std::stringstream log_stream;
  log_stream << "\nRunning HiPO\n";
  log_stream << textline("Threads:") << highs::parallel::num_threads() << '\n';
  logger_.print(log_stream.str().c_str());

  model_.print(logger_);
}

void Solver::printSummary() const {
  std::stringstream log_stream;

  log_stream << "\nSummary\n";
  if (!options_.timeless_log)
    log_stream << textline("HiPO runtime:")
               << fix(control_.elapsed() - start_time_, 0, 2) << "\n";

  log_stream << textline("Status:") << statusString(info_.status) << "\n";
  log_stream << textline("Status Crossover:")
             << statusString(IpxToHipoStatus(info_.ipx_info.status_crossover))
             << "\n";
  if (info_.error)
    log_stream << textline("Error:") << errorString((Error)info_.error) << "\n";

  log_stream << textline("HiPO iterations:") << integer(iter_) << "\n";
  if (info_.ipx_used)
    log_stream << textline("IPX iterations:") << integer(info_.ipx_info.iter)
               << "\n";

  if (logger_.debug(1)) {
    log_stream << textline("Correctors:") << integer(info_.correctors) << '\n';
    log_stream << textline("Factorisations:") << integer(info_.factor_number)
               << '\n';
    log_stream << textline("Solves:") << integer(info_.solve_number) << '\n';

    if (!options_.timeless_log) {
      log_stream << textline("Avg time per factorisation:")
                 << sci(info_.times[kFactoriseTime] / info_.factor_number, 0, 2)
                 << '\n';
      log_stream << textline("Avg time per solve:")
                 << sci(info_.times[kSolveTime] / info_.solve_number, 0, 2)
                 << '\n';
    }
  }
  logger_.print(log_stream.str().c_str());

  if (logger_.debug(1)) {
    logger_.print("\nTime profile\n");

    logger_.print(" Initialise           %.2f\n", info_.times[kInitialiseTime]);
    logger_.print(" Prepare iter         %.2f\n", info_.times[kPrepareTime]);
    logger_.print(" Predictor            %.2f\n", info_.times[kPredictorTime]);
    logger_.print(" Correctors           %.2f\n", info_.times[kCorrectorsTime]);
    logger_.print(" Step                 %.2f\n", info_.times[kStepTime]);
    logger_.print("\n");

    logger_.print(" 2x2 system           %.2f\n", info_.times[kSolve2x2Time]);
    logger_.print(" Recover direction    %.2f\n", info_.times[kRecoverTime]);
    logger_.print(" Residuals            %.2f\n", info_.times[kResidualsTime]);
    logger_.print("\n");

    logger_.print(" Structure NE         %.2f\n",
                  info_.times[kMatrixStructureTime_NE]);
    logger_.print(" Structure AS         %.2f\n",
                  info_.times[kMatrixStructureTime_AS]);
    logger_.print(" Matrix values        %.2f\n",
                  info_.times[kMatrixValuesTime]);

    logger_.print(" Analyse NE           %.2f\n", info_.times[kAnalyseTime_NE]);
    logger_.print(" Analyse AS           %.2f\n", info_.times[kAnalyseTime_AS]);

    logger_.print(" Factorise            %.2f\n", info_.times[kFactoriseTime]);

    logger_.print(" Solve                %.2f\n", info_.times[kSolveTime]);
    logger_.print(" Residual             %.2f\n",
                  info_.times[kRefinementResTime]);
    logger_.print(" Omega                %.2f\n",
                  info_.times[kRefinementOmegaTime]);
    logger_.print(" Insert/split         %.2f\n",
                  info_.times[kInsertSplitTime]);
    logger_.print("\n");
  }

  logger_.print("\n");
}

void Solver::getOriginalDims(Int& num_row, Int& num_col) const {
  num_row = model_.m_orig();
  num_col = model_.n_orig();
}
const Info& Solver::getInfo() const { return info_; }
void Solver::getInteriorSolution(
    std::vector<double>& x, std::vector<double>& xl, std::vector<double>& xu,
    std::vector<double>& slack, std::vector<double>& y, std::vector<double>& zl,
    std::vector<double>& zu, bool exact_duals) const {
  // prepare and return solution with internal format

  if (!info_.ipx_used) {
    model_.postprocess(x, xl, xu, slack, y, zl, zu, *it_, exact_duals);
  } else {
    ipx_lps_.GetInteriorSolution(x.data(), xl.data(), xu.data(), slack.data(),
                                 y.data(), zl.data(), zu.data());
  }
}

Int Solver::getBasicSolution(std::vector<double>& x, std::vector<double>& slack,
                             std::vector<double>& y, std::vector<double>& z,
                             Int* cbasis, Int* vbasis) const {
  return ipx_lps_.GetBasicSolution(x.data(), slack.data(), y.data(), z.data(),
                                   cbasis, vbasis);
}

void Solver::chooseNumberOfCorrectors() {
  if (kMaxCorrectors > 0) {
    // Compute estimate of effort to factorise and solve

    // Effort to factorise depends on the number of flops
    double fact_effort = LS_->flops() + 100 * LS_->spops();

    // Effort to solve depends on the number of nonzeros of L multiplied by 2,
    // because there are two sweeps through L (forward and backward).
    double solv_effort = 2.0 * LS_->nz();

    // The factorise phase uses BLAS-3 and can be parallelised, the solve
    // phase uses BLAS-2 and cannot be parallelised. To account for this, the
    // factorisation effort is multiplied by a coefficient < 1, estimated
    // empirically.
    double alpha = 1.0 / 112.0;

    double ratio = alpha * fact_effort / solv_effort;
    if (std::isnan(ratio)) ratio = 0;

    // At each ipm iteration, there are up to (1+k) directions computed, where
    // k is the number of correctors. Each direction requires up (1+f) solves,
    // where f is the number of refinement steps. So, up to (1+k)(1+f) solves
    // are performed per iteration. However, not all refinement steps are used
    // all the time, so use f/2.
    // Therefore, we want (1+k)(1+f/2) < ratio.

    double thresh = ratio / (1.0 + kRefineMaxIter / 2.0) - 1;

    info_.correctors = std::floor(thresh);
    info_.correctors = std::max(info_.correctors, (Int)1);

    // When the factorisation is not negligible compared to the solves, an
    // extra corrector costs little relative to the iteration it saves: use at
    // least kCorrectorsFloor correctors. Solve-dominated problems have ratio
    // well below kCorrectorsFloorRatio and keep the count above.
    if (ratio >= kCorrectorsFloorRatio)
      info_.correctors = std::max(info_.correctors, kCorrectorsFloor);

    info_.correctors = std::min(info_.correctors, kMaxCorrectors);

  } else {
    info_.correctors = -kMaxCorrectors;
  }
}

bool Solver::solved() const { return info_.status >= kStatusTypeSolved; }
bool Solver::stopped() const {
  return info_.status > kStatusTypeStopped && info_.status < kStatusTypeFailed;
}
bool Solver::failed() const {
  return info_.status > kStatusTypeFailed && info_.status < kStatusTypeSolved;
}
bool Solver::statusAllowsCrossover() const {
  return getStatus1() == kStatusOptimal;
}
bool Solver::statusNeedsRefinement() const {
  return getStatus1() == kStatusNoProgress;
}
bool Solver::refinementIsOn() const {
  return options_.refine_with_ipx && !model_.qp();
}
double Solver::ipxStartDropResidual() const {
  // HiPO hands IPX the point of getInteriorSolution (slack-multiplier
  // mapping), and IPX goes straight to crossover only if its own start test
  // accepts it. Evaluate that test on the same point, rather than HiPO's
  // dropping estimate in HiPO's scaling.
  std::vector<double> x, xl, xu, slack, y, zl, zu;
  getInteriorSolution(x, xl, xu, slack, y, zl, zu, false);
  double pres, dres;
  const double value =
      model_.ipxStartDropResidual(x, xl, xu, slack, y, zl, zu, &pres, &dres);
  return value;
}

bool Solver::crossoverIsOn() const {
  return options_.crossover == kHighsOnString && !model_.qp();
}

bool Solver::errorOrInterrupt() const {
  return getStatus() == kStatusTimeLimit ||
         getStatus() == kStatusUserInterrupt || info_.error;
}

// status1 should only be set if status2 is empty.
// status2 should only be set if status1 is optimal or imprecise.
// final status should consider status2 if non empty, or status 1 otherwise.

void Solver::setStatus1(Status status) {
  assert(getStatus2() == kStatusNotSet);
  status_phase1 = status;
}
void Solver::setStatus2(Status status) {
  assert(getStatus1() == kStatusOptimal || getStatus1() == kStatusImprecise);
  status_phase2 = status;
}
void Solver::setStatus(Status status) {
  if (getStatus1() == kStatusNotSet)
    setStatus1(status);
  else
    setStatus2(status);
}

Status Solver::getStatus1() const { return status_phase1; }
Status Solver::getStatus2() const { return status_phase2; }
Status Solver::getStatus() const {
  if (getStatus2() != kStatusNotSet)
    return getStatus2();
  else
    return getStatus1();
}

void Solver::finaliseStatus() {
  info_.status = getStatus();
  if (info_.error) {
    // The time limit stops analyse and factorise by making them fail, so
    // report such a failure after the time limit as the time limit. Other
    // errors, such as NaN or failed allocation, stay errors
    const bool stoppable =
        info_.error == kErrorAnalyse || info_.error == kErrorFactorise;
    if (stoppable && control_.timeLimitReached()) {
      info_.error = kOk;
      info_.status = kStatusTimeLimit;
    } else {
      info_.status = kStatusError;
    }
  }
  if (info_.status == kStatusNotSet) info_.status = kStatusMaxIter;
}

}  // namespace hipo
