#ifndef HIPO_SOLVER_H
#define HIPO_SOLVER_H

#include <limits>
#include <array>
#include <string>

#include "Control.h"
#include "FactorHighsSolver.h"
#include "Info.h"
#include "Iterate.h"
#include "LinearSolver.h"
#include "Model.h"
#include "Options.h"
#include "Parameters.h"
#include "Status.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "ipm/hipo/auxiliary/VectorOperations.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "ipm/ipx/lp_solver.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsInfo.h"
#include "lp_data/HighsLp.h"
#include "util/HighsSparseMatrix.h"
#include "util/HighsTimer.h"

namespace hipo {

using isFailure = bool;
using shouldTerminate = bool;
using isSuccess = bool;

class Solver {
  Model model_;
  std::unique_ptr<LinearSolver> LS_;
  std::unique_ptr<KktMatrix> kkt_;
  std::unique_ptr<Iterate> it_;
  Int m_{}, n_{};
  Int iter_{};
  double alpha_primal_{}, alpha_dual_{};
  // rows whose residual the y-block regularisation absorbs were found
  bool absorbed_rows_found_ = false;
  std::vector<double> absorbed_work_;
  // last checkAbsorbedRows saw a large residual (speed only)
  bool absorbed_large_residual_ = true;
  double sigma_{};
  Regularisation regul_{};
  Info info_;
  Control control_;
  Options options_{};
  Options options_orig_{};
  HighsOptions Hoptions_{};
  const std::vector<char>* col_implied_bound_ = nullptr;
  ipx::LpSolver ipx_lps_;
  Logger logger_;
  double start_time_;

  // Consecutive iterations with an unreliable Newton direction (large backward
  // error) without progress, and pinf, dinf, gap at the start of them
  Int breakdown_iter_{};
  double breakdown_ref_[3]{};
  // whether a step inside that window was short
  bool breakdown_short_step_{};
  // number of breakdown retries with larger regularisation
  Int breakdown_retries_{};
  // the normal equations factorisation drops bad pivots (dropBadPivots)
  bool dropping_bad_pivots_{};

  // the ipm stopped because of a stall with long steps (noProgressLongSteps),
  // or froze near-optimal (frozenNearOptimal), and hands its best iterate to
  // IPX for crossover without IPX iterations
  bool skip_ipm_handoff_{};

  // the ipm stagnated and accepted its iterate (checkBadIter); with crossover
  // on, crossoverWithIpx crosses over from it without running IPX's IPM
  bool stagnation_accepted_{};

  // the current optimal iterate has passed the exit certificate
  // (exitCertificate)
  bool exit_certified_{};

  // the exit certificate has failed on a point of this solve (exitCertificate)
  bool exit_cert_failed_{};

  // HiPO's starting point (iteration 0): IPX restarts from it when its IPM
  // makes no progress from HiPO's stalled iterate (refineWithIpx)
  std::vector<double> start_x_, start_xl_, start_xu_, start_y_, start_zl_,
      start_zu_;

  // pinf, dinf, gap of the iterations since the start or the last switch of
  // linear solver, and whether short-step stagnation was postponed
  std::vector<std::array<double, 3>> progress_hist_;
  bool postponed_{};
  // pobj, dobj of the same iterations
  std::vector<std::array<double, 2>> obj_hist_;

  // short-step guard: columns with the extra x-block regularisation
  // kGuardReg in this iteration's factorisation (Solver::shortStepGuard)
  std::vector<Int> guard_cols_;
  std::vector<char> guard_mark_;
  std::vector<double> guard_scaling_;

  // work space of refine, kept between calls to avoid reallocating it
  NewtonDir refine_correction_{0, 0};
  NewtonDir refine_temp_{0, 0};
  // whether every entry of the direction returned by the last refine is
  // finite, as found by residuals6x6 (1 yes, 0 no, -1 not known)
  int refine_dir_finite_ = -1;
  // whether the last refine() took a correction step (gates building res7 of
  // ires in the first residual pass of the next one)
  bool refine_prev_refined_ = false;
  // set by refine around the solve of a correction (LP): recoverDirection
  // then writes *recover_sum_ = *recover_base_ + correction with its norm
  // (pre_dir = recover_sum_) instead of the bound entries of the correction
  const NewtonDir* recover_base_ = nullptr;
  NewtonDir* recover_sum_ = nullptr;
  // work space of centralityCorrectors
  NewtonDir corrector_{0, 0};
  // rhs of the 2x2 system, kept between solves
  std::vector<double> res7_;
  // rhs of the normal equations and its work space, kept between solves
  std::vector<double> res8_, res8_temp_;
  // steps to the boundary of the predictor direction, computed by
  // shortStepGuard; valid until the predictor is solved again
  double guard_alpha_[2] = {0.0, 0.0};
  bool guard_alpha_valid_ = false;

  // Status of ipm iterations up to pd feas solution found (potentially using
  // ipx to refine, in which case the ipx status_ipm is converted to hipo
  // status).
  // Speculative start on AS: bounds before the first iteration, NE chosen
  // afterwards (restart needed), and its analyse for the restarted solve
  Model::BoundsState nla_bounds_;
  bool nla_restart_ = false;
  std::unique_ptr<NlaChoice> nla_adopt_;

  Status status_phase1 = kStatusNotSet;

  // Status of ipm iterations after pd feas solution found, or status of
  // crossover if it is run, in which case ipx status_crossover is converted to
  // hipo status.
  Status status_phase2 = kStatusNotSet;

 public:
  // ===================================================================================
  // Load an LP or QP:
  //
  //  min   obj^T * x + 1/2 * x^T * Q * x
  //  s.t.  Ax {<=,=,>=} rhs
  //        lower <= x <= upper
  //
  // Transform constraints in equalities by adding slacks to inequalities:
  //  <= : add slack    0 <= s_i <= +inf
  //  >= : add slack -inf <= s_i <=    0
  // ===================================================================================
  Int load(const HighsLp& lp, const HighsHessian& Q);

  // ===================================================================================
  // Specify options, callback and timer.
  // ===================================================================================
  void setOptions(const HighsOptions& highs_options);
  void setCallback(HighsCallback& callback);
  void setTimer(const HighsTimer& timer);
  // Per column of the loaded LP: bit 1 (2) if its lower (upper) bound is
  // implied by presolve (infinite in the original LP). Not owned.
  void setColImpliedBound(const std::vector<char>* col_implied_bound) {
    col_implied_bound_ = col_implied_bound;
  }

  // ===================================================================================
  // Solve the LP or QP
  // ===================================================================================
  void solve();

  // ===================================================================================
  // Extract information
  // ===================================================================================
  void getInteriorSolution(std::vector<double>& x, std::vector<double>& xl,
                           std::vector<double>& xu, std::vector<double>& slack,
                           std::vector<double>& y, std::vector<double>& zl,
                           std::vector<double>& zu,
                           bool exact_duals = true) const;
  Int getBasicSolution(std::vector<double>& x, std::vector<double>& slack,
                       std::vector<double>& y, std::vector<double>& z,
                       Int* cbasis, Int* vbasis) const;
  const Info& getInfo() const;
  void getOriginalDims(Int& num_row, Int& num_col) const;
  bool isQp() const { return model_.qp(); }
  // The point returned with status no progress is HiPO's own (no IPX point
  // replaced it) and the exit certificate rejected it: HiGHS then relabels
  // its Unknown status as Optimal only within the tolerances
  bool exitCertificateRejected() const {
    return exit_cert_failed_ && !exit_certified_ && !info_.ipx_used &&
           getStatus() == kStatusNoProgress;
  }

  bool solved() const;
  bool stopped() const;
  bool failed() const;

  void setIpxTimerOffset(const double offset) {
    this->ipx_lps_.setTimerOffset(offset);
  }

 private:
  // Functions to run the various stages of the ipm
  void doSolve();
  bool polishDual();
  double dualResidualComponentwise() const;
  void runIpm();
  isFailure initialise();
  shouldTerminate prepareIter();
  isFailure predictor();
  isFailure correctors();

  // ===================================================================================
  // Interface with IPX
  // ===================================================================================
  isFailure prepareIpx(bool skip_ipm = false);
  isFailure prepareIpxStartingPoint();
  isFailure prepareIpxHipoStart();
  void runIpx();
  void releaseLinearSolver();
  void refineWithIpx();
  void crossoverWithIpx();

  // ===================================================================================
  // Determine the maximum number of correctors to use, based on the relative
  // cost of factorisation and solve. Based on the heuristic in "Multiple
  // Centrality Corrections in a Primal-Dual Method for Linear Programming".
  // ===================================================================================
  void chooseNumberOfCorrectors();

  // ===================================================================================
  // Solve:
  //
  // ___Augmented system___
  //
  //      [ -Theta^{-1}-Q  A^T ] [ Deltax ] = [ res7 ]
  //      [ A              0   ] [ Deltay ] = [ res1 ]
  //
  // with:
  //  res7 = res4 - Xl^{-1} * (res5 + Zl * res2) + Xu^{-1} * (res6 - Zu * res3)
  //  Theta^{-1} = diag( scaling )
  //
  // (the computation of res7 takes into account only the components for which
  // the correspoding upper/lower bounds are finite)
  //
  // OR
  //
  // ___Normal equations___
  //
  //      A * (Theta^{-1}+Q)^{-1} * A^T * Deltay = res8
  //      Delta x = (Theta^{-1}+Q)^{-1} * (A^T* Deltay - res7)
  //
  // with:
  //  res8 = res1 + A * (Theta^{-1}+Q)^{-1} * res7
  //
  // NB: normal equations available only if Q is zero or diagonal.
  // ===================================================================================
  isFailure solveNewtonSystem(NewtonDir& delta);
  void solve2x2(NewtonDir& delta, const Residuals& rhs);
  void solve6x6(NewtonDir& delta, const Residuals& rhs);

  // ===================================================================================
  // Reconstruct the solution of the full Newton system:
  //
  //  Deltaxl = Deltax - res2
  //  Deltaxu = res3 - Deltax
  //  Deltazl = Xl^{-1} * (res5 - zl * Deltaxl)
  //  Deltazu = Xu^{-1} * (res6 - zu * Deltaxu)
  // ===================================================================================
  void recoverDirection(NewtonDir& delta, const Residuals& rhs);

  // ===================================================================================
  // Functions for iterative refinement on the large 6x6 system
  // ===================================================================================
  void refine(NewtonDir& delta, double tol = kRefineTol,
              Int max_iter = kRefineMaxIter);
  double refineTol() const;
  // Componentwise backward error of delta. If stop_at is given, the
  // computation may stop as soon as the result is known to be >= stop_at, and
  // then returns some value >= stop_at.
  double computeOmega(const NewtonDir& delta,
                      double stop_at = std::numeric_limits<double>::infinity()) const;

  // ===================================================================================
  // Steps to boundary are computed so that
  //
  //  x  + alpha_primal * Deltax
  //  xl + alpha_primal * Deltaxl > 0     (if lower bound finite)
  //  xu + alpha_primal * Deltaxu > 0     (if upper bound finite)
  //
  //  y  + alpha_dual * Deltay
  //  zl + alpha_dual * Deltazl > 0       (if lower bound finite)
  //  zu + alpha_dual * Deltazu > 0       (if upper bound finite)
  //
  // If cor is valid, the direction used is delta + weight * cor
  // If block is valid, the blocking index is returned.
  // ===================================================================================

  // step to boundary for single direction
  double stepToBoundary(const std::vector<double>& x,
                        const std::vector<double>& dx,
                        const std::vector<double>* cor, double weight, bool lo,
                        Int* block = nullptr) const;

  // stepToBoundary for num vectors v[k] (alpha[k], blocking index bl[k]);
  // with parallelLarge() the parallel phase of all of them is one pass
  struct StepVec {
    const std::vector<double>* x;
    const std::vector<double>* dx;
    const std::vector<double>* cor;
    bool lo;
  };
  void stepsToBoundaryMulti(Int num, const StepVec* v, double weight,
                            double* alpha, Int* bl) const;

  // the serial running-alpha loop of stepToBoundary over [begin, end), from
  // alpha and bl
  void stepToBoundaryRange(const std::vector<double>& x,
                           const std::vector<double>& dx,
                           const std::vector<double>* cor, double weight,
                           bool lo, Int begin, Int end, double& alpha,
                           Int& bl) const;

  // per block of kParallelRefineBlock entries: the entries kept by
  // stepToBoundary's block-local filter, with the block-local alpha after each
  mutable std::vector<std::vector<std::pair<Int, double>>> step_kept_;
  // the same for stepsToBoundaryWeights: per block, the kept entries and the
  // block-local alphas (one per weight) after each
  mutable std::vector<std::vector<Int>> weights_kept_;
  mutable std::vector<std::vector<double>> weights_kept_alpha_;

  // primal and dual steps to boundary
  void stepsToBoundary(double& alpha_primal, double& alpha_dual,
                       const NewtonDir& delta, const NewtonDir* cor = nullptr,
                       double weight = 1.0) const;

  // ===================================================================================
  // Find stepsizes using Mehrotra heuristic.
  // Given the steps to the boundary for xl, xu, zl, zu, and the blocking
  // indices, find stepsizes so that the primal (resp dual) blocking variable
  // produces a complementarity product not too far from the mu that would be
  // obtained using the steps to the boundary.
  // ===================================================================================
  void stepSizes();

  // ===================================================================================
  // Make the step in the Newton direction with appropriate stepsizes.
  // ===================================================================================
  void makeStep();

  // ===================================================================================
  // Compute the Mehrotra starting point.
  // This requires to solve two linear systems with matrix A*A^T.
  // ===================================================================================
  isFailure startingPoint();

  // ===================================================================================
  // Compute the sigma to use for affine scaling direction or correctors, based
  // on the smallest stepsize of the previous iteration.
  // If stepsize was large, use small sigma to reduce mu.
  // If stepsize was small, use large sigma to re-centre.
  //
  //  alpha | sigma  |   sigma    |
  //        | affine | correctors |
  //  1.0   |--------|------------|
  //        |        |    0.01    |
  //  0.5   |        |------------|
  //        |        |    0.10    |
  //  0.2   |        |------------|
  //        |  0.01  |    0.25    |
  //  0.1   |        |------------|
  //        |        |    0.50    |
  //  0.05  |        |------------|
  //        |        |    0.90    |
  //  0.0   |--------|------------|
  //
  // ===================================================================================
  void sigmaAffine();
  void sigmaCorrectors();

  // ===================================================================================
  // Compute the residuals for the computation of multiple centrality
  // correctors.
  // ===================================================================================
  void residualsMcc(const double* alpha_known = nullptr);

  // ===================================================================================
  // Iteratively compute correctors, until they improve the stepsizes.
  // Based on Gondzio, "Multiple centrality corrections in a primal-dual method
  // for linear programming" and Colombo, Gondzio, "Further Development of
  // Multiple Centrality Correctors for Interior Point Methods".
  // ===================================================================================
  isFailure centralityCorrectors();
  bool shortStepGuard();
  void keepGuardColumns();

  // ===================================================================================
  // Given the current direction delta and the latest corrector, compute the
  // best primal and dual weights, that maximize the primal and dual stepsize.
  // ===================================================================================
  void bestWeight(const NewtonDir& delta, const NewtonDir& corrector,
                  double& wp, double& wd, double& alpha_p,
                  double& alpha_d) const;

  // steps to boundary of x + alpha * (dx + w[k] * cor) for num_w weights, in
  // one pass over the vectors (lo as in stepToBoundary)
  template <bool lo>
  void stepsToBoundaryWeights(Int num_w, const double* w,
                              const std::vector<double>& x,
                              const std::vector<double>& dx,
                              const std::vector<double>& cor,
                              double* alpha) const;

  // ===================================================================================
  // If the current iterate is nan or inf, abort the iterations.
  // ===================================================================================
  shouldTerminate checkIterate();

  // ===================================================================================
  // After a nan/inf iterate or direction, restart IPX from the best iterate.
  // ===================================================================================
  void handOffAfterNan();

  // ===================================================================================
  // Stop if detection is detected, or if the problem is primal or dual
  // infeasible.
  // ===================================================================================
  shouldTerminate checkStagnation();
  shouldTerminate checkBadIter();
  bool primalInfeasibilityCertified() const;
  bool dualInfeasibilityCertified() const;
  bool checkBreakdown();
  void resetBreakdown();
  bool stillProgressing();
  void dropBadPivots();

  // ===================================================================================
  // Check the termination criterion:
  //  - primal infeasibility < tolerance
  //  - dual infeasiblity    < tolerance
  //  - relative dual gap    < tolerance
  // ===================================================================================
  shouldTerminate checkTermination();
  isSuccess checkTerminationKkt();
  isSuccess checkTerminationKktImpl();
  bool stagnatedIterateAcceptable();
  bool exitCertificate(const char* where);
  void certifyOptimalExit();

  // ===================================================================================
  // Check for user interrupt or time limit
  // ===================================================================================
  shouldTerminate checkInterrupt();

  // ===================================================================================
  // Check and set status
  // ===================================================================================
  bool statusNeedsRefinement() const;
  bool statusAllowsCrossover() const;
  bool refinementIsOn() const;
  bool crossoverIsOn() const;
  double ipxStartDropResidual() const;
  bool errorOrInterrupt() const;

  void setStatus1(Status status);
  void setStatus2(Status status);
  void setStatus(Status status);
  Status getStatus1() const;
  Status getStatus2() const;
  Status getStatus() const;
  void finaliseStatus();

  // ===================================================================================
  // Print to screen
  // ===================================================================================
  void printInfo() const;
  void printHeader() const;
  void printOutput(bool reset = false) const;
  void printSummary() const;

  void resetOptions();
  void reset();
  void resetToBestIter(Int iter, bool print = true);

  isFailure initialiseLinearSolver();
  // speculative start on AS (FactorHighsSolver::chooseNla)
  FactorHighsSolver* pendingNla() const;
  bool settleNla();
  void restartFresh();
  // objective-scaled restart after a failed unscaled solve
  static constexpr double kObjScaleRef = 1e6;
  Int iter_before_restart_ = 0;
  bool objectiveScaledRestartWanted() const;
  void restartObjectiveScaled();
  // the same restart started at the first primal stall of the unscaled run:
  // pinf and min(alpha_p, alpha_d) by iteration
  std::vector<double> stall_pinf_, stall_alpha_;
  shouldTerminate earlyObjectiveScaledRestart();
  bool canSwitchToMultifrontal() const;
  bool retryWithLargerReg(bool frozen = false);
  void resetToBestBeforeRetry();
  bool noProgressAfterRetry() const;
  bool noProgressLongSteps() const;
  bool frozenNearOptimal() const;
  void checkAbsorbedRows(bool diag_cached = false);
  isSuccess switchToMultifrontal();

  void chooseAllowedParallelism(const HighsOptions& highs_options);
};

}  // namespace hipo

#endif
