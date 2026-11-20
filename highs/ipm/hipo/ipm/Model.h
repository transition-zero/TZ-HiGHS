#ifndef HIPO_MODEL_H
#define HIPO_MODEL_H

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "PreProcess.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "ipm/ipx/lp_solver.h"
#include "lp_data/HighsLp.h"
#include "model/HighsHessian.h"
#include "util/HighsSparseMatrix.h"

namespace hipo {

// Optimization problem:
// min  c^T * x + 1/2 x^T * Q * x
// s.t. A * x = b
//      x - xl = lower
//      x + xu = upper
//      xl, xu >= 0
//
// A is of size num_con x num_var, stored in CSC format using ptr, rows, vals.
//
// See Schork, Gondzio "Implementation of an interior point method with basis
// preconditioning", Math. Prog. Comput. 12, 2020
//

class Model {
 private:
  // data of original problem
  Int n_orig_{};
  Int m_orig_{};
  const HighsLp* lp_orig_ = nullptr;
  double offset_;
  ObjSense sense_ = ObjSense::kMinimize;
  std::vector<double> rhs_orig_;
  std::vector<char> constraints_orig_;

  // data of reformulated problem
  Int n_{};
  Int m_{};
  std::vector<double> c_{};
  std::vector<double> b_{};
  std::vector<double> lower_{};
  std::vector<double> upper_{};
  HighsSparseMatrix A_{};
  HighsHessian Q_{};
  std::vector<char> constraints_{};

  Int64 AS_nz_, NE_nz_lb_, NE_nz_ub_;

  std::vector<double> colscale_, rowscale_;

  // objective scale (power of 2): the reformulated c, Q and offset are the
  // original ones times obj_scale_, so its duals are the original ones times
  // obj_scale_ (set only by the objective-scaled restart)
  double obj_scale_ = 1.0;
  // 99.9th percentile of |c_j| after column scaling (PreprocessScaling)
  double obj_measure_ = 0.0;

  // feasibility tolerance of the solve, and whether the scaling uses
  // row-implied bounds (option hipo_scaling_implied_bounds)
  double feasibility_tol_{};
  bool scaling_implied_bounds_{true};

  double norm_unscaled_rhs_, norm_scaled_rhs_, norm_unscaled_obj_,
      norm_scaled_obj_;

  bool ready_ = false;

  // IPX's scaled model data used by ipxStartDropResidual, built on first use
  struct IpxScaledData {
    bool ready = false;
    std::vector<double> colscale, rowscale, colmax, lb, ub;
    std::vector<char> constraints;
    double norm_bounds = 0.0, norm_c = 0.0;
  };
  mutable IpxScaledData ipx_scaled_;
  void buildIpxScaledData() const;

  Preprocessor preprocessor_;

  // norms of rows and cols of A
  std::vector<double> one_norm_cols_, one_norm_rows_, inf_norm_cols_,
      inf_norm_rows_;

  std::vector<Int> free_variables_;

  std::vector<double> best_lower_, best_upper_;
  std::vector<double> fallback_lower_, fallback_upper_;

  // columns with a finite upper bound, as sorted runs
  // [ub_run_begin_[k], ub_run_end_[k]) (the bounds the ipm moves stay finite)
  std::vector<Int> ub_run_begin_, ub_run_end_;
  void buildUbRuns();

  void preprocess();
  Int checkData() const;
  void computeNorms();

 public:
  Int init(const HighsLp& lp, const HighsHessian& Q, double feasibility_tol,
           bool scaling_implied_bounds);

  void print(const Logger& logger) const;

  void printDense() const;

  void postprocess(std::vector<double>& x, std::vector<double>& xl,
                   std::vector<double>& xu, std::vector<double>& slack,
                   std::vector<double>& y, std::vector<double>& zl,
                   std::vector<double>& zu, const Iterate& it,
                   bool exact_duals) const;

  double normScaledRhs() const { return norm_scaled_rhs_; }
  double normScaledObj() const { return norm_scaled_obj_; }
  double normUnscaledObj() const { return norm_unscaled_obj_; }
  double normUnscaledRhs() const { return norm_unscaled_rhs_; }

  void nzBounds();

  // returns the number of bounds moved
  Int adjustFreeVars(std::vector<double>& x, std::vector<double>& xl,
                     std::vector<double>& xu, const Logger& logger);
  // true iff adjustFreeVars(x, ...) would change a bound (and xl or xu)
  bool freeVarsWouldMove(const std::vector<double>& x) const;

  void saveBounds();
  void resetBounds();
  // copy of the saved bounds, and back
  void saveFallbackBounds();
  void restoreFallbackBounds();

  // all the bounds the ipm may move, to restart it from scratch
  struct BoundsState {
    std::vector<double> lower, upper, best_lower, best_upper, fallback_lower,
        fallback_upper;
  };
  BoundsState boundsState() const {
    return {lower_,      upper_,          best_lower_,
            best_upper_, fallback_lower_, fallback_upper_};
  }
  void restoreBoundsState(const BoundsState& b) {
    lower_ = b.lower;
    upper_ = b.upper;
    best_lower_ = b.best_lower;
    best_upper_ = b.best_upper;
    fallback_lower_ = b.fallback_lower;
    fallback_upper_ = b.fallback_upper;
    buildUbRuns();
  }

  // f(lo, hi, has_ub) for consecutive ranges [lo, hi) that cover [begin, end)
  // in increasing order, where every column of a range has a finite upper
  // bound (has_ub) or none has
  template <typename F>
  void forUbSegments(Int begin, Int end, F&& f) const {
    const size_t runs = ub_run_begin_.size();
    size_t k = std::upper_bound(ub_run_end_.begin(), ub_run_end_.end(), begin) -
               ub_run_end_.begin();
    Int pos = begin;
    while (pos < end) {
      if (k < runs && ub_run_begin_[k] <= pos) {
        const Int hi = std::min(ub_run_end_[k], end);
        f(pos, hi, true);
        pos = hi;
        ++k;
      } else {
        const Int hi = k < runs ? std::min(ub_run_begin_[k], end) : end;
        f(pos, hi, false);
        pos = hi;
      }
    }
  }
  // f(lo, hi) for the ranges of columns in [begin, end) with a finite upper
  // bound, in increasing order
  template <typename F>
  void forUbRuns(Int begin, Int end, F&& f) const {
    const size_t runs = ub_run_begin_.size();
    size_t k = std::upper_bound(ub_run_end_.begin(), ub_run_end_.end(), begin) -
               ub_run_end_.begin();
    for (; k < runs && ub_run_begin_[k] < end; ++k)
      f(std::max(ub_run_begin_[k], begin), std::min(ub_run_end_[k], end));
  }

  bool hasLb(Int j) const { return std::isfinite(lower_[j]); }
  bool hasUb(Int j) const { return std::isfinite(upper_[j]); }

  Int m() const { return m_; }
  Int n() const { return n_; }
  Int n_orig() const { return n_orig_; }
  Int m_orig() const { return m_orig_; }
  const HighsLp* lpOrig() const { return lp_orig_; }
  const std::vector<double>& rhsOrig() const { return rhs_orig_; }
  const std::vector<char>& constraintsOrig() const { return constraints_orig_; }
  bool qp() const { return !Q_.empty(); }
  bool nonSeparableQp() const { return qp() && !Q_.isDiagonal(); }
  double sense() const { return (double)sense_; }
  const HighsSparseMatrix& A() const { return A_; }
  const HighsHessian& Q() const { return Q_; }
  const std::vector<double>& b() const { return b_; }
  const std::vector<double>& c() const { return c_; }
  double lb(Int i) const { return lower_[i]; }
  double ub(Int i) const { return upper_[i]; }
  char constraint(Int i) const { return constraints_[i]; }
  double colScale(Int i) const { return scaled() ? colscale_[i] : 1.0; }
  double rowScale(Int i) const { return scaled() ? rowscale_[i] : 1.0; }
  bool ready() const { return ready_; }
  bool scaled() const { return !colscale_.empty(); }
  double offset() const { return offset_; }
  double objScale() const { return obj_scale_; }
  double objMeasure() const { return obj_measure_; }
  // multiply c, Q and the offset by s (a power of 2) and recompute the norms
  void scaleObjective(double s);
  double oneNormRows(Int i) const { return one_norm_rows_[i]; }
  double oneNormCols(Int i) const { return one_norm_cols_[i]; }
  double infNormRows(Int i) const { return inf_norm_rows_[i]; }
  double infNormCols(Int i) const { return inf_norm_cols_[i]; }
  Int64 nzAS() const { return AS_nz_; }
  Int64 nzNElb() const { return NE_nz_lb_; }
  Int64 nzNEub() const { return NE_nz_ub_; }
  const std::vector<Int>& freeVars() const { return free_variables_; }

  Int loadIntoIpx(ipx::LpSolver& lps) const;

  // IPX's start test for crossover (ipx::Iterate::term_crit_reached, the
  // dropping part) evaluated on the point HiPO hands to IPX, given in the
  // format of getInteriorSolution with the slack-multiplier mapping: IPX's
  // scaling of the model, the row slacks, MakeIPMStartingPointValid and IPX's
  // normalisation. Returns max(pres / (1 + norm_bounds), dres / (1 + norm_c)).
  double ipxStartDropResidual(const std::vector<double>& x,
                              const std::vector<double>& xl,
                              const std::vector<double>& xu,
                              const std::vector<double>& slack,
                              const std::vector<double>& y,
                              const std::vector<double>& zl,
                              const std::vector<double>& zu,
                              double* pres_out = nullptr,
                              double* dres_out = nullptr) const;

  // classes for preprocessing
  friend struct PreprocessEmptyRows;
  friend struct PreprocessFixedVars;
  friend struct PreprocessScaling;
  friend struct PreprocessFormulation;
  friend struct PreprocessFreeVars;
};

}  // namespace hipo

#endif
