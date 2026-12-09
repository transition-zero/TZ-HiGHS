#ifndef HIPO_UP_LOOKING_SOLVER_H
#define HIPO_UP_LOOKING_SOLVER_H

#include "Control.h"
#include "Info.h"
#include "IpmData.h"
#include "KktMatrix.h"
#include "LinearSolver.h"
#include "Model.h"

#include <atomic>
#include <memory>

// Up-looking factorisation. The elimination tree comes from the extras library
// (extern/qdldl). The row pattern and row factorisation kernels in
// UpLookingSolver.cpp are adapted from QDLDL (https://github.com/osqp/qdldl,
// Apache 2.0 license, see THIRD_PARTY_NOTICES.md) and modified by TZ-HiGHS
// (blocked and parallel rows, fused forward solve). The algorithms are
// described in T. Davis, "Direct Methods for Sparse Linear Systems", SIAM, 2006.

namespace hipo {

class UpLookingSolver : public LinearSolver {
  KktMatrix& kkt_;

  // reference to matrix that is actually used (AS or NE)
  std::vector<Int>& ptr_;
  std::vector<Int>& rows_;
  std::vector<double>& val_;

  const Int n_;

  std::vector<Int64> ptrL_;
  std::vector<Int> rowsL_;
  std::vector<double> valL_;

  std::vector<double> regularisation_;
  std::vector<Int> signs_;

  const double reg_threshold_ = 1e-13;
  const double reg_value_ = 2e-7;

  std::vector<Int> parent_;

  // pattern-only data computed in setup
  std::vector<Int> ptrT_, rowsT_;   // permuted upper triangle pattern
  std::vector<Int64> map_;          // position in val_ of each entry of valT_
  std::vector<double> valT_;        // permuted upper triangle values
  std::vector<Int64> patptr_;       // pattern of rows of L
  std::vector<Int> pat_;
  // link_[c]: column c+1 is the parent of c and struct(L(:,c)) is
  // {c} + struct(L(:,c+1)), so c and c+1 share all their off-diagonal rows
  std::vector<char> link_;
  std::vector<double> x_;          // factorisation work space
  // per row: entries of L scanned by its factorisation, plus two (setup)
  std::vector<double> rowwork_;
  // next free slot of each column (atomic: read by waiting top rows)
  std::unique_ptr<std::atomic<Int64>[]> next_;
  Int next_n_ = 0;
  double flops_;

  // Parallel schedule (pattern-only, built in setup).
  // Row r depends only on rows in its etree subtree, so independent subtrees
  // can be factorised concurrently. Rows whose subtree work is below a cutoff
  // are grouped into serial subtree tasks; the rows above (top region) run as
  // a wavefront: each top row waits, column by column, for the earlier rows of
  // the column. The arithmetic of each row is unchanged.
  bool par_ = false;
  std::vector<Int> leafroot_;   // root of each subtree task
  std::vector<Int64> subptr_;   // rows of subtree task i: subrows_[subptr_[i]..]
  std::vector<Int> subrows_;
  std::vector<Int> toprows_;    // top rows, increasing
  // minimum total row work (inner-loop multiply-adds) to factorise in parallel
  const double kParMinWork = 1e7;
  const double kParMinCutoff = 1e5;
  // maximum number of linked columns factorRow processes as one block
  static constexpr Int kMaxBlock = 16;
  // spins with a pause before a waiting top row yields its thread
  static constexpr Int kSpinPause = 256;

  // Parallel triangular solves on the same schedule (built when par_).
  // Forward: each row gathers x[r] -= L(r,i) * x[i] over i ascending (the
  // same operations, in the same order, as the serial column scatter), rows
  // run on the etree DAG: leaf tasks (subtree tasks, then childless top rows)
  // in parallel, a top row run by the last of its children to finish.
  // Backward: column dot products, top rows serially in descending order,
  // then the subtree tasks in parallel.
  std::vector<Int> rcol_;          // columns of row r of L, ascending, from
  std::vector<double> valR_;       // patptr_[r]; valR_ = values (by factor)
  std::vector<Int> pmap_;          // pat_ entry -> offset in its sorted row
  std::vector<Int> solveleaf_;     // subtree roots, then childless top rows
  std::vector<Int> nchild_;        // etree children of each top row
  std::unique_ptr<std::atomic<Int>[]> pending_;  // children still running
  std::vector<Int> grpptr_;        // groups of consecutive leaf tasks
  void buildSolveIndex();
  void solveParallel(double* x, int part);

  // forward solve of the first rhs fused into the factorisation
  // (parallel path only; bit-identical to the unfused forward)
  std::vector<double> fy_;         // permuted rhs, then L^-1 rhs
#ifndef NDEBUG
  std::vector<double> fy_rhs_;     // copy of the permuted rhs (debug check)
#endif
  bool fy_pending_ = false;        // fy_ holds a rhs for the next factor
  bool fy_ready_ = false;          // fy_ holds L^-1 rhs of this factor
  void fusedForward(double* w);

  void buildSchedule(const std::vector<double>& rowwork);
  template <int kMode>
  inline void factorRow(Int row, const double* val, double* x, double* fy);
  template <int kMode>
  inline Int64 slot(Int col, Int row) const;

  std::vector<double> as_buffer_;

  Info& info_;
  IpmData& data_;
  const Regularisation& regul_;
  const Model& model_;
  const Control& control_;

  void etreeAndCounts(const std::vector<Int>& ptr, const std::vector<Int>& rows,
                      std::vector<Int64>& colcount);
  void computeRowPatterns(std::vector<double>& rowwork);
  Int factor(const std::vector<double>& val, double* fy = nullptr);
  // part: 1 forward, 2 diagonal + backward, 3 both
  void solve(std::vector<double>& x, int part = 3);

 public:
  UpLookingSolver(KktMatrix& kkt, Info& info, IpmData& data,
                  const Regularisation& regul, const Model& model,
                  const Control& control);

  Int factorAS(const std::vector<double>& scaling) override;
  Int factorNE(const std::vector<double>& scaling) override;
  Int solveNE(const std::vector<double>& rhs,
              std::vector<double>& lhs) override;
  Int solveAS(const std::vector<double>& rhs_x,
              const std::vector<double>& rhs_y, std::vector<double>& lhs_x,
              std::vector<double>& lhs_y) override;
  Int setup() override;
  void clear() override { valid_ = false; }
  double flops() const override { return flops_; }
  double spops() const override { return 0; }
  double nz() const override { return valL_.size(); }
  void getReg(std::vector<double>& reg) override;
  void setFusedRhsAS(const std::vector<double>& rhs_x,
                     const std::vector<double>& rhs_y) override;
  void setFusedRhsNE(const std::vector<double>& rhs) override;

  LinearSolverType type() const override { return kUpLookingType; }
};

}  // namespace hipo

#endif