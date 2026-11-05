#ifndef HIPO_FACTORHIGHS_SOLVER_H
#define HIPO_FACTORHIGHS_SOLVER_H

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <string>

#include "Info.h"
#include "IpmData.h"
#include "KktMatrix.h"
#include "LinearSolver.h"
#include "Model.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "parallel/HighsParallel.h"

namespace hipo {

// State of the automatic choice between NE and AS (chooseNla). It outlives
// setup() when the IPM starts on AS while NE analyse is still running
// (speculative start); resolveNla() then finishes the choice.
struct NlaChoice {
  Symbolic symb_NE{};
  Symbolic symb_AS{};
  bool failure_NE = false;
  bool failure_AS = false;
  bool overflow_NE = false;
  bool overflow_AS = false;
  bool NE_possible = false;
  bool skip_NE = false;
  bool skip_AS = false;
  bool allow_skip_AS = true;
  bool allow_skip_NE = true;
  bool NE_analysed = false;
  std::atomic<bool> AS_done{false};
  std::atomic<bool> AS_claimed{false};
  std::atomic<bool> NE_done{false};
  // the IPM runs on AS (in kkt.S) while NE analyse runs
  bool pending = false;
  // choice made after a speculative start: NE, to restart on
  bool restart_NE = false;
  std::string ordering_NE;
  // AS and NE analyse tasks, with parallel analyse only
  std::unique_ptr<highs::parallel::TaskGroup> tg;
};

class FactorHighsSolver : public LinearSolver {
  FHsolver FH_;
  KktMatrix& kkt_;
  const Regularisation& regul_;
  Info& info_;
  IpmData& data_;
  const Logger& logger_;
  const Model& model_;
  Options& options_;

  std::vector<double> as_buffer_;
  // tree off, but its subtrees below the cutoff processed in parallel
  bool parallel_subtrees_ = false;
  double primal_reg_scale_ = 1.0;
  double dual_reg_scale_ = 1.0;

  std::string ordering_AS_ = "none";
  std::atomic<Int64> AS_first_nz_{-1};
  std::string ordering_NE_ = "none";

  std::unique_ptr<NlaChoice> choice_;
  // NE chosen after a speculative start on AS, analysed by a previous solver
  std::unique_ptr<NlaChoice> adopted_;

  Int chooseNla();
  Int decideNla();
  void runStructureNE(NlaChoice& c);
  void runAnalyseNE(NlaChoice& c);
  void runAnalyseAS(NlaChoice& c);
  void claimAndRunAS(NlaChoice& c);
  void finishAS(NlaChoice& c, Int AS_status);
  Int setNla();
  void setParallelBeforeSymbolic();
  void setParallelAfterSymbolic();
  void printParallel() const;
  Int chooseOrdering(const std::vector<Int>& rows, const std::vector<Int>& ptr,
                     const std::vector<Int>& signs, Symbolic& S,
                     std::string& ordering, const std::string& nla,
                     const std::function<void(Int)>& on_done = nullptr);
  Int analyseAS(Symbolic& S, const std::function<void(Int)>& on_done = nullptr);
  Int borderOrdering(const std::vector<Int>& rows, const std::vector<Int>& ptr,
                     Int* perm, Int& d) const;
  Int analyseNE(Symbolic& S);

 public:
  FactorHighsSolver(KktMatrix& kkt, Options& options, const Model& model,
                    const Regularisation& regul, Info& info, IpmData& record,
                    const Logger& logger);

  Int factorAS(const std::vector<double>& scaling) override;
  Int factorNE(const std::vector<double>& scaling) override;
  Int solveNE(const std::vector<double>& rhs,
              std::vector<double>& lhs) override;
  Int solveAS(const std::vector<double>& rhs_x,
              const std::vector<double>& rhs_y, std::vector<double>& lhs_x,
              std::vector<double>& lhs_y) override;
  Int setup() override;

  // Speculative start: true while the IPM runs on AS and NE analyse has not
  // been compared yet. nlaReady(): NE analyse has finished.
  bool nlaPending() const { return choice_ && choice_->pending; }
  bool nlaReady() const {
    return choice_ && choice_->NE_done.load(std::memory_order_acquire);
  }
  // Wait for NE analyse and make the choice with the same rule as chooseNla.
  // Returns true if NE is chosen: the solve must restart on NE (takeNla, then
  // adoptNla on a new solver before its setup).
  bool resolveNla();
  std::unique_ptr<NlaChoice> takeNla() { return std::move(choice_); }
  void adoptNla(std::unique_ptr<NlaChoice> c) { adopted_ = std::move(c); }
  void clear() override;
  double flops() const override;
  double spops() const override;
  double nz() const override;
  void getReg(std::vector<double>& reg) override;
  void setPrimalRegScale(double scale) override { primal_reg_scale_ = scale; }
  void setDualRegScale(double scale) override { dual_reg_scale_ = scale; }
  LinearSolverType type() const override { return kFactorHighsType; }
  bool dropBadPivots() override {
    FH_.setDropBadPivots(true);
    return true;
  }
};

}  // namespace hipo

#endif
