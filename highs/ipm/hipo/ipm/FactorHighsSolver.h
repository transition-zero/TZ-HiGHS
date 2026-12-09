#ifndef HIPO_FACTORHIGHS_SOLVER_H
#define HIPO_FACTORHIGHS_SOLVER_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "Control.h"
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
  // Speculative ordering (AS only, NE skipped or impossible): the IPM starts
  // on the ordering that would win among those finished while the other AS
  // orderings finish; resolveNla() then compares it with the final choice and
  // restarts the IPM on that choice if they differ.
  bool spec_ordering_enabled = false;
  bool spec_ordering = false;
  std::atomic<bool> spec_ready{false};
  Symbolic symb_spec{};
  std::string ordering_spec;
  std::string ordering_AS_final = "none";
  // choice made after a speculative ordering start differs: restart on it
  bool restart_ordering = false;
  // analyse of a previous solve on the same KKT pattern, kept for a restart
  // that changes only values (Solver::restartObjectiveScaled): symb_AS with
  // ordering_AS_final if keep_on_AS, else symb_NE with ordering_NE
  bool keep_analysis = false;
  bool keep_on_AS = false;
  // the thread that runs chooseNla blocks on cv until AS analyse is claimed,
  // the speculative symbolic is ready or AS analyse is done
  std::mutex mtx;
  std::condition_variable cv;
  void notify() {
    { std::lock_guard<std::mutex> lk(mtx); }
    cv.notify_all();
  }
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
  const Control& control_;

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
                     const std::function<void(Int)>& on_done = nullptr,
                     const std::function<void(const std::string&,
                                              Symbolic&)>& on_first =
                         nullptr);
  Int analyseAS(Symbolic& S, const std::function<void(Int)>& on_done = nullptr,
                std::string* ordering_out = nullptr,
                const std::function<void(const std::string&, Symbolic&)>&
                    on_first = nullptr);
  Int borderOrdering(const std::vector<Int>& rows, const std::vector<Int>& ptr,
                     Int* perm, Int& d) const;
  Int analyseNE(Symbolic& S);
  // An analyse stopped by the time limit is a warning, otherwise an error
  void printAnalyseFailure(const char* message) const;

 public:
  FactorHighsSolver(KktMatrix& kkt, Options& options, const Model& model,
                    const Regularisation& regul, Info& info, IpmData& record,
                    const Logger& logger, const Control& control);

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
    if (!choice_) return false;
    if (choice_->spec_ordering)
      return choice_->AS_done.load(std::memory_order_acquire);
    return choice_->NE_done.load(std::memory_order_acquire);
  }
  // Wait for NE analyse (or the other AS orderings) and make the choice with
  // the same rule as chooseNla. Returns true if NE, or another AS ordering, is
  // chosen: the solve must restart on it (takeNla, then adoptNla on a new
  // solver before its setup).
  bool resolveNla();
  std::unique_ptr<NlaChoice> takeNla() { return std::move(choice_); }
  void adoptNla(std::unique_ptr<NlaChoice> c) { adopted_ = std::move(c); }
  const std::string& orderingAS() const { return ordering_AS_; }
  const std::string& orderingNE() const { return ordering_NE_; }
  void checkMemory() const override;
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
