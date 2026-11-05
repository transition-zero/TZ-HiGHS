#include "FactorHighsSolver.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__)
#include <unistd.h>
#endif

#include "HighsExternalApi.h"
#include "MemoryGuard.h"
#include "Status.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "parallel/HighsParallel.h"
#include "util/stringutil.h"

namespace hipo {

// Column count above which a column of A is ordered as an AS border column
// (see borderOrdering).
static const Int kBorderColCount = 200;
static const char* const kMetisBorderString = "metis-border";

// Physical memory in bytes, or a conservative fallback if it is not known.
static double physicalMemoryBytes() {
  double bytes = 0.0;
#ifdef __APPLE__
  uint64_t mem = 0;
  size_t len = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0)
    bytes = (double)mem;
#elif defined(_WIN32)
  MEMORYSTATUSEX st;
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) bytes = (double)st.ullTotalPhys;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
  long pages = sysconf(_SC_PHYS_PAGES);
  long page_size = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_size > 0) bytes = (double)pages * (double)page_size;
#endif
#ifdef __linux__
  // In a container, the cgroup memory limit can be below the physical memory
  // (cgroup v2, then v1); sysconf does not see it.
  double cgroup_limit = 0.0;
  for (const char* path : {"/sys/fs/cgroup/memory.max",
                           "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
    std::ifstream file(path);
    std::string text;
    if (file && std::getline(file, text)) {
      cgroup_limit = parseCgroupMemoryLimit(text);
      break;
    }
  }
  bytes = effectiveMemoryBytes(bytes, cgroup_limit);
#endif
  if (bytes <= 0.0) bytes = kSystemMemoryFallbackGB * 1024.0 * 1024.0 * 1024.0;
  return bytes;
}

FactorHighsSolver::FactorHighsSolver(KktMatrix& kkt, Options& options,
                                     const Model& model,
                                     const Regularisation& regul, Info& info,
                                     IpmData& record, const Logger& logger)
    : FH_{},
      kkt_{kkt},
      regul_{regul},
      info_{info},
      data_{record},
      logger_{logger},
      model_{model},
      options_{options} {
  FH_.setBlockSize(options.block_size);
  FH_.setLogger(&logger);
}

void FactorHighsSolver::clear() {
  valid_ = false;
  FH_.newIter();
}

// =========================================================================
// Analyse phase
// =========================================================================

// Columns of A with more than kBorderColCount nonzeros (e.g. capacity
// variables with one entry per snapshot) sit in the top separators of a
// nested dissection of the AS and couple nearly every front up to the root.
// borderOrdering orders the AS with METIS after leaving out the A entries of
// these columns, and then puts the columns last, as a dense root border: the
// fill they cause is then confined to the reach of their rows in the sparse
// part. Returns nonzero if no column qualifies or on failure; d is the number
// of border columns.
Int FactorHighsSolver::borderOrdering(const std::vector<Int>& rows,
                                      const std::vector<Int>& ptr, Int* perm,
                                      Int& d) const {
  const HighsSparseMatrix& A = model_.A();
  const Int n = A.num_col_;
  const Int N = ptr.size() - 1;
  std::vector<char> is_border(N, 0);
  d = 0;
  for (Int i = 0; i < n; ++i) {
    if (A.start_[i + 1] - A.start_[i] > kBorderColCount) {
      is_border[i] = 1;
      ++d;
    }
  }
  if (d == 0) return 1;

  // lower triangle of the AS without the A entries of the border columns
  std::vector<Int> ptr0(N + 1, 0), rows0;
  rows0.reserve(rows.size());
  for (Int j = 0; j < N; ++j) {
    for (Int el = ptr[j]; el < ptr[j + 1]; ++el) {
      if (is_border[j] && rows[el] >= n) continue;
      rows0.push_back(rows[el]);
    }
    ptr0[j + 1] = rows0.size();
  }
  std::vector<Int> full_ptr, full_rows;
  if (fullFromLower(N, rows0.size(), ptr0.data(), rows0.data(), full_ptr,
                    full_rows))
    return 1;
  std::vector<Int> perm0(N);
  if (FH_.reorderMetis(N, rows0.size(), full_rows.data(), full_ptr.data(),
                       perm0.data(), true, options_.random_seed))
    return 1;

  Int next = 0;
  for (Int j = 0; j < N; ++j)
    if (!is_border[perm0[j]]) perm[next++] = perm0[j];
  for (Int i = 0; i < n; ++i)
    if (is_border[i]) perm[next++] = i;
  assert(next == N);
  return 0;
}

Int FactorHighsSolver::analyseAS(Symbolic& S) {
  // Perform analyse phase of augmented system and return symbolic factorisation
  // in object S and the status.

  if (!kkt_.AS_ready) return kErrorAnalyse;

  const Int m = model_.A().num_row_;
  const Int n = model_.A().num_col_;

  std::vector<Int> pivot_signs(n + m, -1);
  for (Int i = 0; i < m; ++i) pivot_signs[n + i] = 1;

  logger_.printInfo("Performing AS analyse phase\n");

  Clock clock;
  Int status = chooseOrdering(kkt_.rowsAS, kkt_.ptrAS, pivot_signs, S,
                              ordering_AS_, "AS");
  info_.times[kAnalyseTime_AS] += clock.stop();

  return status;
}

Int FactorHighsSolver::analyseNE(Symbolic& S) {
  // Perform analyse phase of normal equations and return symbolic factorisation
  // in object S and the status. Structure of the matrix must be already
  // computed.

  if (!kkt_.NE_ready) return kErrorAnalyse;

  std::vector<Int> pivot_signs(model_.A().num_row_, 1);

  logger_.printInfo("Performing NE analyse phase\n");

  Clock clock;
  Int status = chooseOrdering(kkt_.rowsNE, kkt_.ptrNE, pivot_signs, S,
                              ordering_NE_, "NE");
  info_.times[kAnalyseTime_NE] += clock.stop();

  return status;
}

// =========================================================================
// Factorise phase
// =========================================================================

Int FactorHighsSolver::factorAS(const std::vector<double>& scaling) {
  assert(!this->valid_);
  if (!kkt_.isAS()) return kErrorFactorise;

  kkt_.buildASvalues(scaling);

  // Static regularisation of the augmented system. FactorHighs pivots only
  // within supernodes, so it relies on regularisation to bound the growth
  // caused by x-pivots -(Theta^-1) close to zero; with 1e-12/1e-10 the late
  // factorisations have O(1) backward error that refinement cannot remove.
  // The value is recorded (getReg) and refinement targets it.
  // FactorHighs adds its first value to positive pivots (y block, Rd) and
  // subtracts the second from negative pivots (x block, Rp). Rd is what bounds
  // the growth; Rp is kept smaller because every direction solves the dual
  // equation only up to Rp * dx, which becomes the dual residual floor (free
  // columns, whose only pivot is -Rp, carry it to the solution).
  FH_.setRegularisation(kRegAugmentedFactorHighsDual * dual_reg_scale_,
                        kRegAugmentedFactorHighsPrimal * primal_reg_scale_);
  // Refinement targets the recorded regularisation: record all of it, so that
  // refinement and the factor agree (otherwise refinement work grows).
  FH_.setRecordTotalReg(true);

  Clock clock;
  if (FH_.factorise(kkt_.S, kkt_.n(), kkt_.nz(), kkt_.rowsAS.data(),
                    kkt_.ptrAS.data(), kkt_.valAS.data()))
    return kErrorFactorise;
  info_.times[kFactoriseTime] += clock.stop();
  info_.factor_number++;

  this->valid_ = true;
  return kOk;
}

Int FactorHighsSolver::factorNE(const std::vector<double>& scaling) {
  assert(!this->valid_);
  if (!kkt_.isNE()) return kErrorFactorise;

  kkt_.buildNEvalues(scaling);

  // set static regularisation, since it may have changed
  FH_.setRegularisation(regul_.primal, regul_.dual);
  // Normal equations: record only the static shift, so that refinement
  // removes part of the doubled regularisation of the SPD factor (more
  // accurate directions; recording the total costs iterations).
  FH_.setRecordTotalReg(false);

  Clock clock;
  if (FH_.factorise(kkt_.S, kkt_.n(), kkt_.nz(), kkt_.rowsNE.data(),
                    kkt_.ptrNE.data(), kkt_.valNE.data()))
    return kErrorFactorise;
  info_.times[kFactoriseTime] += clock.stop();
  info_.factor_number++;

  this->valid_ = true;
  return kOk;
}

// =========================================================================
// Solve phase
// =========================================================================

Int FactorHighsSolver::solveAS(const std::vector<double>& rhs_x,
                               const std::vector<double>& rhs_y,
                               std::vector<double>& lhs_x,
                               std::vector<double>& lhs_y) {
  assert(this->valid_);
  assert(kkt_.isAS());

  const Int n = rhs_x.size();
  const Int m = rhs_y.size();

  // The rhs is copied into the buffer already permuted, and the solution is
  // copied out of it unpermuted: same values as copy, permute, solve,
  // unpermute and copy, without the temporary vectors of the permutations.
  const Int* iperm = kkt_.S.iperm().data();
  assert(static_cast<Int>(kkt_.S.iperm().size()) == n + m);

  Clock clock;
  as_buffer_.resize(n + m);
  double* buf = as_buffer_.data();
  for (Int i = 0; i < n; ++i) buf[iperm[i]] = rhs_x[i];
  for (Int i = 0; i < m; ++i) buf[iperm[n + i]] = rhs_y[i];
  info_.times[kInsertSplitTime] += clock.stop();

  clock.start();
  if (FH_.solvePermuted(buf)) return kErrorSolve;
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;

  data_.back().num_solves++;

  clock.start();
  lhs_x.resize(n);
  lhs_y.resize(m);
  for (Int i = 0; i < n; ++i) lhs_x[i] = buf[iperm[i]];
  for (Int i = 0; i < m; ++i) lhs_y[i] = buf[iperm[n + i]];
  info_.times[kInsertSplitTime] += clock.stop();

  return kOk;
}

Int FactorHighsSolver::solveNE(const std::vector<double>& rhs,
                               std::vector<double>& lhs) {
  assert(this->valid_);
  assert(kkt_.isNE());

  // Permutation fused with the copies of rhs and solution (see solveAS).
  const Int m = rhs.size();
  const Int* iperm = kkt_.S.iperm().data();
  assert(static_cast<Int>(kkt_.S.iperm().size()) == m);

  Clock clock;
  as_buffer_.resize(m);
  double* buf = as_buffer_.data();
  for (Int i = 0; i < m; ++i) buf[iperm[i]] = rhs[i];
  if (FH_.solvePermuted(buf)) return kErrorSolve;
  lhs.resize(m);
  for (Int i = 0; i < m; ++i) lhs[i] = buf[iperm[i]];
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;

  data_.back().num_solves++;

  return kOk;
}

// =========================================================================
// Automatic selections
// =========================================================================

Int FactorHighsSolver::setup() {
  if (kkt_.S.empty()) {
    Clock clock;
    setParallelBeforeSymbolic();
    if (Int status = setNla()) return status;
    setParallelAfterSymbolic();
    printParallel();
    info_.times[kAnalyseTime] += clock.stop();

    if (!options_.timeless_log) {
      std::stringstream log_stream;
      log_stream << textline("Analyse time:")
                 << fix(info_.times[kAnalyseTime], 0, 2) << '\n';
      logger_.print(log_stream.str().c_str());
    }

    kkt_.S.print(logger_, logger_.debug(1));

    if (kkt_.S.storage() > kParallelLargeStorageGB * 1024 * 1024 * 1024) {
      logger_.printw("Large amount of memory required\n");
    }

    logger_.print("\n");
  }

  return kOk;
}

Int FactorHighsSolver::chooseNla() {
  Symbolic symb_NE{};
  Symbolic symb_AS{};
  bool failure_NE = false;
  bool failure_AS = false;
  bool overflow_NE = false;
  bool overflow_AS = false;

  const bool AS_possible = true;
  const bool NE_possible = !model_.nonSeparableQp();

  const bool expect_AS_much_cheaper =
      model_.nzNElb() > model_.nzAS() * kSkipNENzBoundsRatio;
  const bool expect_NE_much_cheaper =
      model_.nzAS() > model_.nzNEub() * kSkipSystemNzBoundsRatio;

  const bool skip_AS = NE_possible && expect_NE_much_cheaper;
  const bool skip_NE = AS_possible && expect_AS_much_cheaper;

  bool allow_skip_AS = true;
  bool allow_skip_NE = true;

  auto run_structure_NE = [&]() {
    if (!NE_possible || (skip_NE && allow_skip_NE)) {
      failure_NE = true;
      logger_.printInfo("NE skipped\n");
    } else {
      Int status = kkt_.buildNEstructure();
      if (status) {
        failure_NE = true;
        if (status == kErrorOverflow) {
          logger_.printInfo("Integer overflow forming NE matrix\n");
          overflow_NE = true;
        }
        return;
      }
    }
  };

  bool NE_analysed = false;
  auto run_analyse_NE = [&]() {
    if (failure_NE || NE_analysed) return;
    NE_analysed = true;
    Int NE_status = analyseNE(symb_NE);
    if (NE_status) failure_NE = true;
  };

  auto run_analyse_AS = [&]() {
    if (!AS_possible || (skip_AS && allow_skip_AS)) {
      failure_AS = true;
      logger_.printInfo("AS skipped\n");
    } else {
      Int AS_status = kkt_.buildASstructure();
      if (!AS_status) AS_status = analyseAS(symb_AS);
      if (AS_status) failure_AS = true;
      if (AS_status == kErrorOverflow) {
        logger_.printInfo("Integer overflow forming AS matrix\n");
        overflow_AS = true;
      }

      // If NE has more nonzeros than the factor of AS, then it's likely that AS
      // will be preferred, so stop computation of NE.
      Int64 NE_nz_limit = symb_AS.nz() * kSystemSymbNzMult;
      if (failure_AS || NE_nz_limit > kHighsIInf) NE_nz_limit = kHighsIInf;
      kkt_.NE_nz_limit.store(NE_nz_limit, std::memory_order_relaxed);
    }
  };

  // In parallel, run AS analyse and build NE structure. NE analyse is started
  // speculatively, without waiting for AS analyse to finish, as soon as the
  // first AS ordering has been analysed, if the NE matrix does not have too many
  // nz compared to that AS factor (this avoids wasting work when NE is
  // interrupted later). If NE analysed speculatively turns out to have too many
  // nz compared to the final AS factor, the NE result is discarded below,
  // exactly as if NE analyse had been interrupted, so that the outcome is the
  // same as running them in sequence.
  if (options_.getParallel(ParallelTechnique::kAnalyse)) {
    AS_first_nz_.store(-1, std::memory_order_relaxed);
    std::atomic<bool> AS_done{false};
    // AS analyse runs on whichever thread claims it first. The scheduler does
    // not guarantee that a spawned task is ever stolen (a worker going to
    // sleep can miss the wake-up); only the owner's taskWait runs it for
    // sure. So the wait below must not spin on a task nobody has started:
    // if no worker has claimed AS analyse by then, this thread runs it.
    std::atomic<bool> AS_claimed{false};
    auto claim_and_run_AS = [&]() {
      if (AS_claimed.exchange(true, std::memory_order_acq_rel)) return;
      run_analyse_AS();
      AS_done.store(true, std::memory_order_release);
    };
    highs::parallel::TaskGroup tg;
    tg.spawn([&]() { claim_and_run_AS(); });
    run_structure_NE();
    if (!failure_NE) {
      claim_and_run_AS();
      Int64 hint = -1;
      while (!AS_done.load(std::memory_order_acquire) &&
             (hint = AS_first_nz_.load(std::memory_order_acquire)) < 0)
        std::this_thread::yield();
      if (hint < 0) hint = AS_first_nz_.load(std::memory_order_acquire);
      if (hint >= 0 && static_cast<double>(kkt_.ptrNE.back()) <
                           hint * kSystemSymbNzMult)
        tg.spawn([&]() { run_analyse_NE(); });
    }
    tg.taskWait();

    if (NE_analysed && !failure_NE &&
        kkt_.ptrNE.back() >= kkt_.NE_nz_limit.load(std::memory_order_relaxed)) {
      logger_.printInfo("NE interrupted\n");
      failure_NE = true;
    }
  } else {
    run_analyse_AS();
    run_structure_NE();
  }

  // if NE was skipped but AS failed, use NE
  if (skip_NE && failure_AS) {
    allow_skip_NE = false;
    run_structure_NE();
  }

  run_analyse_NE();

  // if AS was skipped but NE failed, use AS
  if (skip_AS && failure_NE) {
    allow_skip_AS = false;
    run_analyse_AS();
  }

  Int status = kOk;

  std::stringstream log_stream;

  if (failure_NE && !failure_AS) {
    options_.nla = kHipoAugmentedString;
    if (skip_NE && allow_skip_NE)
      log_stream << textline("Newton system:")
                 << "AS preferred (NE skipped: nnz(AA^T) >= " <<
                 std::to_string(static_cast<int>(kSkipNENzBoundsRatio))
                 << " x nnz(AS))\n";
    else
      log_stream << textline("Newton system:") << "AS preferred (NE failed)\n";
  } else if (failure_AS && !failure_NE) {
    options_.nla = kHipoNormalEqString;
    log_stream << textline("Newton system:") << "NE preferred (AS failed)\n";
  } else if (failure_AS && failure_NE) {
    if (overflow_AS && overflow_NE)
      status = kErrorOverflow;
    else
      status = kErrorAnalyse;

    logger_.printe("Both NE and AS failed analyse phase\n");
  } else {
    // Total number of operations, given by dense flops and sparse indexing
    // operations, weighted with an empirical factor
    double ops_NE = symb_NE.flops() + symb_NE.spops() * kSystemSpopsWeight;
    double ops_AS = symb_AS.flops() + symb_AS.spops() * kSystemSpopsWeight;

    double sn_size_NE = (double)symb_NE.size() / symb_NE.sn();
    double sn_size_AS = (double)symb_AS.size() / symb_AS.sn();

    double ratio_ops = ops_NE / ops_AS;
    double ratio_sn = sn_size_AS / sn_size_NE;

    // estimated cost, including a fixed overhead per supernode
    double cost_NE = ops_NE + symb_NE.sn() * kSystemSnOverhead;
    double cost_AS = ops_AS + symb_AS.sn() * kSystemSnOverhead;
    double ratio_cost = cost_NE / cost_AS;

    bool NE_much_more_expensive = ratio_cost > kSystemRatioOpsThresh;
    bool AS_not_too_expensive = ratio_ops > kSystemRatioOpsMin;
    bool sn_AS_larger_than_NE = ratio_sn > kSystemRatioSnThresh;

    if (NE_much_more_expensive ||
        (sn_AS_larger_than_NE && AS_not_too_expensive)) {
      options_.nla = kHipoAugmentedString;
      log_stream << textline("Newton system:") << "AS preferred\n";
    } else {
      options_.nla = kHipoNormalEqString;
      log_stream << textline("Newton system:") << "NE preferred\n";

      // Memory guard (MemoryGuard.h): if the NE factor would take too much
      // of the memory and AS fits, or NE does not fit at all and AS needs
      // less, use AS.
      const double ram = physicalMemoryBytes();
      const NlaMemoryGuard guard =
          nlaMemoryGuard(symb_NE.storage(), symb_AS.storage(), ram);
      if (guard != NlaMemoryGuard::kKeepNE) {
        options_.nla = kHipoAugmentedString;
        const double gb = 1024.0 * 1024.0 * 1024.0;
        log_stream.str("");
        log_stream << textline("Newton system:")
                   << (guard == NlaMemoryGuard::kASFits
                           ? "AS preferred (NE factor too large for memory: NE "
                           : "AS preferred (NE factor does not fit in memory: "
                             "NE ")
                   << fix(symb_NE.storage() / gb, 0, 2) << " GB, AS "
                   << fix(symb_AS.storage() / gb, 0, 2) << " GB, RAM "
                   << fix(ram / gb, 0, 2) << " GB)\n";
      }
    }
  }

  logger_.print(log_stream.str().c_str());

  if (status == kOk) {
    if (options_.nla == kHipoAugmentedString) {
      kkt_.S = std::move(symb_AS);
      kkt_.freeNEmemory();
    } else {
      kkt_.S = std::move(symb_NE);
      kkt_.freeASmemory();
    }
  }

  return status;
}

Int FactorHighsSolver::chooseOrdering(const std::vector<Int>& rows,
                                      const std::vector<Int>& ptr,
                                      const std::vector<Int>& signs,
                                      Symbolic& S, std::string& ordering,
                                      const std::string& nla) {
  // Run analyse phase.
  // - If ordering is "amd", "metis", "rcm" run only the ordering requested.
  // - If ordering is "choose", run "amd", "metis", and choose the best.

  std::vector<std::string> orderings_to_try;
  if (options_.ordering != kHighsChooseString)
    orderings_to_try.push_back(options_.ordering);
  else {
    orderings_to_try.push_back(kHipoAmdString);
    orderings_to_try.push_back(kHipoMetisString);

    // rcm is much worse in general, so no point in trying for now

    // AS with dense columns of A: also try METIS with them as a root border
    if (nla == "AS") {
      const HighsSparseMatrix& A = model_.A();
      for (Int i = 0; i < A.num_col_; ++i) {
        if (A.start_[i + 1] - A.start_[i] > kBorderColCount) {
          orderings_to_try.push_back(kMetisBorderString);
          break;
        }
      }
    }
  }

  const Int k = orderings_to_try.size();

  std::vector<HighsBool> failure(k, false);

  if (nla == "NE") {
    if (ptr.back() >= kkt_.NE_nz_limit.load(std::memory_order_relaxed)) {
      logger_.printInfo("NE interrupted\n");
      return kErrorAnalyse;
    }
  }

  // compute full-format matrix without diagonal entries
  std::vector<Int> full_ptr, full_rows;
  if (fullFromLower(ptr.size() - 1, rows.size(), ptr.data(), rows.data(),
                    full_ptr, full_rows)) {
    // the orderings index the full matrix with Int
    logger_.printInfo("Integer overflow forming full %s matrix for ordering\n",
                      nla.c_str());
    return kErrorOverflow;
  }
  Int n = full_ptr.size() - 1;
  std::vector<Int> perm(n), iperm(n);

  std::vector<std::vector<Int>> permutations(k, std::vector<Int>(n));

  std::vector<Symbolic> symbolics(k, S);
  Int border_d = 0;

  auto run_ordering_and_analyse = [&](Int i) {
    Int amd_status = 0;
    logger_.printInfo("Running %s for %s\n", orderings_to_try[i].c_str(),
                      nla.c_str());

    if (n > 0) {
      if (orderings_to_try[i] == kHipoMetisString) {
        Int status = FH_.reorderMetis(n, rows.size(), full_rows.data(),
                                      full_ptr.data(), permutations[i].data(),
                                      true, options_.random_seed);
        if (status) failure[i] = true;

      } else if (orderings_to_try[i] == kHipoAmdString) {
        Int status =
            FH_.reorderAmd(n, rows.size(), full_rows.data(), full_ptr.data(),
                           permutations[i].data(), true);
        if (status) {
          failure[i] = true;
          amd_status = status;
        }

      } else if (orderings_to_try[i] == kMetisBorderString) {
        Int d = 0;
        if (borderOrdering(rows, ptr, permutations[i].data(), d))
          failure[i] = true;
        border_d = d;
        logger_.printInfo("AS border ordering: %d columns of A with more "
                          "than %d nonzeros\n",
                          (int)d, (int)kBorderColCount);

      } else if (orderings_to_try[i] == kHipoRcmString) {
        Int status =
            FH_.reorderRcm(n, rows.size(), full_rows.data(), full_ptr.data(),
                           permutations[i].data(), true);
        if (status) failure[i] = true;

      } else {
        assert(1 == 0);
      }
    }

    logger_.printInfo("Finished %s for %s\n", orderings_to_try[i].c_str(),
                      nla.c_str());

    if (failure[i]) {
      if (orderings_to_try[i] == kHipoAmdString) {
        // AMD returns -1 also when n or nnz exceed what its integer type
        // allows, and -2 for an invalid pattern.
        logger_.printInfo(
            "Error with %s for %s: status %d (%s), n %d, nnz %lld\n",
            orderings_to_try[i].c_str(), nla.c_str(), (int)amd_status,
            amd_status == -1 ? "problem too large or out of memory"
                             : "invalid input",
            (int)n, (long long)full_rows.size());
      } else {
        logger_.printInfo("Error with %s for %s\n", orderings_to_try[i].c_str(),
                          nla.c_str());
      }
      return;
    }

    failure[i] =
        FH_.analyse(symbolics[i], ptr.size() - 1, rows.size(), rows.data(),
                    ptr.data(), signs.data(), permutations[i].data());

    // Let chooseNla know the size of the first AS factor available.
    if (nla == "AS" && !failure[i]) {
      Int64 expected = -1;
      AS_first_nz_.compare_exchange_strong(expected, symbolics[i].nz(),
                                           std::memory_order_acq_rel);
    }

    if (failure[i] && logger_.debug(2)) {
      logger_.print("Failed symbolic:");
      symbolics[i].print(logger_, true);
    }
  };

  const bool parallel_ordering =
      nla == "NE" ? options_.getParallel(ParallelTechnique::kOrderNE)
                  : options_.getParallel(ParallelTechnique::kOrderAS);

  if (parallel_ordering) {
    highs::parallel::for_each(
        0, k, [&](Int start, Int end) { run_ordering_and_analyse(start); }, 1);
  } else {
    for (Int i = 0; i < k; ++i) run_ordering_and_analyse(i);
  }

  // The border ordering is kept only if it is clearly cheaper than the
  // standard orderings (outside the flops tie band), so that instances where
  // the dense columns do not drive the fill keep their ordering, and only for
  // the multifrontal factorisation: what it buys is a short critical path
  // and one dense BLAS-3 root front instead of a chain of large fronts. A
  // factor that hipo_factor = choose runs on the serial, scalar up-looking
  // factorisation has neither, and there its smaller flops count only moves
  // the flops-based IPM policies (refinement, correctors) of the instance.
  const bool uplooking_forced = options_.factor == kHipoFactorUplooking;
  const bool multifrontal_forced = options_.factor == kHipoFactorMultifrontal;
  for (Int i = 0; i < k; ++i) {
    if (orderings_to_try[i] != kMetisBorderString || failure[i]) continue;
    if (!multifrontal_forced &&
        (uplooking_forced ||
         upLookingPreferred(symbolics[i].flops(), (double)symbolics[i].nz(),
                            symbolics[i].spops(), (double)n))) {
      logger_.printInfo("%20s for %s: %.2e, up-looking factor, dropped\n",
                        orderings_to_try[i].c_str(), nla.c_str(),
                        symbolics[i].flops());
      failure[i] = true;
      continue;
    }
    double best_other = kHighsInf;
    for (Int j = 0; j < k; ++j) {
      if (j != i && !failure[j])
        best_other = std::min(best_other, symbolics[j].flops());
    }
    if (best_other < kHighsInf &&
        kOrderingFlopsThresh * symbolics[i].flops() >= best_other) {
      logger_.printInfo("%20s for %s: %.2e, not clearly cheaper, dropped\n",
                        orderings_to_try[i].c_str(), nla.c_str(),
                        symbolics[i].flops());
      failure[i] = true;
    }
  }

  Int num_success = 0;
  for (bool b : failure) {
    if (!b) ++num_success;
  }

  if (num_success > 0) {
    for (Int i = 0; i < k; ++i) {
      if (!failure[i])
        logger_.printInfo(
            "%20s for %s: %.2e %.2f\n", orderings_to_try[i].c_str(),
            nla.c_str(), symbolics[i].flops(),
            static_cast<double>(symbolics[i].size()) / symbolics[i].sn());
    }

    // find the ordering with best flops
    double best_flops = kHighsInf;
    for (Int i = 0; i < k; ++i) {
      if (!failure[i] && symbolics[i].flops() < best_flops) {
        best_flops = symbolics[i].flops();
      }
    }

    // find orderings with flops within kOrderingFlopsThresh of the best
    std::vector<Int> consider;
    for (Int i = 0; i < k; ++i) {
      if (!failure[i] &&
          symbolics[i].flops() <= kOrderingFlopsThresh * best_flops) {
        consider.push_back(i);
      }
    }

    // among them, find the one with largest supernodes
    double best_sn_size = 0.0;
    Int chosen = -1;
    for (Int i : consider) {
      double sn_avg_size =
          static_cast<double>(symbolics[i].size()) / symbolics[i].sn();
      if (sn_avg_size > best_sn_size) {
        best_sn_size = sn_avg_size;
        chosen = i;
      }
    }

    // fix selection if one or more require too much memory
    const double bytes_thresh = kParallelLargeStorageGB * 1024 * 1024 * 1024;
    double best_memory = kHighsInf;
    Int ind_best_memory = -1;
    for (Int i = 0; i < k; ++i) {
      if (symbolics[i].storage() < best_memory) {
        best_memory = symbolics[i].storage();
        ind_best_memory = i;
      }
    }

    if (n == 0) chosen = 0;

    assert(chosen >= 0 && chosen < k);

    S = std::move(symbolics[chosen]);
    ordering = orderings_to_try[chosen];
  }

  return num_success > 0 ? kOk : kErrorAnalyse;
}

Int FactorHighsSolver::setNla() {
  std::stringstream log_stream;

  if (options_.nla == kHipoNormalEqString && model_.nonSeparableQp()) {
    logger_.printw("Normal equations not available for non-separable QP\n");
    options_.nla = kHighsChooseString;
  }

  if (options_.nla == kHipoAugmentedString) {
    Int status = kkt_.buildASstructure();
    if (!status) status = analyseAS(kkt_.S);
    if (status == kErrorOverflow) {
      logger_.printe("AS requested, integer overflow\n");
      return kErrorOverflow;
    } else if (status) {
      logger_.printe("AS requested, failed analyse phase\n");
      return kErrorAnalyse;
    }
    log_stream << textline("Newton system:") << "AS requested\n";

  } else if (options_.nla == kHipoNormalEqString) {
    Int status = kkt_.buildNEstructure();
    if (!status) status = analyseNE(kkt_.S);
    if (status == kErrorOverflow) {
      logger_.printe("NE requested, integer overflow\n");
      return kErrorOverflow;
    } else if (status) {
      logger_.printe("NE requested, failed analyse phase\n");
      return kErrorAnalyse;
    }
    log_stream << textline("Newton system:") << "NE requested\n";

  } else if (options_.nla == kHighsChooseString) {
    if (Int status = chooseNla()) return status;

  } else
    assert(1 == 0);

  if (logger_.debug(1))
    log_stream << textline("Ordering:")
               << (options_.nla == kHipoAugmentedString ? ordering_AS_
                                                        : ordering_NE_)
               << '\n';
  logger_.print(log_stream.str().c_str());

  return kOk;
}

void FactorHighsSolver::setParallelBeforeSymbolic() {
  const bool parallel_analyse_default = true;
  options_.chooseParallel(ParallelTechnique::kAnalyse,
                          parallel_analyse_default);

  const bool parallel_order_NE_default = true;
  options_.chooseParallel(ParallelTechnique::kOrderNE,
                          parallel_order_NE_default);

  const bool parallel_order_AS_default = true;
  options_.chooseParallel(ParallelTechnique::kOrderNE,
                          parallel_order_AS_default);

  const double A_nz_per_col = (double)model_.A().numNz() / model_.A().num_col_;
  const double A_nz_per_row = (double)model_.A().numNz() / model_.A().num_row_;
  const bool A_is_dense = A_nz_per_col > kParallelNEnzPerColThresh ||
                          A_nz_per_row > kParallelNEnzPerRowThresh;
  const bool A_is_large = model_.A().num_row_ > kParallelNEsizeThresh ||
                          model_.A().num_col_ > kParallelNEsizeThresh;

  const bool parallel_NE_struct_default = A_is_dense && A_is_large;
  options_.chooseParallel(ParallelTechnique::kNEStruct,
                          parallel_NE_struct_default);

  const bool parallel_NE_values_default = A_is_large;
  options_.chooseParallel(ParallelTechnique::kNEValues,
                          parallel_NE_values_default);
}

void FactorHighsSolver::setParallelAfterSymbolic() {
  bool parallel_tree = false;
  bool parallel_node = false;
  bool parallel_subtrees = false;

  if (is_substring_case(HighsExtras::blas::getInfo()->provider, "apple")) {
    // Blas on Apple do not work well with parallel_node, but parallel_tree
    // seems to always be beneficial.
    parallel_node = false;
    parallel_tree = true;
  } else {
    // Otherwise, parallel_node is active because it is triggered only if the
    // frontal matrix is large enough anyway.
    parallel_node = true;

    // parallel_tree is active unless the factorisation is tiny (few
    // supernodes or few flops). Trees of small supernodes (as in LP KKT
    // systems) also benefit, since serial subtrees below a cutoff are
    // processed as a single task, so the per-supernode task overhead is low.
    // There is no lower bound on the tree speedup (flops / critical ops):
    // the tree runs the same serial subtrees in parallel as the subtrees mode
    // below, and also overlaps them with the large fronts above the cutoff,
    // which still use parallel_node. Measured on C4D, the tree was as fast or
    // faster down to flops / critops = 1.02.
    const bool enough_sn = kkt_.S.sn() > kParallelMinNumberSn;
    const bool enough_flops = kkt_.S.flops() > kParallelLargeFlopsThresh;
    parallel_tree = enough_sn && enough_flops;

    // When the tree is switched off below (depth guard), the subtrees of
    // small fronts hanging off the critical path would still run one after
    // another. They are independent, so they are processed in parallel first;
    // the rest of the tree is then processed serially, with parallel_node.
    // (only used if the tree ends up off: see parallel_subtrees_ below)
    parallel_subtrees = enough_sn && enough_flops;
  }

  // If serial memory is too large, switch off tree parallelism to avoid
  // running out of memory
  double num_GB = kkt_.S.storage() / 1024 / 1024 / 1024;
  if (num_GB > kParallelLargeStorageGB) {
    parallel_tree = false;
    parallel_subtrees = false;
  }

  // switch off tree parallelism if depth of recursion is too large
  // (processing the subtrees in parallel does not recurse)
  if (kkt_.S.depth() > kParallelMaxTreeDepth) parallel_tree = false;

  // only if the tree is left to choose (not forced on or off by the user)
  const bool tree_by_default =
      options_.parallel[static_cast<Int>(ParallelTechnique::kTree)] ==
      ParallelType::kChoose;
  options_.chooseParallel(ParallelTechnique::kTree, parallel_tree);
  parallel_subtrees_ = parallel_subtrees && tree_by_default &&
                       !options_.getParallel(ParallelTechnique::kTree);
  options_.chooseParallel(ParallelTechnique::kNode, parallel_node);

  // choose parallelism for solve phase
  bool parallel_forward = false;
  bool parallel_backward = false;
  bool parallel_diag = false;
  if (kkt_.S.size() > kParallelSolveMinSize) {
    parallel_diag = true;

    if (kkt_.S.solveTreeSpeedup() > kParallelForwardMinSpeedup)
      parallel_forward = true;

    if (kkt_.S.solveTreeSpeedup() > kParallelBackwardMinSpeedup)
      parallel_backward = true;
  }

  options_.chooseParallel(ParallelTechnique::kForwardSolve, parallel_forward);
  options_.chooseParallel(ParallelTechnique::kBackwardSolve, parallel_backward);
  options_.chooseParallel(ParallelTechnique::kDiagonalSolve, parallel_diag);

  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
    assert(options_.parallel[i] == ParallelType::kOn ||
           options_.parallel[i] == ParallelType::kOff);

  FH_.setParallel(options_.getParallel(ParallelTechnique::kTree),
                  options_.getParallel(ParallelTechnique::kNode),
                  parallel_subtrees_);

  FH_.setParallelSolve(options_.getParallel(ParallelTechnique::kForwardSolve),
                       options_.getParallel(ParallelTechnique::kBackwardSolve),
                       options_.getParallel(ParallelTechnique::kDiagonalSolve));
}

void FactorHighsSolver::printParallel() const {
  std::stringstream log_stream;
  log_stream
      << textline("Parallelism:")
      << (options_.getParallel(ParallelTechnique::kAnalyse) ? "A" : "_")
      << (options_.getParallel(ParallelTechnique::kOrderNE) ? "O" : "_")
      << (options_.getParallel(ParallelTechnique::kOrderAS) ? "O" : "_") << "|"
      << (options_.getParallel(ParallelTechnique::kNEStruct) ? "S" : "_")
      << (options_.getParallel(ParallelTechnique::kNEValues) ? "V" : "_") << "|"
      << (options_.getParallel(ParallelTechnique::kTree)
              ? "T"
              : (parallel_subtrees_ ? "t" : "_"))
      << (options_.getParallel(ParallelTechnique::kNode) ? "N" : "_") << "|"
      << (options_.getParallel(ParallelTechnique::kForwardSolve) ? "F" : "_")
      << (options_.getParallel(ParallelTechnique::kDiagonalSolve) ? "D" : "_")
      << (options_.getParallel(ParallelTechnique::kBackwardSolve) ? "B" : "_")
      << '\n';
  logger_.printInfo(log_stream.str().c_str());
}

// =========================================================================
// Other stuff
// =========================================================================

double FactorHighsSolver::flops() const { return kkt_.S.flops(); }
double FactorHighsSolver::spops() const { return kkt_.S.spops(); }
double FactorHighsSolver::nz() const { return (double)kkt_.S.nz(); }
void FactorHighsSolver::getReg(std::vector<double>& reg) {
  FH_.getRegularisation(reg.data());

  // FactorHighs reports the change applied to each pivot. The x-block pivots
  // of the augmented system are -(Theta^-1 + Rp), so the primal
  // regularisation appears with a negative sign; the Newton system
  // (residuals6x6, computeOmega) expects Rp >= 0.
  if (kkt_.isAS())
    for (Int i = 0; i < model_.n(); ++i) reg[i] = -reg[i];
}

}  // namespace hipo
