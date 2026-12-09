#include "FactorHighsSolver.h"

#include <chrono>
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
#include <new>

#include "HighsExternalApi.h"
#include "MemoryGuard.h"
#include "Status.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "ipm/hipo/factorhighs/ReturnValues.h"
#include "parallel/HighsParallel.h"
#include "util/HighsAvailableMemory.h"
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
                                     IpmData& record, const Logger& logger,
                                     const Control& control)
    : FH_{},
      kkt_{kkt},
      regul_{regul},
      info_{info},
      data_{record},
      logger_{logger},
      model_{model},
      options_{options},
      control_{control} {
  FH_.setBlockSize(options.block_size);
  FH_.setLogger(&logger);
  // Stop the ordering and factorisation if the time limit is reached. Only the
  // time limit is checked, since the callback may run on a worker thread and
  // must not throw.
  FH_.setStopCallback(
      [](void* data) -> int {
        return static_cast<FactorHighsSolver*>(data)
            ->control_.timeLimitReached();
      },
      this);
}

void FactorHighsSolver::printAnalyseFailure(const char* message) const {
  if (control_.timeLimitReached())
    logger_.printw("%s", message);
  else
    logger_.printe("%s", message);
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

Int FactorHighsSolver::analyseAS(
    Symbolic& S, const std::function<void(Int)>& on_done,
    std::string* ordering_out,
    const std::function<void(const std::string&, Symbolic&)>& on_first) {
  // Perform analyse phase of augmented system and return symbolic factorisation
  // in object S and the status. on_done(status), if given, is called as soon as
  // S is final (see chooseOrdering).

  if (!kkt_.AS_ready) {
    if (on_done) on_done(kErrorAnalyse);
    return kErrorAnalyse;
  }

  const Int m = model_.A().num_row_;
  const Int n = model_.A().num_col_;

  std::vector<Int> pivot_signs(n + m, -1);
  for (Int i = 0; i < m; ++i) pivot_signs[n + i] = 1;

  logger_.printInfo("Performing AS analyse phase\n");

  Clock clock;
  Int status = chooseOrdering(kkt_.rowsAS, kkt_.ptrAS, pivot_signs, S,
                              ordering_out ? *ordering_out : ordering_AS_, "AS",
                              on_done, on_first);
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
                    kkt_.ptrAS.data(), kkt_.valAS.data(),
                    kkt_.AS_pattern_id))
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
                    kkt_.ptrNE.data(), kkt_.valNE.data(),
                    kkt_.NE_pattern_id))
    return kErrorFactorise;
  info_.times[kFactoriseTime] += clock.stop();
  info_.factor_number++;

  this->valid_ = true;
  return kOk;
}

// =========================================================================
// Solve phase
// =========================================================================

// Run f(begin, end) over [0, len): for the permuted copies of a solve, in
// fixed blocks of kParallelRefineBlock in parallel when len is large
// (>= kParallelNEMinNnz, where one copy costs about a millisecond or more) and
// there is more than one thread, otherwise once over the whole range. Each
// entry is a plain copy to or from a distinct position, so the results do not
// depend on the blocks.
template <typename F>
static void permuteBlocks(Int len, const F& f) {
  if (len < kParallelNEMinNnz || highs::parallel::num_threads() <= 1) {
    f(0, len);
    return;
  }
  const Int blocks = (len + kParallelRefineBlock - 1) / kParallelRefineBlock;
  highs::parallel::for_each(
      0, blocks,
      [&](Int start, Int stop) {
        f(start * kParallelRefineBlock,
          std::min(len, stop * kParallelRefineBlock));
      },
      1);
}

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
  const double* rx = rhs_x.data();
  const double* ry = rhs_y.data();
  permuteBlocks(n + m, [&](Int begin, Int end) {
    for (Int i = begin; i < std::min(end, n); ++i) buf[iperm[i]] = rx[i];
    for (Int i = std::max(begin, n); i < end; ++i)
      buf[iperm[i]] = ry[i - n];
  });
  info_.times[kInsertSplitTime] += clock.stop();

  clock.start();
  if (FH_.solvePermuted(buf)) return kErrorSolve;
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;

  data_.back().num_solves++;

  clock.start();
  lhs_x.resize(n);
  lhs_y.resize(m);
  double* lx = lhs_x.data();
  double* ly = lhs_y.data();
  permuteBlocks(n + m, [&](Int begin, Int end) {
    for (Int i = begin; i < std::min(end, n); ++i) lx[i] = buf[iperm[i]];
    for (Int i = std::max(begin, n); i < end; ++i)
      ly[i - n] = buf[iperm[i]];
  });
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
  const double* rp = rhs.data();
  permuteBlocks(m, [&](Int begin, Int end) {
    for (Int i = begin; i < end; ++i) buf[iperm[i]] = rp[i];
  });
  if (FH_.solvePermuted(buf)) return kErrorSolve;
  lhs.resize(m);
  double* lp = lhs.data();
  permuteBlocks(m, [&](Int begin, Int end) {
    for (Int i = begin; i < end; ++i) lp[i] = buf[iperm[i]];
  });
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
    // orderings may run outside the HiGHS scheduler (chooseOrdering)
    FH_.setMetisThreads(highs::parallel::num_threads());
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

void FactorHighsSolver::runStructureNE(NlaChoice& c) {
  if (!c.NE_possible || (c.skip_NE && c.allow_skip_NE)) {
    c.failure_NE = true;
    logger_.printInfo("NE skipped\n");
  } else {
    Int status = kkt_.buildNEstructure();
    if (status) {
      c.failure_NE = true;
      if (status == kErrorOverflow) {
        logger_.printInfo("Integer overflow forming NE matrix\n");
        c.overflow_NE = true;
      }
    }
  }
}

void FactorHighsSolver::runAnalyseNE(NlaChoice& c) {
  if (c.failure_NE || c.NE_analysed) return;
  c.NE_analysed = true;
  Int NE_status = analyseNE(c.symb_NE);
  if (NE_status) c.failure_NE = true;
}

void FactorHighsSolver::runAnalyseAS(NlaChoice& c) {
  if (c.skip_AS && c.allow_skip_AS) {
    c.failure_AS = true;
    logger_.printInfo("AS skipped\n");
    c.AS_done.store(true, std::memory_order_release);
    c.notify();
  } else {
    Int AS_status = kkt_.buildASstructure();
    if (AS_status)
      finishAS(c, AS_status);
    else if (c.spec_ordering_enabled)
      analyseAS(
          c.symb_AS, [this, &c](Int status) { finishAS(c, status); },
          &c.ordering_AS_final,
          [this, &c](const std::string& name, Symbolic& S) {
            // Memory guard (see kSpecOrderingMemoryRatio): what the other
            // orderings still hold (the full pattern, their workspace and
            // symbolic, about the size of this one) comes on top of the
            // IPM's peak, which grows with the factor.
            const double pattern_bytes =
                2.0 * kkt_.rowsAS.size() * sizeof(Int);
            const double ratio = (pattern_bytes + S.memory()) /
                                 std::max(1.0, S.storage());
            if (ratio > kSpecOrderingMemoryRatio) {
              logger_.printInfo(
                  "No speculative ordering start: analyse memory / factor "
                  "storage %.2f > %.2f\n",
                  ratio, kSpecOrderingMemoryRatio);
              return;
            }
            // the symbolic is moved: its statistics stay for the choice
            c.symb_spec = std::move(S);
            c.ordering_spec = name;
            c.spec_ready.store(true, std::memory_order_release);
            c.notify();
          });
    else
      analyseAS(c.symb_AS, [this, &c](Int status) { finishAS(c, status); });
  }
}

void FactorHighsSolver::finishAS(NlaChoice& c, Int AS_status) {
  if (AS_status) c.failure_AS = true;
  if (AS_status == kErrorOverflow) {
    logger_.printInfo("Integer overflow forming AS matrix\n");
    c.overflow_AS = true;
  }

  // If NE has more nonzeros than the factor of AS, then it's likely that AS
  // will be preferred, so stop computation of NE.
  Int64 NE_nz_limit = c.symb_AS.nz() * kSystemSymbNzMult;
  if (c.failure_AS || NE_nz_limit > kHighsIInf) NE_nz_limit = kHighsIInf;
  kkt_.NE_nz_limit.store(NE_nz_limit, std::memory_order_relaxed);
  c.AS_done.store(true, std::memory_order_release);
  c.notify();
}

void FactorHighsSolver::claimAndRunAS(NlaChoice& c) {
  // AS analyse runs on whichever thread claims it first. The scheduler does
  // not guarantee that a spawned task is ever stolen (a worker going to
  // sleep can miss the wake-up); only the owner's taskWait runs it for
  // sure. So the waits below must not spin on a task nobody has started:
  // if no worker has claimed AS analyse by then, this thread runs it.
  if (c.AS_claimed.exchange(true, std::memory_order_acq_rel)) return;
  c.notify();
  runAnalyseAS(c);
}

// NE analysed in parallel with AS but with too many nonzeros compared to the
// final AS factor is discarded, exactly as if it had been interrupted, so that
// the outcome is the same as running them in sequence.
static void discardInterruptedNE(NlaChoice& c, const KktMatrix& kkt,
                                 const Logger& logger) {
  if (c.NE_analysed && !c.failure_NE &&
      kkt.ptrNE.back() >= kkt.NE_nz_limit.load(std::memory_order_relaxed)) {
    logger.printInfo("NE interrupted\n");
    c.failure_NE = true;
  }
}

void FactorHighsSolver::checkMemory() const {
  // storage() is the serial factorisation only, so allow a margin over it
  const double margin = options_.getParallel(ParallelTechnique::kTree)
                            ? kMemoryMarginParallelTree
                            : kMemoryMarginSerial;
  const double required = margin * kkt_.S.storage();
  if (required < kMemoryCheckMinBytes && !availableMemoryBytesSetForTesting())
    return;
  const double available = availableMemoryBytes();
  if (available < 0 || required <= available) return;
  const double bytes_per_GB = 1024.0 * 1024.0 * 1024.0;
  logger_.printw("HiPO requires %.1f GB but %.1f GB is available\n",
                 required / bytes_per_GB, available / bytes_per_GB);
  // Allocation can succeed and the process still be killed when the memory is
  // used, so stop now. The caller handles this like any failed allocation
  if (options_.stop_if_no_memory) throw HighsPredictedOutOfMemory();
}

Int FactorHighsSolver::chooseNla() {
  choice_.reset(new NlaChoice);
  NlaChoice& c = *choice_;

  c.NE_possible = !model_.nonSeparableQp();

  const bool expect_AS_much_cheaper =
      model_.nzNElb() > model_.nzAS() * kSkipNENzBoundsRatio;
  const bool expect_NE_much_cheaper =
      model_.nzAS() > model_.nzNEub() * kSkipSystemNzBoundsRatio;

  c.skip_AS = c.NE_possible && expect_NE_much_cheaper;
  c.skip_NE = expect_AS_much_cheaper;

  // In parallel, run AS analyse and build NE structure. NE analyse is started
  // speculatively, without waiting for AS analyse to finish, as soon as the
  // first AS ordering has been analysed, if the NE matrix does not have too many
  // nz compared to that AS factor (this avoids wasting work when NE is
  // interrupted later).
  //
  // Speculative start: if AS analyse succeeds while NE analyse is still
  // running, the IPM starts on AS and NE analyse goes on in the background.
  // The choice is made later (resolveNla) with the same rule; if it picks NE,
  // the solve restarts from scratch on NE and the iterations on AS are
  // discarded, so that the outcome is the same as waiting for NE analyse.
  if (options_.getParallel(ParallelTechnique::kAnalyse)) {
    AS_first_nz_.store(-1, std::memory_order_relaxed);
    // Speculative ordering start: AS only (NE not possible or skipped,
    // so it never stacks with the speculative start on AS above), ordering
    // choice among several, more than one thread.
    c.spec_ordering_enabled = (!c.NE_possible || c.skip_NE) && !c.skip_AS &&
                              options_.ordering == kHighsChooseString &&
                              highs::parallel::num_threads() > 1;
    c.tg.reset(new highs::parallel::TaskGroup);
    c.tg->spawn([this, &c]() { claimAndRunAS(c); });
    runStructureNE(c);
    if (c.spec_ordering_enabled && c.failure_NE) {
      // AS analyse must run on a worker for this thread to return early; if
      // no worker claims it within a second, run it here (no overlap).
      {
        std::unique_lock<std::mutex> lk(c.mtx);
        c.cv.wait_for(lk, std::chrono::seconds(1), [&c]() {
          return c.AS_claimed.load(std::memory_order_acquire);
        });
      }
      claimAndRunAS(c);
      {
        std::unique_lock<std::mutex> lk(c.mtx);
        c.cv.wait(lk, [&c]() {
          return c.AS_done.load(std::memory_order_acquire) ||
                 c.spec_ready.load(std::memory_order_acquire);
        });
      }
      if (!c.AS_done.load(std::memory_order_acquire)) {
        c.spec_ordering = true;
        c.pending = true;
        kkt_.S = std::move(c.symb_spec);
        ordering_AS_ = c.ordering_spec;
        options_.nla = kHipoAugmentedString;
        logger_.printInfo(
            "Starting on AS %s while the other orderings run\n",
            c.ordering_spec.c_str());
        return kOk;
      }
    }
    bool NE_spawned = false;
    // NE can never be interrupted when it has fewer nonzeros than
    // kSystemSymbNzMult x nzAS: every AS factor holds at least the lower
    // triangle of the AS matrix, nzAS() entries. Then start NE analyse at
    // once, without waiting for the first AS factor.
    if (!c.failure_NE && highs::parallel::num_threads() > 1 &&
        static_cast<double>(kkt_.ptrNE.back()) <
            static_cast<double>(model_.nzAS()) * kSystemSymbNzMult) {
      c.tg->spawn([this, &c]() {
        runAnalyseNE(c);
        c.NE_done.store(true, std::memory_order_release);
      });
      NE_spawned = true;
      claimAndRunAS(c);
    }
    if (!c.failure_NE && !NE_spawned) {
      claimAndRunAS(c);
      Int64 hint = -1;
      while (!c.AS_done.load(std::memory_order_acquire) &&
             (hint = AS_first_nz_.load(std::memory_order_acquire)) < 0)
        std::this_thread::yield();
      if (hint < 0) hint = AS_first_nz_.load(std::memory_order_acquire);
      bool spawn_NE = hint >= 0 && static_cast<double>(kkt_.ptrNE.back()) <
                                       hint * kSystemSymbNzMult;
      if (!spawn_NE) {
        // Not started early: once AS analyse is done, start NE analyse in
        // the background unless it would be interrupted at once.
        while (!c.AS_done.load(std::memory_order_acquire))
          std::this_thread::yield();
        spawn_NE = !c.failure_AS &&
                   kkt_.ptrNE.back() <
                       kkt_.NE_nz_limit.load(std::memory_order_relaxed);
      }
      if (spawn_NE) {
        c.tg->spawn([this, &c]() {
          runAnalyseNE(c);
          c.NE_done.store(true, std::memory_order_release);
        });
        NE_spawned = true;
      }
    }

    // With a single thread, NE analyse would only run when the choice is made.
    if (NE_spawned && highs::parallel::num_threads() > 1) {
      // AS analyse was claimed above, by this thread or by a worker
      while (!c.AS_done.load(std::memory_order_acquire))
        std::this_thread::yield();
      // Memory guard (see kNlaSpeculativeNzRatio): NE small compared with the
      // AS factor means that NE analyse would add its memory on top of the
      // IPM's peak.
      const double nz_ratio = static_cast<double>(kkt_.ptrNE.back()) /
                              std::max<double>(1.0, c.symb_AS.nz());
      if (!c.failure_AS && nz_ratio < kNlaSpeculativeNzRatio)
        logger_.printInfo(
            "No speculative start: NE nz / AS factor nz %.2f < %.2f\n",
            nz_ratio, kNlaSpeculativeNzRatio);
      if (!c.failure_AS && nz_ratio >= kNlaSpeculativeNzRatio &&
          !c.NE_done.load(std::memory_order_acquire)) {
        c.pending = true;
        kkt_.S = std::move(c.symb_AS);
        kkt_.hide_NE = true;
        options_.nla = kHipoAugmentedString;
        logger_.printInfo(
            "Starting on AS while NE analyse runs (NE nz / AS factor nz "
            "%.2f)\n",
            nz_ratio);
        return kOk;
      }
    }

    c.tg->taskWait();
    discardInterruptedNE(c, kkt_, logger_);
    if (c.spec_ordering_enabled) {
      ordering_AS_ = c.ordering_AS_final;
      // AS analyse finished before the speculative start: the chosen symbolic
      // may have been moved out for it
      if (c.spec_ready.load(std::memory_order_acquire) &&
          c.ordering_AS_final == c.ordering_spec)
        c.symb_AS = std::move(c.symb_spec);
    }
  } else {
    runAnalyseAS(c);
    runStructureNE(c);
  }

  // if NE was skipped but AS failed, use NE
  if (c.skip_NE && c.failure_AS) {
    c.allow_skip_NE = false;
    runStructureNE(c);
  }

  runAnalyseNE(c);

  // if AS was skipped but NE failed, use AS
  if (c.skip_AS && c.failure_NE) {
    c.allow_skip_AS = false;
    runAnalyseAS(c);
  }

  Int status = decideNla();
  choice_.reset();
  return status;
}

bool FactorHighsSolver::resolveNla() {
  assert(nlaPending());
  NlaChoice& c = *choice_;

  Clock clock;
  c.tg->taskWait();
  const double wait = clock.stop();
  info_.times[kAnalyseTime] += wait;
  discardInterruptedNE(c, kkt_, logger_);

  // AS was analysed successfully, so the fallbacks of chooseNla do not apply
  kkt_.hide_NE = false;
  decideNla();

  if (c.spec_ordering) {
    logger_.printInfo(
        "Speculative ordering: started on %s, chosen %s, wait at resolve %.2f "
        "s\n",
        c.ordering_spec.c_str(), c.ordering_AS_final.c_str(), wait);
    // The factor depends only on the symbolic: on the chosen ordering, the
    // iterates are those of a solve that waited for the choice. Otherwise
    // start again from scratch on the chosen symbolic (in c.symb_AS).
    if (c.ordering_AS_final != c.ordering_spec &&
        options_.nla == kHipoAugmentedString) {
      logger_.printInfo("Ordering %s preferred: restarting on it\n",
                        c.ordering_AS_final.c_str());
      c.restart_ordering = true;
      return true;
    }
  }

  if (c.restart_NE) {
    logger_.printInfo("NE preferred: restarting on NE\n");
    c.ordering_NE = ordering_NE_;
    return true;
  }

  choice_.reset();
  return false;
}

Int FactorHighsSolver::decideNla() {
  NlaChoice& c = *choice_;
  const bool NE_possible = c.NE_possible;
  const bool skip_NE = c.skip_NE;
  const bool skip_AS = c.skip_AS;
  const bool failure_NE = c.failure_NE;
  const bool failure_AS = c.failure_AS;
  const bool overflow_NE = c.overflow_NE;
  const bool overflow_AS = c.overflow_AS;
  Symbolic& symb_NE = c.symb_NE;
  // after a speculative start, the AS factor is the one in use
  Symbolic& symb_AS = c.pending ? kkt_.S : c.symb_AS;
  Int status = kOk;

  std::stringstream log_stream;

  if (failure_NE && !failure_AS) {
    options_.nla = kHipoAugmentedString;
    if (skip_NE && c.allow_skip_NE)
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

    printAnalyseFailure("Both NE and AS failed analyse phase\n");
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
      if (!c.pending) kkt_.S = std::move(symb_AS);
      kkt_.freeNEmemory();
    } else if (c.pending) {
      // the solve restarts on NE (Solver::restartFresh)
      c.restart_NE = true;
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
                                      const std::string& nla,
                                      const std::function<void(Int)>& on_done,
                                      const std::function<void(
                                          const std::string&, Symbolic&)>&
                                          on_first) {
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
  // rows AMD ordered last under the lower dense threshold (0: AMD's own)
  Int amd_low_rows = 0;
  // AMD with its own dense threshold, and its symbolic factorisation
  std::vector<Int> perm_amd_def;
  Symbolic symb_amd_def = S;
  bool amd_def_failed = false;
  auto run_amd_default = [&]() {
    perm_amd_def.resize(n);
    amd_def_failed =
        FH_.reorderAmd(n, rows.size(), full_rows.data(), full_ptr.data(),
                       perm_amd_def.data(), true) ||
        FH_.analyse(symb_amd_def, ptr.size() - 1, rows.size(), rows.data(),
                    ptr.data(), signs.data(), perm_amd_def.data());
  };

  // time since the start of chooseOrdering, for the log
  Clock choose_clock;

  // Pruning (M6): the symbolic of an ordering stops as soon as its flops
  // lower bound (column counts, Analyse::run) shows that finish() cannot choose
  // it, so its analyse memory and thread are released early. ref_flops holds
  // the flops of finished standard orderings, which finish() never drops: an
  // ordering above kOrderingFlopsThresh x one of them is outside the tie band
  // and not the best, and a border ordering is not clearly cheaper. Screened
  // AMD must also be above kAmdRecheckRatio x, so that finish() would not run
  // it again. The choice is the one made with every symbolic complete.
  std::vector<double> ref_flops(k, kHighsInf), flops_lb(k, 0.0);
  std::vector<HighsBool> pruned(k, false);
  std::mutex prune_mutex;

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
        // Lower dense threshold (kAmdDenseAlpha) only if some row has a
        // degree between it and AMD's own; otherwise both give the same
        // ordering. AMD decides dense rows on their initial degree.
        double dense_alpha = 10.0;
        const double sqrt_n =
            std::sqrt(static_cast<double>(std::max<Int>(n, 1)));
        const double alpha_low = std::min(
            10.0, std::max(kAmdDenseAlpha, kAmdDenseMinDegree / sqrt_n));
        const double thresh_low = std::max(16.0, alpha_low * sqrt_n);
        const double thresh_def = std::max(16.0, 10.0 * sqrt_n);
        // Rows in the band are rescanned when a neighbour pivots: about
        // degree^2 work each. Screen only when that work is large enough for
        // AMD to run for minutes (kAmdScreenWork); otherwise AMD with its own
        // threshold, as without the screen.
        Int band = 0;
        double work = 0.0;
        for (Int j = 0; j < n; ++j) {
          const double d = full_ptr[j + 1] - full_ptr[j];
          if (d > thresh_low && d <= thresh_def) {
            ++band;
            work += d * d;
          }
        }
        const bool screen = band > 0 && work >= kAmdScreenWork;
        if (band > 0)
          logger_.printInfo(
              "AMD for %s: %d near-dense rows, rescan work %.2e: %s\n",
              nla.c_str(), (int)band, work,
              screen ? "screen with the lower dense threshold"
                     : "AMD's own dense threshold");
        if (screen) {
          dense_alpha = alpha_low;
          amd_low_rows = band;
        }
        Int status =
            FH_.reorderAmd(n, rows.size(), full_rows.data(), full_ptr.data(),
                           permutations[i].data(), true, dense_alpha);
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

    const bool screened_amd =
        orderings_to_try[i] == kHipoAmdString && amd_low_rows > 0;
    const double cut_ratio = screened_amd
                                 ? std::max(kOrderingFlopsThresh,
                                            kAmdRecheckRatio)
                                 : kOrderingFlopsThresh;
    auto flops_cut = [&, i, cut_ratio]() {
      std::lock_guard<std::mutex> lk(prune_mutex);
      double ref = kHighsInf;
      for (Int j = 0; j < k; ++j)
        if (j != i) ref = std::min(ref, ref_flops[j]);
      // margin against rounding in the sums of squares
      return ref < kHighsInf ? cut_ratio * ref * (1.0 + 1e-9) : kHighsInf;
    };
    const Int symb_status =
        FH_.analyse(symbolics[i], ptr.size() - 1, rows.size(), rows.data(),
                    ptr.data(), signs.data(), permutations[i].data(),
                    flops_cut, &flops_lb[i]);
    pruned[i] = symb_status == kRetPruned;
    failure[i] = symb_status != kRetOk;
    if (!failure[i] && !screened_amd &&
        orderings_to_try[i] != kMetisBorderString) {
      std::lock_guard<std::mutex> lk(prune_mutex);
      ref_flops[i] = symbolics[i].flops();
    }
    if (pruned[i])
      logger_.printInfo(
          "Symbolic %s for %s stopped: flops lower bound %.2e, %.2f x the "
          "best finished ordering\n",
          orderings_to_try[i].c_str(), nla.c_str(), flops_lb[i],
          flops_lb[i] / (flops_cut() / cut_ratio / (1.0 + 1e-9)));

    // Let chooseNla know the size of the first AS factor available.
    if (nla == "AS" && !failure[i]) {
      Int64 expected = -1;
      AS_first_nz_.compare_exchange_strong(expected, symbolics[i].nz(),
                                           std::memory_order_acq_rel);
    }

    if (failure[i] && !pruned[i] && logger_.debug(2)) {
      logger_.print("Failed symbolic:");
      symbolics[i].print(logger_, true);
    }
  };

  const bool parallel_ordering =
      nla == "NE" ? options_.getParallel(ParallelTechnique::kOrderNE)
                  : options_.getParallel(ParallelTechnique::kOrderAS);

  // The ordering finished last makes the choice, so that S is final (and
  // on_done is called) as soon as all orderings are done, even if the thread
  // that started them is still busy with other work while it waits.
  std::atomic<Int> remaining{k};
  Int result = kErrorAnalyse;
  auto finish = [&]() {
    // AMD ran with the lower dense threshold: if it may compete (its flops
    // within kAmdRecheckRatio of the best other ordering), run it again with
    // AMD's own threshold, so that the factor that can be chosen is the
    // default AMD one (see kAmdRecheckRatio).
    if (amd_low_rows > 0) {
      Int ia = -1;
      for (Int i = 0; i < k; ++i)
        if (orderings_to_try[i] == kHipoAmdString) ia = i;
      // a pruned AMD is above kAmdRecheckRatio x the best other (see above)
      if (ia >= 0 && !pruned[ia]) {
        double best_other = kHighsInf;
        for (Int j = 0; j < k; ++j) {
          if (j != ia && !failure[j])
            best_other = std::min(best_other, symbolics[j].flops());
        }
        const bool recheck =
            failure[ia] || best_other == kHighsInf ||
            symbolics[ia].flops() <= kAmdRecheckRatio * best_other;
        logger_.printInfo(
            "AMD for %s with %d near-dense rows ordered last: %.2e flops, "
            "best other %.2e: %s\n",
            nla.c_str(), (int)amd_low_rows,
            failure[ia] ? 0.0 : symbolics[ia].flops(), best_other,
            recheck ? "rerun with AMD's own dense threshold" : "kept");
        if (recheck) {
          run_amd_default();
          permutations[ia] = std::move(perm_amd_def);
          symbolics[ia] = std::move(symb_amd_def);
          failure[ia] = amd_def_failed;
        }
      }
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
              "%20s for %s: %.2e %.2f critops %.2e nz %.3e\n",
              orderings_to_try[i].c_str(), nla.c_str(), symbolics[i].flops(),
              static_cast<double>(symbolics[i].size()) / symbolics[i].sn(),
              symbolics[i].critops(), (double)symbolics[i].nz());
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

    result = num_success > 0 ? kOk : kErrorAnalyse;
    if (on_done) on_done(result);
  };
  // Speculative start (on_first): once, as soon as an ordering has finished
  // while others still run, the ordering that finish() would choose among the
  // finished ones, if it may still be chosen: the same rules on the finished
  // orderings only (border ordering clearly cheaper than the others and not
  // up-looking; flops tie band, then largest supernodes). AMD is not a
  // candidate (see below), nor is a factor the up-looking factorisation would
  // take (the choice is made before it starts anyway).
  std::vector<HighsBool> ordering_done(k, false);
  bool first_fired = false;
  std::mutex first_mutex;
  auto provisional_choice = [&]() -> Int {
    const bool multifrontal_forced =
        options_.factor == kHipoFactorMultifrontal;
    const bool uplooking_forced = options_.factor == kHipoFactorUplooking;
    auto uplooking = [&](Int i) {
      return !multifrontal_forced &&
             (uplooking_forced ||
              upLookingPreferred(symbolics[i].flops(),
                                 (double)symbolics[i].nz(),
                                 symbolics[i].spops(), (double)n));
    };
    std::vector<HighsBool> ok(k, false);
    for (Int i = 0; i < k; ++i) ok[i] = ordering_done[i] && !failure[i];
    for (Int i = 0; i < k; ++i) {
      if (!ok[i] || orderings_to_try[i] != kMetisBorderString) continue;
      double best_other = kHighsInf;
      bool others_known = true;
      for (Int j = 0; j < k; ++j) {
        if (j != i && ok[j])
          best_other = std::min(best_other, symbolics[j].flops());
        // usually close to plain METIS, which finishes at about the same time
        if (j != i && !ordering_done[j] &&
            orderings_to_try[j] != kHipoAmdString)
          others_known = false;
      }
      if (!others_known || uplooking(i) ||
          (best_other < kHighsInf &&
                           kOrderingFlopsThresh * symbolics[i].flops() >=
                               best_other))
        ok[i] = false;
    }
    double best_flops = kHighsInf;
    for (Int i = 0; i < k; ++i)
      if (ok[i]) best_flops = std::min(best_flops, symbolics[i].flops());
    double best_sn_size = 0.0;
    Int chosen = -1;
    for (Int i = 0; i < k; ++i) {
      if (!ok[i] || symbolics[i].flops() > kOrderingFlopsThresh * best_flops)
        continue;
      const double sn_avg_size =
          static_cast<double>(symbolics[i].size()) / symbolics[i].sn();
      if (sn_avg_size > best_sn_size) {
        best_sn_size = sn_avg_size;
        chosen = i;
      }
    }
    if (chosen < 0 || uplooking(chosen)) return -1;
    // Not AMD while another ordering runs: AMD is the cheap ordering to
    // compute, so when it finishes first the others usually follow within a
    // short window and, on large models, usually find a much smaller factor
    // (a restart, with the IPM on the larger factor slowing them down). When
    // nested dissection finishes first, AMD is the slow one and the window
    // long.
    if (orderings_to_try[chosen] == kHipoAmdString) return -1;
    return chosen;
  };
  auto run_one = [&](Int i) {
    run_ordering_and_analyse(i);
    if (on_first && n > 0) {
      std::lock_guard<std::mutex> lk(first_mutex);
      ordering_done[i] = true;
      if (!first_fired && remaining.load(std::memory_order_acquire) > 1) {
        const Int w = provisional_choice();
        if (w >= 0) {
          first_fired = true;
          logger_.printInfo("%s for %s ready at %.2f s: speculative start\n",
                            orderings_to_try[w].c_str(), nla.c_str(),
                            choose_clock.stop());
          on_first(orderings_to_try[w], symbolics[w]);
        }
      }
      // While others still run, free the arrays of finished orderings that
      // can no longer be chosen (their statistics stay for the choice): a
      // standard ordering above the flops tie band of another finished one
      // (AMD screened with the lower dense threshold is no reference, as
      // finish() may run it again), or a border ordering not clearly cheaper.
      if (first_fired && remaining.load(std::memory_order_acquire) > 1) {
        auto screened_amd = [&](Int j) {
          return orderings_to_try[j] == kHipoAmdString && amd_low_rows > 0;
        };
        double best_std = kHighsInf;
        for (Int j = 0; j < k; ++j)
          if (ordering_done[j] && !failure[j] && !screened_amd(j) &&
              orderings_to_try[j] != kMetisBorderString)
            best_std = std::min(best_std, symbolics[j].flops());
        for (Int j = 0; j < k; ++j) {
          if (!ordering_done[j] || failure[j] || screened_amd(j)) continue;
          const double fj = symbolics[j].flops();
          const bool lost = orderings_to_try[j] == kMetisBorderString
                                ? kOrderingFlopsThresh * fj >= best_std
                                : fj > kOrderingFlopsThresh * best_std;
          if (lost && symbolics[j].memory() > 0.0) {
            Symbolic released = std::move(symbolics[j]);
            logger_.printInfo("%s for %s cannot be chosen: symbolic freed\n",
                              orderings_to_try[j].c_str(), nla.c_str());
          }
        }
      }
    }
    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) finish();
  };

  if (parallel_ordering && k > 1 && highs::parallel::num_threads() > 1 &&
      static_cast<Int64>(rows.size()) >= kOrderingThreadMinNnz) {
    // orderings 1..k-1 on their own threads, so that none waits for a free
    // worker; nothing in run_one uses the HiGHS scheduler (METIS gets its
    // thread count from setMetisThreads)
    std::vector<std::thread> threads;
    threads.reserve(k - 1);
    for (Int i = 1; i < k; ++i)
      threads.emplace_back([&run_one, i]() { run_one(i); });
    run_one(0);
    for (std::thread& t : threads) t.join();
  } else if (parallel_ordering) {
    highs::parallel::for_each(
        0, k, [&](Int start, Int end) { run_one(start); }, 1);
  } else {
    for (Int i = 0; i < k; ++i) run_one(i);
  }

  return result;
}

Int FactorHighsSolver::setNla() {
  std::stringstream log_stream;

  if (options_.nla == kHipoNormalEqString && model_.nonSeparableQp()) {
    logger_.printw("Normal equations not available for non-separable QP\n");
    options_.nla = kHighsChooseString;
  }

  if (adopted_ && adopted_->keep_analysis) {
    // restart on the same KKT pattern (Solver::restartObjectiveScaled): the
    // structure, the choice and the symbolic of the previous solve stay
    const bool on_AS = adopted_->keep_on_AS;
    if (on_AS) {
      kkt_.S = std::move(adopted_->symb_AS);
      ordering_AS_ = adopted_->ordering_AS_final;
      options_.nla = kHipoAugmentedString;
    } else {
      kkt_.S = std::move(adopted_->symb_NE);
      ordering_NE_ = adopted_->ordering_NE;
      options_.nla = kHipoNormalEqString;
    }
    adopted_.reset();
    log_stream << textline("Newton system:") << (on_AS ? "AS" : "NE")
               << " kept from the previous solve\n";

  } else if (options_.nla == kHipoAugmentedString) {
    Int status = kkt_.buildASstructure();
    if (!status) status = analyseAS(kkt_.S);
    if (status == kErrorOverflow) {
      logger_.printe("AS requested, integer overflow\n");
      return kErrorOverflow;
    } else if (status) {
      printAnalyseFailure("AS requested, failed analyse phase\n");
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
      printAnalyseFailure("NE requested, failed analyse phase\n");
      return kErrorAnalyse;
    }
    log_stream << textline("Newton system:") << "NE requested\n";

  } else if (options_.nla == kHighsChooseString) {
    if (adopted_ && adopted_->restart_ordering) {
      // another AS ordering chosen after a speculative start on AS: already
      // analysed
      kkt_.S = std::move(adopted_->symb_AS);
      ordering_AS_ = adopted_->ordering_AS_final;
      options_.nla = kHipoAugmentedString;
      kkt_.freeNEmemory();
      adopted_.reset();
      log_stream << textline("Newton system:")
                 << "AS preferred (restarted on ordering " << ordering_AS_
                 << ")\n";
    } else if (adopted_) {
      // NE chosen after a speculative start on AS: already analysed
      kkt_.S = std::move(adopted_->symb_NE);
      ordering_NE_ = adopted_->ordering_NE;
      options_.nla = kHipoNormalEqString;
      adopted_.reset();
      log_stream << textline("Newton system:")
                 << "NE preferred (restarted from AS)\n";
    } else if (Int status = chooseNla())
      return status;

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
