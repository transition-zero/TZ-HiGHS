#include "FactorHighs.h"

#include <algorithm>
#include <cstdlib>

#include "Analyse.h"
#include "DataCollector.h"
#include "Factorise.h"
#include "HighsExternalApi.h"
#include "OwnGemm.h"
#include "ReturnValues.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "parallel/HighsParallel.h"

namespace hipo {

FHsolver::~FHsolver() {
  if (logger_) {
    data_.printTimes(*logger_);
    data_.printIter(*logger_);
  }
  if (local_logger_ && logger_) delete logger_;
}

void FHsolver::newIter() { data_.append(); }

void FHsolver::setRegularisation(double reg_p, double reg_d) {
  options_.reg_p = reg_p;
  options_.reg_d = reg_d;
}

Int FHsolver::analyse(Symbolic& S, Int n, Int nz, const Int* rows,
                      const Int* ptr, const Int* signs, const Int* perm,
                      const std::function<double()>& flops_cut,
                      double* flops_lb) {
  // own-gemm switches and self-tests, once, outside the factorisation timing
  ownGemmInit();
  Analyse an_obj(n, nz, rows, ptr, signs, options_, logger_, data_, perm);
  return an_obj.run(S, flops_cut, flops_lb);
}

Int FHsolver::factorise(const Symbolic& S, Int n, Int nz, const Int* rows,
                        const Int* ptr, const double* vals,
                        Int64 pattern_id) {
  Factorise fact_obj(S, n, nz, rows, ptr, vals, options_, logger_, data_,
                     sn_columns_, &serial_stack_, perm_matrix_, pattern_id);
  return fact_obj.run(N_);
}

Int FHsolver::solve(double* x, Int k) const { return N_.solve(x, k); }
Int FHsolver::solvePermuted(double* x) const { return N_.solvePermuted(x); }
Int FHsolver::forwardSolve(double* x, Int k) const {
  return N_.forwardSolve(x, k);
}
Int FHsolver::diagSolve(double* x, Int k) const { return N_.diagSolve(x, k); }
Int FHsolver::backwardSolve(double* x, Int k) const {
  return N_.backwardSolve(x, k);
}

void FHsolver::getRegularisation(double* reg) { N_.getReg(reg); }

void FHsolver::setBlockSize(Int nb) {
  if (nb > 0) options_.nb = nb;
}

void FHsolver::setPivoting(bool pivoting) { options_.pivoting = pivoting; }

void FHsolver::setDropBadPivots(bool drop) { options_.drop_bad_pivots = drop; }

void FHsolver::setRecordTotalReg(bool record_total) {
  options_.record_total_reg = record_total;
}

void FHsolver::setParallel(bool tree, bool node, bool subtrees) {
  options_.parallel_tree = tree;
  options_.parallel_node = node;
  options_.parallel_subtrees = subtrees && !tree;
}

void FHsolver::setParallelSolve(bool forward, bool backward, bool diag) {
  options_.parallel_forward = forward;
  options_.parallel_backward = backward;
  options_.parallel_diag = diag;
}

void FHsolver::setLogger(const Logger* logger, bool use_printf) {
  if (local_logger_ && logger_) delete logger_;
  local_logger_ = false;

  logger_ = logger;
  if (!logger_) {
    logger_ = new Logger(use_printf);
    if (logger_) local_logger_ = true;
  }

#ifdef HIPO_COLLECT_EXPENSIVE_DATA
  if (logger_)
    logger_->printw(
        "Running in debug mode: COLLECTING EXPENSIVE FACTORISATION DATA\n");
#endif
#if HIPO_TIMING_LEVEL > 0
  if (logger_)
    logger_->printw(
        "Running in debug mode: COLLECTING EXPENSIVE TIMING DATA\n");
#endif
}

void FHsolver::setStopCallback(StopCallback should_stop, void* data) {
  options_.should_stop = should_stop;
  options_.stop_data = data;
}

void FHsolver::inertia(Int& pos, Int& neg, Int& zero, double tol) const {
  N_.inertia(pos, neg, zero, tol);
}

void FHsolver::setOneIndexing(bool one_indexing) {
  options_.one_indexing = one_indexing;
}

void FHsolver::iperm(const Symbolic& S, Int* ip) const {
  const std::vector<Int>& iperm = S.iperm();
  const Int offset = options_.one_indexing ? 1 : 0;
  for (Int i = 0; i < static_cast<Int>(iperm.size()); ++i) {
    ip[i] = iperm[i] + offset;
  }
}

static Int getFull(Int n, Int nz, const Int* rows, const Int* ptr,
                   bool one_indexing, std::vector<Int>& full_ptr_v,
                   std::vector<Int>& full_rows_v) {
  std::vector<Int> rows_tmp(nz);
  std::vector<Int> ptr_tmp(n + 1);
  for (Int i = 0; i < nz; ++i) rows_tmp[i] = rows[i];
  for (Int i = 0; i < n + 1; ++i) ptr_tmp[i] = ptr[i];

  if (one_indexing) {
    for (Int& i : rows_tmp) --i;
    for (Int& i : ptr_tmp) --i;
  }

  // metis, amd, rcm require a full copy of the matrix, without diagonal
  // entries
  // nonzero if the full matrix does not fit into Int
  return fullFromLower(n, nz, ptr_tmp.data(), rows_tmp.data(), full_ptr_v,
                       full_rows_v);
}

// Threads for the orderings: setMetisThreads, else the HiGHS scheduler's.
// FHsolver may be used without a running scheduler (on its own, before any
// Highs solve), and then the calling thread has no worker deque: run serial.
Int FHsolver::orderingThreads() const {
  if (metis_threads_ > 0) return metis_threads_;
  if (!HighsTaskExecutor::getThisWorkerDeque()) return 1;
  return highs::parallel::num_threads();
}

Int FHsolver::reorderMetis(Int n, Int nz, const Int* rows, const Int* ptr,
                           Int* perm, bool full_matrix_0, Int seed) const {
  const Int *full_ptr, *full_rows;
  std::vector<Int> full_ptr_v, full_rows_v;
  if (full_matrix_0) {
    full_ptr = ptr;
    full_rows = rows;
  } else {
    if (getFull(n, nz, rows, ptr, options_.one_indexing, full_ptr_v,
                full_rows_v))
      return kRetIntOverflow;
    full_ptr = full_ptr_v.data();
    full_rows = full_rows_v.data();
  }

  idx_t options[METIS_NOPTIONS];
  HighsExtras::metis::set_default_options(options);
  options[METIS_OPTION_SEED] = seed;

  options[METIS_OPTION_DBGLVL] = 0;

  // no2hop improves the quality of ordering in general
  options[METIS_OPTION_NO2HOP] = 1;

  // threads for METIS's RNG-free kernels (dedicated pool inside METIS, not
  // HiGHS tasks); the ordering is identical for any thread count
  options[METIS_OPTION_NTHREADS] = orderingThreads();

  std::vector<Int> iperm(n);

  Int status =
      HighsExtras::metis::nodeND(&n, full_ptr, full_rows, nullptr, options,
                                 perm, iperm.data(), options_.should_stop, options_.stop_data);

  if (options_.one_indexing)
    for (Int i = 0; i < n; ++i) perm[i]++;

  return status != METIS_OK;
}

// At most this many helper threads for AMD's long-list scans: on the dumped
// AS graphs (probe 477) the gain flattens beyond two helpers, as each scan of
// a few thousand entries is split again on every pivot.
static const Int kAmdHelpersMax = 2;

// The helpers start only once AMD has met this many entries in long lists.
// The spinning helpers take cores from the orderings and analyses running
// beside AMD, which costs more than they save unless the long-list scans run
// for seconds (about 1-2 ns per entry, serial). On the analysed graphs the
// whole long-list work is either below 1e9 entries (AMD done in about a
// second) or above 1e10 (AMD the last ordering by seconds), so the gate keeps
// the first kind serial and loses about a sixth of the gain on the second.
static const double kAmdLongWork = 2e9;

Int FHsolver::amdHelpers() const {
  const Int threads =
      metis_threads_ > 0 ? metis_threads_ : highs::parallel::num_threads();
  Int helpers = std::min<Int>(kAmdHelpersMax, threads - 1);
  return std::max<Int>(0, helpers);
}

Int FHsolver::reorderAmd(Int n, Int nz, const Int* rows, const Int* ptr,
                         Int* perm, bool full_matrix_0,
                         double dense_alpha) const {
  const Int *full_ptr, *full_rows;
  std::vector<Int> full_ptr_v, full_rows_v;
  if (full_matrix_0) {
    full_ptr = ptr;
    full_rows = rows;
  } else {
    if (getFull(n, nz, rows, ptr, options_.one_indexing, full_ptr_v,
                full_rows_v))
      return kRetIntOverflow;
    full_ptr = full_ptr_v.data();
    full_rows = full_rows_v.data();
  }

  double control[AMD_CONTROL];
  HighsExtras::amd::set_defaults(control);
  control[AMD_DENSE] = dense_alpha;
  // helper threads (spinning, inside AMD, not HiGHS tasks) for the inner
  // scans of long lists; the permutation is identical for any count
  control[AMD_HELPERS] = static_cast<double>(amdHelpers());
  control[AMD_LONG_WORK] = kAmdLongWork;
  double info[AMD_INFO];

  Int status =
      HighsExtras::amd::order(n, full_ptr, full_rows, perm, control, info,
                              options_.should_stop, options_.stop_data);

  if (status < 0) return status;

  // AMD_OK_BUT_JUMBLED is only a warning: the input had unsorted or duplicate
  // entries, AMD sorted them itself and the permutation is valid.
  if (options_.one_indexing)
    for (Int i = 0; i < n; ++i) perm[i]++;

  return 0;
}

Int FHsolver::reorderRcm(Int n, Int nz, const Int* rows, const Int* ptr,
                         Int* perm, bool full_matrix_0) const {
  const Int *full_ptr, *full_rows;
  std::vector<Int> full_ptr_v, full_rows_v;
  if (full_matrix_0) {
    full_ptr = ptr;
    full_rows = rows;
  } else {
    if (getFull(n, nz, rows, ptr, options_.one_indexing, full_ptr_v,
                full_rows_v))
      return kRetIntOverflow;
    full_ptr = full_ptr_v.data();
    full_rows = full_rows_v.data();
  }

  Int status =
      HighsExtras::rcm::genrcm(n, full_ptr[n], full_ptr, full_rows, perm);

  if (options_.one_indexing)
    for (Int i = 0; i < n; ++i) perm[i]++;

  return status != 0;
}

}  // namespace hipo