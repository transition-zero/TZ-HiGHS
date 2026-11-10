#include "HybridSolveHandler.h"

#include <cmath>
#include <cstring>

#include "CallAndTimeBlas.h"
#include "DataCollector.h"
#include "FactorHighsSettings.h"
#include "FormatHandler.h"
#include "Swaps.h"
#include "TinyKernels.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"

// Portable inlining attributes: GCC and Clang spell them __attribute__,
// MSVC __declspec / __forceinline.
#if defined(_MSC_VER)
#define HIPO_NOINLINE __declspec(noinline)
#define HIPO_ALWAYS_INLINE __forceinline
#else
#define HIPO_NOINLINE __attribute__((noinline))
#define HIPO_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

namespace hipo {

// Off-diagonal updates of the small-supernode solves, with explicit fused
// multiply-subtracts. They are separate functions so that, with
// HIPO_FMA_CLONES, std::fma is an instruction instead of a libm call on
// x86-64 (the result of std::fma is exact either way: bit-identical).

// The stored diagonal block of jb columns keeps the first r + 1 entries of
// row r. Copy them into rows of jb entries (ld jb), as dtrsv reads them; the
// entries after the diagonal of each row are not read (unit diagonal, other
// triangle), so they are not written.
static void unpackDiagBlock(const double* packed, Int jb, double* full) {
  for (Int r = 0; r < jb; ++r) {
    std::memcpy(full + (Int64)jb * r, packed, (r + 1) * sizeof(double));
    packed += r + 1;
  }
}

// In these functions L points to row jb of the supernode, the first row
// below the diagonal block (rows of jb entries).

// x[sn_rows[row]] -= L(row, :) * xs, for row in [row_begin, row_end).
HIPO_FMA_CLONES
static void solveForwardRows(Int jb, Int row_begin, Int row_end,
                             const double* L, const double* xs,
                             const Int* sn_rows, double* x) {
  for (Int row = row_begin; row < row_end; ++row) {
    const double* Lrow = L + (Int64)jb * (row - jb);
    double t = x[sn_rows[row]];
    for (Int col = 0; col < jb; ++col) t = std::fma(-Lrow[col], xs[col], t);
    x[sn_rows[row]] = t;
  }
}

// acc -= L(row, :)^T * x[sn_rows[row]], for row from ldSn - 1 down to jb.
HIPO_FMA_CLONES
static void solveBackwardRows(Int jb, Int ldSn, const double* L,
                              const Int* sn_rows, const double* x,
                              double* acc) {
  for (Int row = ldSn - 1; row >= jb; --row) {
    const double* Lrow = L + (Int64)(row - jb) * jb;
    const double xr = x[sn_rows[row]];
    for (Int col = jb - 1; col >= 0; --col)
      acc[col] = std::fma(-Lrow[col], xr, acc[col]);
  }
}

// Kernels for the off-diagonal rows of supernodes with JB <= 7 columns (energy
// LPs: almost all supernodes are this small). With JB known at compile time
// the entries of x of the supernode stay in registers and the inner loops are
// unrolled; every entry receives the same operations in the same order as in
// the generic loops (explicit fused multiply-adds), so results are
// bit-identical. The generic functions above and below dispatch to them.
constexpr Int kMaxSpecialisedSolveCols = 7;

// Product L(row, :) * xs of a deferred row (parallel forward solve), as the
// generic loop in processForwardSn computes it: with clang on arm64 that loop
// is vectorised without contraction from 8 columns, and its scalar remainder,
// which is all of it for fewer than 8 columns, compiles to fused
// multiply-adds. Elsewhere the same loop is called out of line, so that it
// rounds exactly as the generic loop does whatever the compiler contracts.
#if defined(__aarch64__) && defined(__clang__)
#define HIPO_DEFERRED_DOT_FMA 1
#else
#define HIPO_DEFERRED_DOT_FMA 0
HIPO_NOINLINE static double deferredRowDot(Int jb, const double* Lrow,
                                           const double* xs) {
  double v = 0.0;
  for (Int col = 0; col < jb; ++col) v += Lrow[col] * xs[col];
  return v;
}
#endif

template <int JB>
HIPO_ALWAYS_INLINE void forwardRowsJB(const double* L, const double* xs,
                                      const Int* sn_rows, Int ldSn, double* x,
                                      bool defer, Int end_col_in_task,
                                      std::vector<Int>* task_rows,
                                      std::vector<double>* task_vals) {
  double xv[JB];
  for (int col = 0; col < JB; ++col) xv[col] = xs[col];

  for (Int row = JB; row < ldSn; ++row) {
    const Int row_to_write = sn_rows[row];
    const double* Lrow = L + (Int64)JB * (row - JB);
    if (defer && row_to_write >= end_col_in_task) {
#if HIPO_DEFERRED_DOT_FMA
      double v = 0.0;
      for (int col = 0; col < JB; ++col) v = std::fma(Lrow[col], xv[col], v);
#else
      const double v = deferredRowDot(JB, Lrow, xs);
#endif
      task_rows->push_back(row_to_write);
      task_vals->push_back(v);
    } else {
      double t = x[row_to_write];
      for (int col = 0; col < JB; ++col) t = std::fma(-Lrow[col], xv[col], t);
      x[row_to_write] = t;
    }
  }
}

// Forward off-diagonal rows of a supernode with jb <= 7 columns.
HIPO_FMA_CLONES
static void forwardRowsSmall(Int jb, const double* L, const double* xs,
                             const Int* sn_rows, Int ldSn, double* x,
                             bool defer, Int end_col_in_task,
                             std::vector<Int>* task_rows,
                             std::vector<double>* task_vals) {
  switch (jb) {
#define HIPO_FWD_CASE(J)                                              \
  case J:                                                             \
    forwardRowsJB<J>(L, xs, sn_rows, ldSn, x, defer, end_col_in_task, \
                     task_rows, task_vals);                           \
    break;
    HIPO_FWD_CASE(1)
    HIPO_FWD_CASE(2)
    HIPO_FWD_CASE(3)
    HIPO_FWD_CASE(4)
    HIPO_FWD_CASE(5)
    HIPO_FWD_CASE(6)
    HIPO_FWD_CASE(7)
#undef HIPO_FWD_CASE
    default:
      assert(false);
  }
}

// Backward: xs -= L(JB:ldSn, :)^T * x(rows), rows in descending order.
template <int JB>
HIPO_ALWAYS_INLINE void backwardRowsJB(const double* L, double* xs,
                                       const Int* sn_rows, Int ldSn,
                                       const double* x) {
  double acc[JB];
  for (int col = 0; col < JB; ++col) acc[col] = xs[col];

  for (Int row = ldSn - 1; row >= JB; --row) {
    const double* Lrow = L + (Int64)(row - JB) * JB;
    const double xr = x[sn_rows[row]];
    for (int col = JB - 1; col >= 0; --col)
      acc[col] = std::fma(-Lrow[col], xr, acc[col]);
  }

  for (int col = 0; col < JB; ++col) xs[col] = acc[col];
}

// Backward off-diagonal rows of a supernode with jb <= 7 columns.
HIPO_FMA_CLONES
static void backwardRowsSmall(Int jb, const double* L, double* xs,
                              const Int* sn_rows, Int ldSn, const double* x) {
  switch (jb) {
#define HIPO_BWD_CASE(J)                        \
  case J:                                       \
    backwardRowsJB<J>(L, xs, sn_rows, ldSn, x); \
    break;
    HIPO_BWD_CASE(1)
    HIPO_BWD_CASE(2)
    HIPO_BWD_CASE(3)
    HIPO_BWD_CASE(4)
    HIPO_BWD_CASE(5)
    HIPO_BWD_CASE(6)
    HIPO_BWD_CASE(7)
#undef HIPO_BWD_CASE
    default:
      assert(false);
  }
}

HybridSolveHandler::HybridSolveHandler(
    const Symbolic& S, const SnColumns& sn_columns,
    const std::vector<Int>& swaps, const std::vector<char>& any_swap,
    const std::vector<double>& pivot_2x2, DataCollector& data,
    const FHoptions& options)
    : SolveHandler(S, sn_columns, data, options),
      swaps_{swaps},
      any_swaps_{any_swap},
      pivot_2x2_{pivot_2x2} {
  childrenLinkedList(S_.schedule().task_parent, first_child_, next_child_);

  const bool forward_in_parallel =
      options_.parallel_forward && S_.schedule().valid;
  const bool backward_in_parallel =
      options_.parallel_backward && S_.scheduleBackward().valid;
  const bool need_serial_work = !forward_in_parallel || !backward_in_parallel;

  // allocate workspace for gemv
  const Int64 diag_scratch_size = (Int64)options_.nb * options_.nb;
  auto task_workspace = [&](const TreeSchedule& schedule,
                            std::vector<std::vector<double>>& workspace) {
    workspace.resize(schedule.count());
    for (Int task = 0; task < schedule.count(); ++task) {
      Int64 largest_front = 0;
      bool full_blocks = false;
      for (Int sn : schedule.sn_per_task[task]) {
        largest_front = std::max(largest_front, S_.ptr(sn + 1) - S_.ptr(sn));
        full_blocks |= S_.snStart(sn + 1) - S_.snStart(sn) >= options_.nb;
      }
      // the last nb * nb entries hold a diagonal block unpacked for dtrsv
      workspace[task].resize(largest_front +
                             (full_blocks ? diag_scratch_size : 0));
    }
  };
  if (forward_in_parallel)
    task_workspace(S_.schedule(), parallel_gemv_workspace_);
  if (backward_in_parallel) {
    childrenLinkedList(S_.scheduleBackward().task_parent, first_child_bwd_,
                       next_child_bwd_);
    task_workspace(S_.scheduleBackward(), parallel_gemv_workspace_bwd_);
  }
  if (need_serial_work) {
    serial_gemv_workspace_.resize(S_.largestFront() + diag_scratch_size);
  }
}

void HybridSolveHandler::processForwardSn(Int sn, double* x,
                                          std::vector<double>& work, Int task,
                                          Int end_col_in_task) const {
  // Blas calls: dtrsv, dgemv
  // supernode columns in format FH

  HIPO_CLOCK_CREATE;
  const Int nb = options_.nb;

  // if running in parallel, the updates to supernodes that do not belong to
  // this task have to be deferred to avoid data races. Therefore, they are
  // stored in a buffer and applied serially later.
  const bool defer = task >= 0;

  // leading size of supernode
  const Int ldSn = S_.ptr(sn + 1) - S_.ptr(sn);

  // number of columns in the supernode
  const Int sn_size = S_.snStart(sn + 1) - S_.snStart(sn);

  // first colums of the supernode
  const Int sn_start = S_.snStart(sn);

  // index to access S->rows for this supernode
  const Int64 start_row = S_.ptr(sn);

  // number of blocks of columns
  const Int n_blocks = (sn_size - 1) / nb + 1;

  // index to access snColumns[sn]
  Int64 SnCol_ind{};

  if (sn_size < nb) {
    // Fast solve
    // If supernode is small, avoid making BLAS calls
    const Int jb = sn_size;
    const Int x_start = sn_start;

    const Int* current_swaps = nullptr;
    bool any_swaps_in_block = false;

    if (options_.pivoting) {
      HIPO_CLOCK_START(2);
      any_swaps_in_block = any_swaps_[sn_start];
      if (any_swaps_in_block) {
        current_swaps = &swaps_[sn_start];
        // apply swaps to portion of rhs that is affected
        permuteWithSwaps(&x[x_start], current_swaps, jb);
      }
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
    }

    HIPO_CLOCK_START(2);
    // diagonal block: row r keeps its first r + 1 entries
    for (Int row = 0; row < jb; ++row) {
      for (Int col = 0; col < row; ++col) {
        x[x_start + row] -=
            sn_columns_[sn][col + row * (row + 1) / 2] * x[x_start + col];
      }
    }

    // Off-diagonal rows written directly: the update of each entry is
    // accumulated in a register with explicit fused multiply-subtracts, in the
    // same order. This is exactly what the in-place loop compiled to (it could
    // not be vectorised: the row index was an out-of-line call per entry), so
    // results are bit-identical, without the call and the store/reload of x.
    const double* L = sn_columns_[sn] + jb * (jb + 1) / 2;
    const double* xs = &x[x_start];
    const Int* sn_rows = S_.rowsData() + start_row;

    if (jb <= kMaxSpecialisedSolveCols) {
      forwardRowsSmall(jb, L, xs, sn_rows, ldSn, x, defer, end_col_in_task,
                       defer ? &task_rows_[task] : nullptr,
                       defer ? &task_vals_[task] : nullptr);
    } else if (!defer) {
      solveForwardRows(jb, jb, ldSn, L, xs, sn_rows, x);
    } else {
      for (Int row = jb; row < ldSn; ++row) {
        const Int row_to_write = sn_rows[row];
        if (row_to_write >= end_col_in_task) {
          assert(end_col_in_task >= 0);
          task_rows_[task].push_back(row_to_write);
          task_vals_[task].push_back(0.0);
          for (Int col = 0; col < jb; ++col)
            task_vals_[task].back() +=
                L[col + (Int64)jb * (row - jb)] * x[x_start + col];
        } else {
          solveForwardRows(jb, row, row + 1, L, xs, sn_rows, x);
        }
      }
    }
    HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_dense);

    if (any_swaps_in_block && options_.pivoting) {
      HIPO_CLOCK_START(2);
      // apply inverse swaps
      permuteWithSwaps(&x[x_start], current_swaps, jb, true);
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
    }

  } else {
    // diagonal blocks are unpacked into the end of work
    double* diag_block = work.data() + work.size() - (Int64)nb * nb;

    // go through blocks of columns for this supernode
    for (Int j = 0; j < n_blocks; ++j) {
      // number of columns in the block
      const Int jb = std::min(nb, sn_size - nb * j);

      // number of entries in diagonal part (lower triangle)
      const Int diag_entries = jb * (jb + 1) / 2;

      // index to access vector x
      const Int x_start = sn_start + nb * j;

      const Int* current_swaps = nullptr;
      bool any_swaps_in_block = false;

      if (options_.pivoting) {
        HIPO_CLOCK_START(2);
        any_swaps_in_block = any_swaps_[sn_start + j];
        if (any_swaps_in_block) {
          current_swaps = &swaps_[sn_start + nb * j];
          // apply swaps to portion of rhs that is affected
          permuteWithSwaps(&x[x_start], current_swaps, jb);
        }
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
      }

      HIPO_CLOCK_START(2);
      unpackDiagBlock(&sn_columns_[sn][SnCol_ind], jb, diag_block);
      callAndTime_dtrsv('U', 'T', 'U', jb, diag_block, jb, &x[x_start], 1,
                        data_);

      SnCol_ind += diag_entries;

      // temporary space for gemv
      const Int gemv_size = ldSn - nb * j - jb;
      if (gemv_size > 0) {
        callAndTime_dgemv('T', jb, gemv_size, 1.0, &sn_columns_[sn][SnCol_ind],
                          jb, &x[x_start], 1, 0.0, work.data(), 1, data_);

        SnCol_ind += jb * gemv_size;
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_dense);

        HIPO_CLOCK_START(2);
        // scatter solution of gemv
        const Int* gemv_rows = S_.rowsData() + start_row + nb * j + jb;
        for (Int i = 0; i < gemv_size; ++i) {
          const Int row = gemv_rows[i];

          if (defer) {
            assert(end_col_in_task >= 0);
            if (row < end_col_in_task) {
              x[row] -= work[i];
            } else {
              task_rows_[task].push_back(row);
              task_vals_[task].push_back(work[i]);
            }
          } else {
            x[row] -= work[i];
          }
        }
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_sparse);
      }

      if (any_swaps_in_block && options_.pivoting) {
        HIPO_CLOCK_START(2);
        // apply inverse swaps
        permuteWithSwaps(&x[x_start], current_swaps, jb, true);
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
      }
    }
  }
}

void HybridSolveHandler::processForwardTask(Int task, double* x,
                                            bool with_diag) const {
  // wait for children to complete
  highs::parallel::TaskGroup tg;
  Int child = first_child_[task];
  while (child != -1) {
    tg.spawn([=, &x]() { processForwardTask(child, x, with_diag); });
    child = next_child_[child];
  }
  tg.taskWait();

  task_rows_[task].clear();
  task_vals_[task].clear();

  const Int lead_sn = S_.schedule().sn_per_task[task].back();
  Int end_col_in_task = S_.snStart(lead_sn + 1);

  // assembel contributions of children
  child = first_child_[task];
  while (child != -1) {
    for (Int i = 0; i < static_cast<Int>(task_rows_[child].size()); ++i) {
      if (task_rows_[child][i] < end_col_in_task)
        x[task_rows_[child][i]] -= task_vals_[child][i];
      else {
        task_rows_[task].push_back(task_rows_[child][i]);
        task_vals_[task].push_back(task_vals_[child][i]);
      }
    }
    child = next_child_[child];
  }

  for (Int sn : S_.schedule().sn_per_task[task]) {
    processForwardSn(sn, x, parallel_gemv_workspace_[task], task,
                     end_col_in_task);
    if (with_diag) processDiagSn(sn, x);
  }
}

void HybridSolveHandler::forwardSolve(double* x) const {
  forwardSolveImpl(x, false);
}

void HybridSolveHandler::forwardDiagSolve(double* x) const {
  // The entries of x belonging to a supernode are final once its forward step
  // is done (later supernodes only update rows of ancestors), so applying the
  // diagonal solve of the supernode right after its forward step gives the
  // same result as a separate diagonal pass, while its diagonal blocks are
  // still in cache.
  forwardSolveImpl(x, true);
}

void HybridSolveHandler::forwardSolveImpl(double* x, bool with_diag) const {
  if (options_.parallel_forward && S_.schedule().valid) {
    // Hard to parallelise: a sn depends on its children in the tree; multiple
    // children may be writing to the same location in x at the same time.
    // Special care is needed for the writes, involving private buffers.
    task_rows_.resize(S_.schedule().count());
    task_vals_.resize(S_.schedule().count());

    highs::parallel::TaskGroup tg;
    for (Int task = 0; task < S_.schedule().count(); ++task) {
      if (S_.schedule().task_parent[task] == -1) {
        tg.spawn([=, &x]() { processForwardTask(task, x, with_diag); });
      }
    }
    tg.taskWait();

  } else {
    for (Int sn = 0; sn < S_.sn(); ++sn) {
      processForwardSn(sn, x, serial_gemv_workspace_);
      if (with_diag) processDiagSn(sn, x);
    }
  }
}

void HybridSolveHandler::processBackwardSn(Int sn, double* x,
                                           std::vector<double>& work) const {
  // Blas calls: dtrsv, dgemv
  // supernode columns in format FH

  HIPO_CLOCK_CREATE;
  const Int nb = options_.nb;

  // leading size of supernode
  const Int ldSn = S_.ptr(sn + 1) - S_.ptr(sn);

  // number of columns in the supernode
  const Int sn_size = S_.snStart(sn + 1) - S_.snStart(sn);

  // first colums of the supernode
  const Int sn_start = S_.snStart(sn);

  // index to access S->rows for this supernode
  const Int64 start_row = S_.ptr(sn);

  // number of blocks of columns
  const Int n_blocks = (sn_size - 1) / nb + 1;

  // index to access snColumns[sn]
  // initialised with the total number of entries of snColumns[sn]
  Int64 SnCol_ind = sn_columns_.size(sn);

  if (sn_size < nb) {
    // Fast solve
    // If supernode is small, avoid making BLAS calls
    const Int jb = sn_size;
    const Int x_start = sn_start;

    const Int* current_swaps = nullptr;
    bool any_swaps_in_block = false;

    if (options_.pivoting) {
      HIPO_CLOCK_START(2);
      any_swaps_in_block = any_swaps_[sn_start];
      if (any_swaps_in_block) {
        current_swaps = &swaps_[sn_start];
        // apply swaps to portion of rhs that is affected
        permuteWithSwaps(&x[x_start], current_swaps, jb);
      }
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
    }

    HIPO_CLOCK_START(2);
    // Off-diagonal rows: the entries of x for this supernode are accumulated
    // in work with explicit fused multiply-subtracts, each entry receiving
    // the same updates in the same (descending row) order. This is exactly
    // what the in-place loop compiled to (it could not be vectorised: the row
    // index was an out-of-line call per entry), so results are bit-identical.
    // The rows read are never among the columns written.
    const double* L = sn_columns_[sn] + jb * (jb + 1) / 2;
    const Int* sn_rows = S_.rowsData() + start_row;
    if (jb <= kMaxSpecialisedSolveCols) {
      backwardRowsSmall(jb, L, &x[x_start], sn_rows, ldSn, x);
    } else {
      double* acc = work.data();
      for (Int col = 0; col < jb; ++col) acc[col] = x[x_start + col];

      solveBackwardRows(jb, ldSn, L, sn_rows, x, acc);

      for (Int col = 0; col < jb; ++col) x[x_start + col] = acc[col];
    }

    for (Int row = jb - 1; row >= 0; --row) {
      for (Int col = row - 1; col >= 0; --col) {
        x[x_start + col] -=
            sn_columns_[sn][col + row * (row + 1) / 2] * x[x_start + row];
      }
    }
    HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_dense);

    if (any_swaps_in_block && options_.pivoting) {
      HIPO_CLOCK_START(2);
      // apply inverse swaps
      permuteWithSwaps(&x[x_start], current_swaps, jb, true);
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
    }

  } else {
    // diagonal blocks are unpacked into the end of work
    double* diag_block = work.data() + work.size() - (Int64)nb * nb;

    // go through blocks of columns for this supernode in reverse order
    for (Int j = n_blocks - 1; j >= 0; --j) {
      // number of columns in the block
      const Int jb = std::min(nb, sn_size - nb * j);

      // number of entries in diagonal part (lower triangle)
      const Int diag_entries = jb * (jb + 1) / 2;

      // index to access vector x
      const Int x_start = sn_start + nb * j;

      const Int* current_swaps = nullptr;
      bool any_swaps_in_block = false;

      if (options_.pivoting) {
        HIPO_CLOCK_START(2);
        any_swaps_in_block = any_swaps_[sn_start + j];
        if (any_swaps_in_block) {
          current_swaps = &swaps_[sn_start + nb * j];
          // apply swaps to portion of rhs that is affected
          permuteWithSwaps(&x[x_start], current_swaps, jb);
        }
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
      }

      // temporary space for gemv
      const Int gemv_size = ldSn - nb * j - jb;
      if (gemv_size > 0) {
        HIPO_CLOCK_START(2);
        // scatter entries into y
        const Int* gemv_rows = S_.rowsData() + start_row + nb * j + jb;
        for (Int i = 0; i < gemv_size; ++i) work[i] = x[gemv_rows[i]];
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_sparse);

        HIPO_CLOCK_START(2);
        SnCol_ind -= jb * gemv_size;
        callAndTime_dgemv('N', jb, gemv_size, -1.0, &sn_columns_[sn][SnCol_ind],
                          jb, work.data(), 1, 1.0, &x[x_start], 1, data_);
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_dense);
      }

      HIPO_CLOCK_START(2);
      SnCol_ind -= diag_entries;
      unpackDiagBlock(&sn_columns_[sn][SnCol_ind], jb, diag_block);
      callAndTime_dtrsv('U', 'N', 'U', jb, diag_block, jb, &x[x_start], 1,
                        data_);
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_dense);

      if (any_swaps_in_block && options_.pivoting) {
        HIPO_CLOCK_START(2);
        // apply inverse swaps
        permuteWithSwaps(&x[x_start], current_swaps, jb, true);
        HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
      }
    }
  }
}

void HybridSolveHandler::processBackwardTask(Int task, double* x) const {
  const TreeSchedule& schedule = S_.scheduleBackward();
  for (auto rit = schedule.sn_per_task[task].rbegin();
       rit != schedule.sn_per_task[task].rend(); ++rit) {
    const Int sn = *rit;
    processBackwardSn(sn, x, parallel_gemv_workspace_bwd_[task]);
  }

  // wait for children to complete
  highs::parallel::TaskGroup tg;
  Int child = first_child_bwd_[task];
  while (child != -1) {
    tg.spawn([=, &x]() { processBackwardTask(child, x); });
    child = next_child_bwd_[child];
  }
  tg.taskWait();
}

void HybridSolveHandler::backwardSolve(double* x) const {
  if (options_.parallel_backward && S_.scheduleBackward().valid) {
    // Easy to parallelise: a sn depends on its ancestors in the tree; the
    // ancestor is the only sn running in a given branch when it writes the
    // update, so no special care needs to be taken for the writes. Respecting
    // the dependencies of the tree is enough.
    highs::parallel::TaskGroup tg;
    const TreeSchedule& schedule = S_.scheduleBackward();
    for (Int task = 0; task < schedule.count(); ++task) {
      if (schedule.task_parent[task] == -1) {
        tg.spawn([=, &x]() { processBackwardTask(task, x); });
      }
    }
    tg.taskWait();

  } else {
    for (Int sn = S_.sn() - 1; sn >= 0; --sn) {
      processBackwardSn(sn, x, serial_gemv_workspace_);
    }
  }
}

void HybridSolveHandler::processDiagSn(Int sn, double* x) const {
  // supernode columns in format FH

  HIPO_CLOCK_CREATE;
  const Int nb = options_.nb;

  // leading size of supernode
  const Int ldSn = S_.ptr(sn + 1) - S_.ptr(sn);

  // number of columns in the supernode
  const Int sn_size = S_.snStart(sn + 1) - S_.snStart(sn);

  // first colums of the supernode
  const Int sn_start = S_.snStart(sn);

  // number of blocks of columns
  const Int n_blocks = (sn_size - 1) / nb + 1;

  // index to access diagonal part of block
  Int diag_start{};

  // go through blocks of columns for this supernode
  for (Int j = 0; j < n_blocks; ++j) {
    // number of columns in the block
    const Int jb = std::min(nb, sn_size - nb * j);

    const Int* current_swaps = nullptr;
    bool any_swaps_in_block = false;

    if (options_.pivoting) {
      HIPO_CLOCK_START(2);
      any_swaps_in_block = any_swaps_[sn_start + j];
      if (any_swaps_in_block) {
        current_swaps = &swaps_[sn_start + nb * j];
        // apply swaps to portion of rhs that is affected
        permuteWithSwaps(&x[sn_start + nb * j], current_swaps, jb);
      }
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
    }

    HIPO_CLOCK_START(2);

    const double* current_2x2 = &pivot_2x2_[sn_start + nb * j];
    Int step = 1;

    // go through columns of block
    for (Int col = 0; col < jb; col += step) {
      if (current_2x2[col] == 0.0) {
        // 1x1 pivots
        step = 1;
        const double inv_d = sn_columns_[sn][diag_start + col + col * (col + 1) / 2];
        x[sn_start + nb * j + col] *= inv_d;
      } else {
        // 2x2 pivots
        step = 2;

        // inverse of 2x2 pivot
        const double i_d1 = sn_columns_[sn][diag_start + col + col * (col + 1) / 2];
        const double i_d2 =
            sn_columns_[sn][diag_start + col + 1 + (col + 1) * (col + 2) / 2];
        const double i_off = current_2x2[col];

        double x1 = x[sn_start + nb * j + col];
        double x2 = x[sn_start + nb * j + col + 1];

        x[sn_start + nb * j + col] = i_d1 * x1 + i_off * x2;
        x[sn_start + nb * j + col + 1] = i_d2 * x2 + i_off * x1;
      }
    }

    HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_dense);

    if (any_swaps_in_block && options_.pivoting) {
      HIPO_CLOCK_START(2);
      // apply inverse swaps
      permuteWithSwaps(&x[sn_start + nb * j], current_swaps, jb, true);
      HIPO_CLOCK_STOP(2, data_, kTimeSolveSolve_swap);
    }

    // move diag_start forward by number of diagonal entries in block (lower
    // triangle)
    diag_start += jb * (jb + 1) / 2;

    // move diag_start forward by number of sub-diagonal entries in block
    diag_start += (ldSn - nb * j - jb) * jb;
  }
}

void HybridSolveHandler::diagSolve(double* x) const {
  if (options_.parallel_diag) {
    // Embarassingly parallel: each sn reads/writes independent entries in x.
    highs::parallel::for_each(
        0, S_.sn(),
        [&](Int start, Int end) {
          for (Int sn = start; sn < end; ++sn) {
            processDiagSn(sn, x);
          }
        },
        // choose grainsize so that the number of tasks in the for_each loop
        // that execute the function is roughly kParallelDiagTargetNumTasks
        std::ceil((double)S_.size() / kParallelDiagTargetNumTasks));

  } else {
    for (Int sn = 0; sn < S_.sn(); ++sn) {
      processDiagSn(sn, x);
    }
  }
}

void HybridSolveHandler::inertia(Int& pos, Int& neg, Int& zero,
                                 double tol) const {
  pos = 0;
  neg = 0;
  zero = 0;

  const Int nb = options_.nb;

  for (Int sn = 0; sn < S_.sn(); ++sn) {
    // leading size of supernode
    const Int ldSn = S_.ptr(sn + 1) - S_.ptr(sn);

    // number of columns in the supernode
    const Int sn_size = S_.snStart(sn + 1) - S_.snStart(sn);

    // number of blocks of columns
    const Int n_blocks = (sn_size - 1) / nb + 1;

    // index to access diagonal part of block
    Int diag_start{};

    // go through blocks of columns for this supernode
    for (Int j = 0; j < n_blocks; ++j) {
      // number of columns in the block
      const Int jb = std::min(nb, sn_size - nb * j);
      const double* current_2x2 = &pivot_2x2_[S_.snStart(sn) + nb * j];
      Int step = 1;

      // go through columns of block
      for (Int col = 0; col < jb; col += step) {
        if (current_2x2[col] == 0.0) {
          // 1x1 pivots
          step = 1;
          const double inv_d = sn_columns_[sn][diag_start + col + col * (col + 1) / 2];
          const double pivot = 1.0 / inv_d;

          if (pivot > tol)
            ++pos;
          else if (pivot < -tol)
            ++neg;
          else
            ++zero;

        } else {
          // 2x2 pivots
          step = 2;

          // inverse of 2x2 pivot
          const double i_d1 = sn_columns_[sn][diag_start + col + col * (col + 1) / 2];
          const double i_d2 =
              sn_columns_[sn][diag_start + col + 1 + (col + 1) * (col + 2) / 2];
          const double i_off = current_2x2[col];

          // determinant and trace of inverse
          const double i_det = i_d1 * i_d2 - i_off * i_off;
          const double i_trace = i_d1 + i_d2;

          // determinant and trace of 2x2 pivot
          const double det = 1.0 / i_det;
          const double trace = det * i_trace;

          if (std::abs(det) < tol) {
            // det is zero, so at least one pivot is zero
            ++zero;

            if (trace > tol)
              ++pos;
            else if (trace < -tol)
              ++neg;
            else
              ++zero;

          } else if (det > tol) {
            // det is positive, so pivots have same sign
            if (trace > 0)
              pos += 2;
            else
              neg -= 2;
          } else {
            // indefinite 2x2 pivot
            ++pos;
            ++neg;
          }
        }
      }

      // move diag_start forward by number of diagonal entries in block (lower
      // triangle) (lower
    // triangle)
      diag_start += jb * (jb + 1) / 2;

      // move diag_start forward by number of sub-diagonal entries in block
      diag_start += (ldSn - nb * j - jb) * jb;
    }
  }
}

}  // namespace hipo
