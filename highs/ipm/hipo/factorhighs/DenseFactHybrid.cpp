#include <algorithm>

#include "CallAndTimeBlas.h"
#include "DataCollector.h"
#include "DenseFact.h"
#include "DgemmParallel.h"
#include "ReturnValues.h"
#include "Swaps.h"
#include "TinyKernels.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "parallel/HighsParallel.h"

namespace hipo {

// Factorisation with "hybrid formats".

Int denseFactFH(char format, Int n, Int k, double* A, double* B,
                const Int* pivot_sign, double thresh, double* totalreg,
                Int* swaps, double* pivot_2x2, DataCollector& data,
                const FHoptions& options) {
  // ===========================================================================
  // Partial blocked factorisation
  // Matrix A is in format FH
  // Matrix B is in format FP, if format == 'P'
  //                       FH, if format == 'H'
  // BLAS calls: dcopy, dscal, daxpy, dgemm, dtrsm
  // ===========================================================================

  HIPO_CLOCK_CREATE;

  // check input
  if (n < 0 || k < 0 || !A || (k < n && !B)) return kRetInvalidInput;

  // quick return
  if (n == 0) return kRetOk;

  const Int nb = options.nb;

  // small front: no BLAS calls (default except on Apple, TinyKernels.h)
  const bool scalar = smallFrontScalarEnabled() && k <= smallScalarMaxK() &&
                      n < smallScalarMaxN();

  // number of blocks of columns
  const Int n_blocks = (k - 1) / nb + 1;

  // start of diagonal block j (closed form of getDiagStart, no storage)
  auto diag_start = [n, nb](Int j) -> Int64 {
    return (Int64)nb * ((Int64)j * n - (Int64)nb * j * (j - 1) / 2);
  };

  // size of blocks
  const Int diag_size = nb * nb;
  const Int full_size = nb * nb;

  // Can this call fork (and so, while waiting, run other denseFactFH calls on
  // this thread)? Static upper bounds of the three fork sites below: the row
  // chunks of solve_rows (M >= 2 * kNodeParallelRows), the parallel block
  // updates (jb * M * M >= kNodeParallelMinOps) and dgemmParallel (rows >=
  // kBlockParallelThreshold * nb), with jb <= min(nb, k) and M < n. A call that
  // cannot fork uses thread-local scratch; one that can uses local buffers.
  const Int jb_max = std::min(nb, k);
  const bool may_fork =
      options.parallel_node &&
      (n - jb_max >= 2 * kNodeParallelRows ||
       (double)jb_max * n * n >= kNodeParallelMinOps ||
       (!scalar && n >= kBlockParallelThreshold * nb));

  // buffer for copy of block column
  // Fully written (dcopy) before being read, so it needs no initialisation.
  // Reuse thread-local memory, unless this call may fork, in which case a
  // thread may run other denseFactFH calls while waiting.
  const Int64 T_size = (Int64)n * std::min(nb, k);
  std::vector<double> T_local;
  thread_local std::vector<double> T_tl;
  std::vector<double>& T_vec = may_fork ? T_local : T_tl;
  if ((Int64)T_vec.size() < T_size) T_vec.resize(T_size);
  double* const T = T_vec.data();

  // number of rows/columns in the Schur complement
  const Int ns = n - k;

  // number of blocks in Schur complement
  const Int s_blocks = (ns - 1) / nb + 1;

  // buffer for full-format of block of columns of Schur complement
  // (beta is 0 when it is written, so no initialisation is needed)
  std::vector<double> schur_buf_local;
  thread_local std::vector<double> schur_buf_tl;
  std::vector<double>& schur_buf = may_fork ? schur_buf_local : schur_buf_tl;
  if (format == 'P' && (Int64)schur_buf.size() < (Int64)ns * nb)
    schur_buf.resize((Int64)ns * nb);

  // per block: compressed list of column swaps and per-column scaling of the
  // 1x1 pivots (1.0 on 2x2 columns, solved separately). Both are written
  // before being read. Local if this call may fork, as a waiting thread may
  // run another denseFactFH; thread-local otherwise.
  std::vector<Int> swap_pairs_local;
  std::vector<double> col_scale_local;
  thread_local std::vector<Int> swap_pairs_tl;
  thread_local std::vector<double> col_scale_tl;
  std::vector<Int>& swap_pairs = may_fork ? swap_pairs_local : swap_pairs_tl;
  std::vector<double>& col_scale = may_fork ? col_scale_local : col_scale_tl;
  if ((Int)swap_pairs.size() < 2 * jb_max) swap_pairs.resize(2 * jb_max);
  if ((Int)col_scale.size() < jb_max) col_scale.resize(jb_max);

  // ===========================================================================
  // LOOP OVER BLOCKS
  // ===========================================================================
  for (Int j = 0; j < n_blocks; ++j) {
    // Check every 8 blocks, skipping single-block fronts, to keep it cheap
    if (j % 8 == 1 && options.stopRequested()) return kRetGeneric;

    // j is the index of the block column

    HIPO_CLOCK_START(2);

    // jb is the number of columns
    const Int jb = std::min(nb, k - nb * j);

    // size of current block could be smaller than diag_size and full_size
    const Int this_diag_size = jb * jb;
    const Int this_full_size = nb * jb;

    // diagonal block j
    double* D = &A[diag_start(j)];

    // number of rows left below block j
    const Int M = n - nb * j - jb;

    // block of columns below diagonal block j
    const Int64 R_pos = diag_start(j) + this_diag_size;
    double* R = &A[R_pos];

    // ===========================================================================
    // FACTORISE DIAGONAL BLOCK
    // ===========================================================================
    double max_in_R = -1.0;
    if (jb == 1) {
      for (Int64 i = 0; i < M * jb; ++i)
        max_in_R = std::max(max_in_R, std::abs(R[i]));
    }

    double* regul_current = &totalreg[j * nb];
    // copy of the pivot signs of the block (thread-local scratch: denseFactK
    // spawns no tasks)
    thread_local std::vector<Int> pivot_sign_current;
    pivot_sign_current.assign(&pivot_sign[j * nb], &pivot_sign[j * nb] + jb);
    Int* swaps_current = &swaps[j * nb];
    double* pivot_2x2_current = &pivot_2x2[j * nb];
    Int info = denseFactK('U', jb, D, jb, pivot_sign_current.data(), thresh,
                          regul_current, swaps_current, pivot_2x2_current, data,
                          options, scalar);
    if (info != 0) return info;

    // unswap regularisation, to keep it with original ordering
    if (options.pivoting)
      permuteWithSwaps(regul_current, swaps_current, jb, true);

    // compressed swap list and 1x1 pivot scaling of this block
    Int npairs = 0;
    if (options.pivoting) {
      for (Int i = 0; i < jb; ++i) {
        if (swaps_current[i] != i) {
          swap_pairs[2 * npairs] = i;
          swap_pairs[2 * npairs + 1] = swaps_current[i];
          ++npairs;
        }
      }
    }
    bool has_2x2 = false;
    for (Int col = 0; col < jb;) {
      if (pivot_2x2_current[col] == 0.0) {
        col_scale[col] = D[col + jb * col];
        ++col;
      } else {
        col_scale[col] = 1.0;
        if (col + 1 < jb) col_scale[col + 1] = 1.0;
        has_2x2 = true;
        col += 2;
      }
    }

    // Process rows [r0, r1) of block R: apply the column swaps, solve with D,
    // copy into T and solve with the pivots. Every row of R is processed
    // independently, so the rows can be split among tasks.
    auto solve_rows = [&](Int r0, Int r1) {
      const Int m = r1 - r0;
      double* const Rs = &R[(Int64)r0 * jb];

      // swap columns in R (one row at a time)
      if (options.pivoting) applySwaps(swap_pairs.data(), npairs, m, jb, Rs);

      // solve block R with D (unit diagonal: nothing to do if jb == 1)
      if (jb > 1) {
        if (jb <= kTinyMaxK && M <= kTinyTrsmCols)
          tinyTrsmLUTunit(jb, m, D, Rs);
        else if (scalar)
          smallTrsmLUTunit(jb, m, D, Rs);
        else
          callAndTime_dtrsm('L', 'U', 'T', 'U', jb, m, 1.0, D, jb, Rs, jb,
                            data);
      }

      // make copy of partially solved columns and solve the 1x1 pivots, one
      // row at a time (2x2 columns are scaled by 1.0, i.e. only copied)
      {
        double* const Ts = &T[(Int64)r0 * jb];
        const double* const sc = col_scale.data();
        for (Int i = 0; i < m; ++i) {
          double* const row = &Rs[(Int64)i * jb];
          double* const trow = &Ts[(Int64)i * jb];
          for (Int c = 0; c < jb; ++c) {
            const double v = row[c];
            trow[c] = v;
            row[c] = v * sc[c];
          }
        }
      }
      if (!has_2x2) return;

      // solve block R with 2x2 pivots
      Int step = 1;
      for (Int col = 0; col < jb; col += step) {
        if (pivot_2x2_current[col] == 0.0) {
          step = 1;
        } else {
          // 2x2 pivots
          step = 2;

          // columns affected
          double* c1 = &Rs[col];
          double* c2 = &Rs[col + 1];

          // inverse of 2x2 pivot
          double i_d1 = D[col + jb * col];
          double i_d2 = D[col + 1 + jb * (col + 1)];
          double i_off = pivot_2x2_current[col];

          // copy of original col1 (fully written here; thread-local
          // scratch: only BLAS level 1 calls while it is in use)
          thread_local std::vector<double> c1_temp;
          if ((Int)c1_temp.size() < m) c1_temp.resize(m);
          for (Int i = 0; i < m; ++i) c1_temp[i] = c1[(Int64)i * jb];

          // solve col and col+1
          if (scalar) {
            smallScal(m, i_d1, c1, jb);
            smallAxpy(m, i_off, c2, jb, c1, jb);
            smallScal(m, i_d2, c2, jb);
            smallAxpy(m, i_off, c1_temp.data(), 1, c2, jb);
          } else {
            callAndTime_dscal(m, i_d1, c1, jb, data);
            callAndTime_daxpy(m, i_off, c2, jb, c1, jb, data);
            callAndTime_dscal(m, i_d2, c2, jb, data);
            callAndTime_daxpy(m, i_off, c1_temp.data(), 1, c2, jb, data);
          }
        }
      }
    };

    if (M > 0) {
      // ===========================================================================
      // SOLVE COLUMNS
      // ===========================================================================
      const Int row_chunks = M / kNodeParallelRows;
      if (options.parallel_node && row_chunks > 1) {
        highs::parallel::for_each(
            0, row_chunks,
            [&](Int start, Int end) {
              for (Int c = start; c < end; ++c) {
                const Int r1 =
                    c == row_chunks - 1 ? M : (c + 1) * kNodeParallelRows;
                solve_rows(c * kNodeParallelRows, r1);
              }
            },
            1);
      } else {
        solve_rows(0, M);
      }

      // check entries of L
      /*double max_in_R = -1.0;
      for (Int64 i = 0; i < M * jb; ++i) {
        max_in_R = std::max(max_in_R, std::abs(R[i]));
      }
      if (max_in_R > 1e8) printf("%.1e, %5d %5d\n", max_in_R, jb, M);*/

      // ===========================================================================
      // UPDATE FRONTAL AND SCHUR COMPLEMENT
      // ===========================================================================
      // Each block of columns of the frontal (jj > j) and of the Schur
      // complement (sb) is updated by its own gemm, which reads only T and R
      // and writes a disjoint part of A or B. With node parallelism and enough
      // work, the blocks are updated in parallel; every block still makes
      // exactly the same calls as in serial, so the result is identical.
      const Int n_frontal_upd = n_blocks - j - 1;
      const Int n_schur_upd = k < n ? s_blocks : 0;

      // offset in T and R of the first block of the Schur complement: the
      // frontal blocks jj > j have k - nb * j - jb columns in total.
      const Int64 schur_offset = (Int64)jb * (k - nb * j - jb);

      auto update_frontal = [&](Int jj) {
        // number of columns and rows in block jj
        const Int col_jj = std::min(nb, k - nb * jj);
        const Int row_jj = n - nb * jj;

        // all blocks before jj have nb columns
        const Int64 offset = (Int64)jb * nb * (jj - j - 1);
        const double* P = &T[offset];
        double* Q = &A[diag_start(jj)];
        const double* Rjj = &R[offset];

        // perform gemm (potentially) in parallel
        if (scalar)
          smallGemmTNminus(col_jj, row_jj, jb, P, Rjj, 1.0, Q, col_jj);
        else if (options.parallel_node)
          dgemmParallel(P, Rjj, Q, col_jj, jb, row_jj, nb, 1.0, data);
        else
          callAndTime_dgemmUpd(col_jj, row_jj, jb, P, Rjj, 1.0, Q, 0, nullptr,
                               data);
      };

      // only used with format 'H' (format 'P' shares schur_buf among blocks)
      auto update_schur = [&](Int sb) {
        // number of rows and columns of the block
        const Int nrow = ns - nb * sb;
        const Int ncol = std::min(nb, nrow);

        // all blocks before sb have nb columns
        const Int64 offset = schur_offset + (Int64)jb * nb * sb;
        const Int64 B_offset =
            (Int64)nb * sb * ns - (Int64)nb * nb * sb * (sb - 1) / 2;
        const double* P = &T[offset];
        double* Q = &B[B_offset];
        const double* Rjj = &R[offset];

        if (jb <= kTinyMaxK && (Int64)ncol * nrow <= kTinyGemmEntries)
          tinyGemmTNminus(ncol, nrow, jb, P, Rjj, 1.0, Q, ncol);
        else if (scalar)
          smallGemmTNminus(ncol, nrow, jb, P, Rjj, 1.0, Q, ncol);
        else if (options.parallel_node)
          dgemmParallel(P, Rjj, Q, ncol, jb, nrow, nb, 1.0, data);
        else
          callAndTime_dgemmUpd(ncol, nrow, jb, P, Rjj, 1.0, Q, 0, nullptr,
                               data);
      };

      const Int n_upd = n_frontal_upd + n_schur_upd;
      const bool parallel_blocks =
          options.parallel_node && format == 'H' && n_upd > 1 &&
          (double)jb * M * M >= kNodeParallelMinOps;

      if (parallel_blocks) {
        highs::parallel::for_each(
            0, n_upd,
            [&](Int start, Int end) {
              for (Int b = start; b < end; ++b) {
                if (b < n_frontal_upd)
                  update_frontal(j + 1 + b);
                else
                  update_schur(b - n_frontal_upd);
              }
            },
            1);
        HIPO_CLOCK_STOP(2, data, kTimeDenseFact_main);
      } else {
        for (Int jj = j + 1; jj < n_blocks; ++jj) update_frontal(jj);
        HIPO_CLOCK_STOP(2, data, kTimeDenseFact_main);

        HIPO_CLOCK_START(2);
        if (format == 'H') {
          for (Int sb = 0; sb < n_schur_upd; ++sb) update_schur(sb);
        } else if (k < n) {
          Int64 offset = schur_offset;
          Int64 B_offset{};

          // go through blocks of columns of the Schur complement
          for (Int sb = 0; sb < s_blocks; ++sb) {
            // number of rows of the block
            const Int nrow = ns - nb * sb;

            // number of columns of the block
            const Int ncol = std::min(nb, nrow);

            const double* P = &T[offset];
            double* Q = schur_buf.data();
            const double* Rjj = &R[offset];

            // beta is 0 to avoid initialising schur_buf
            const double beta = 0.0;

            // perform gemm (potentially) in parallel
            if (jb <= kTinyMaxK && (Int64)ncol * nrow <= kTinyGemmEntries)
              tinyGemmTNminus(ncol, nrow, jb, P, Rjj, beta, Q, ncol);
            else if (scalar)
              smallGemmTNminus(ncol, nrow, jb, P, Rjj, beta, Q, ncol);
            else if (options.parallel_node)
              dgemmParallel(P, Rjj, Q, ncol, jb, nrow, nb, beta, data);
            else
              callAndTime_dgemmUpd(ncol, nrow, jb, P, Rjj, beta, Q, 0, nullptr,
                                   data);

            // schur_buf contains Schur complement in hybrid format (with full
            // diagonal blocks). Store it by columns in B (with full diagonal
            // blocks).
            for (Int buf_row = 0; buf_row < nrow; ++buf_row) {
              const Int N = ncol;
              callAndTime_daxpy(N, 1.0, &schur_buf[buf_row * ncol], 1,
                                &B[B_offset + buf_row], nrow, data);
            }

            B_offset += nrow * ncol;
            offset += jb * ncol;
          }
        }
        HIPO_CLOCK_STOP(2, data, kTimeDenseFact_schur);
      }
    }
  }

  return kRetOk;
}

Int denseFactFP2FH(double* A, Int nrow, Int ncol, Int nb, DataCollector& data) {
  // ===========================================================================
  // Packed to Hybrid conversion
  // Matrix A on  input is in format FP
  // Matrix A on output is in format FH
  // BLAS calls: dcopy
  // ===========================================================================

  HIPO_CLOCK_CREATE;

  // Fully written by dcopy before being read: reuse thread-local memory. No
  // nested parallelism here.
  thread_local std::vector<double> buf;
  if ((Int64)buf.size() < (Int64)nrow * nb) buf.resize((Int64)nrow * nb);

  Int64 startAtoBuf = 0;
  Int64 startBuftoA = 0;

  for (Int k = 0; k <= (ncol - 1) / nb; ++k) {
    // Number of columns in the block. Can be smaller than nb for last block.
    const Int block_size = std::min(nb, ncol - k * nb);

    // Number of rows in the block
    const Int row_size = nrow - k * nb;

    const Int64 block_entries = (Int64)row_size * block_size;

    // A block with one column is the same in both formats
    if (block_size == 1) {
      startAtoBuf += block_entries;
      startBuftoA += block_entries;
      continue;
    }

    // Copy block into buf
    std::copy(&A[startAtoBuf], &A[startAtoBuf] + block_entries, buf.data());
    startAtoBuf += block_entries;

    // Copy columns back into A, row by row (plain transpose loop)
    const double* const b = buf.data();
    double* const a = &A[startBuftoA];
    for (Int i = 0; i < row_size; ++i)
      for (Int jcol = 0; jcol < block_size; ++jcol)
        a[(Int64)i * block_size + jcol] = b[i + (Int64)row_size * jcol];
    startBuftoA += block_entries;
  }

  HIPO_CLOCK_STOP(2, data, kTimeDenseFact_convert);

  return kRetOk;
}

}  // namespace hipo
