#ifndef FACTORHIGHS_OWN_GEMM_H
#define FACTORHIGHS_OWN_GEMM_H

#include <vector>

#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

// Reads the switches and runs the self-tests (once per process); called at
// analyse so that the self-tests stay out of the factorisation.
void ownGemmInit();

// Exact-order replacement for dgemm('T','N') of the bundled OpenBLAS 0.3.30
// Haswell kernel (dgemm_kernel_4x8_haswell.S, single BLAS thread), computed
// with 512-bit lanes: every entry keeps the summation order of the Haswell
// path, so the result is bit-identical to cblas_dgemm on that core.
//
// Active on Linux x86-64 with
// avx512f, when the linked OpenBLAS does not report a core other than
// "Haswell", runs with one thread, and a bitwise self-test against the
// linked BLAS passes (run once, by ownGemmInit or at first use). Otherwise
// every call goes to BLAS.
//
// Computes C = alpha * A^T * B + beta * C (A k x m, ld k; B k x n, ld k; C m x
// n, ld m) and returns true when the call is in the replica's proven range
// (alpha -1, beta 0 or 1, 1 <= k <= 128, m <= 512, n <= 15600); otherwise
// it does nothing and returns false, and the caller uses BLAS.
bool ownGemmTN(Int m, Int n, Int k, double alpha, const double* A, Int lda,
               const double* B, Int ldb, double beta, double* C, Int ldc);

// Front update C = -P^T R + beta * C (P k x m, R k x n, ld k; C m x n, ld m),
// where column j of C is column row0 + j of an update whose first m columns
// form a diagonal square stored in its upper triangle. Same bits as ownGemmTN
// on every entry that is computed. Two arms, each behind its own bitwise
// self-test:
// - triangle skip: entries (i, j) with i > row0 + j (the dead lower triangle
//   of the diagonal square, never read) may be skipped;
// - pack once: Ppacked, when not null, is P packed by ownGemmPrepack (one
//   pack for all the row tasks of an update), and the pack is vectorised.
// Returns false (nothing done) when the own kernel does not apply.
bool ownGemmUpdate(Int m, Int n, Int k, const double* P, const double* R,
                   double beta, double* C, Int row0, const double* Ppacked);

// When the pack-once arm is active, packs P (k x m, ld k) for ownGemmUpdate into buf and
// returns the packed copy; otherwise (or out of range) returns null.
const double* ownGemmPrepack(Int m, Int k, const double* P,
                             std::vector<double>& buf);

// Behind its own bitwise self-test: exact-order
// replacement for dtrsm('L', 'U', 'T', 'U', jb, n, alpha, U, lda, B, ldb) of
// the same OpenBLAS path (generic trsm_kernel_LT on the Haswell gemm kernel).
// Returns false (nothing done) out of range: alpha 1, jb <= 128,
// n <= 15600, lda = ldb = jb.
bool ownTrsmLUTunit(Int jb, Int n, double alpha, const double* U, Int lda,
                    double* B, Int ldb);

}  // namespace hipo

#endif
