#ifndef FACTORHIGHS_TINY_KERNELS_H
#define FACTORHIGHS_TINY_KERNELS_H

#include <cmath>

#include "ipm/hipo/auxiliary/IntConfig.h"

// Scalar kernels for the BLAS calls of the dense factorisation on very small
// blocks (supernodes of 1-3 columns), where the cost of a BLAS call is the
// call itself. The arithmetic uses fused multiply-adds in the order of the
// usual optimised BLAS micro-kernels: products accumulated over k with fma,
// then subtracted from the output.
//
// On x86-64 Linux with GCC, an fma clone is selected at load time, so that
// std::fma is a single instruction where the CPU has it (otherwise it is a
// call to the exact libm routine). Not under GCC's ThreadSanitizer: the clones'
// load-time resolvers are instrumented and run before the TSan runtime is
// initialised, so the program crashes while it is being loaded.

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && \
    defined(__linux__) && !defined(__SANITIZE_THREAD__)
#define HIPO_FMA_CLONES __attribute__((target_clones("fma", "default")))
#else
#define HIPO_FMA_CLONES
#endif

namespace hipo {

// The functions are static (one copy per translation unit), since the clones
// are resolved per object file.

// Use the scalar kernels below these sizes. They accumulate in the order of
// OpenBLAS's micro-kernels, so they are bit-identical to the BLAS calls they
// replace only there; with Apple Accelerate they round differently and change
// the iterates, so on Apple they are disabled and the BLAS calls are kept.
// (__APPLE__, not HIPO_USES_APPLE_BLAS: that definition is not set on the
// highs library target, whose unity build compiles these files.)
#if defined(__APPLE__)
const Int kTinyMaxK = 0;           // inner dimension of gemm, order of trsm
const Int64 kTinyGemmEntries = 0;  // m * n of gemm
const Int kTinyTrsmCols = 0;       // right-hand sides of trsm
const Int kTinyGerSize = -1;       // m = n of ger
#else
const Int kTinyMaxK = 3;           // inner dimension of gemm, order of trsm
const Int64 kTinyGemmEntries = 256;  // m * n of gemm
const Int kTinyTrsmCols = 128;     // right-hand sides of trsm
const Int kTinyGerSize = 8;        // m = n of ger
#endif

// C = beta * C - P^T * R, with P k x m (ld k), R k x n (ld k), C m x n (ld
// ldc), beta 0 or 1, k <= kTinyMaxK.
HIPO_FMA_CLONES
static void tinyGemmTNminus(Int m, Int n, Int k, const double* P,
                            const double* R, double beta, double* C,
                            Int ldc) {
  for (Int j = 0; j < n; ++j) {
    const double* r = &R[(Int64)k * j];
    double* c = &C[(Int64)ldc * j];
    for (Int i = 0; i < m; ++i) {
      const double* p = &P[(Int64)k * i];
      double acc = p[0] * r[0];
      for (Int l = 1; l < k; ++l) acc = std::fma(p[l], r[l], acc);
      c[i] = beta == 0.0 ? -acc : c[i] - acc;
    }
  }
}

// Solve U^T X = B in place, with U upper triangular with unit diagonal, of
// order jb <= 3 (ld jb), and B jb x M (ld jb).
HIPO_FMA_CLONES
static void tinyTrsmLUTunit(Int jb, Int M, const double* U, double* B) {
  if (jb == 2) {
    const double u01 = U[2];
    for (Int j = 0; j < M; ++j) {
      double* b = &B[(Int64)2 * j];
      b[1] = std::fma(-u01, b[0], b[1]);
    }
  } else if (jb == 3) {
    const double u01 = U[3];
    const double u02 = U[6];
    const double u12 = U[7];
    for (Int j = 0; j < M; ++j) {
      double* b = &B[(Int64)3 * j];
      const double x0 = b[0];
      const double x1 = std::fma(-u01, x0, b[1]);
      b[1] = x1;
      b[2] = b[2] - std::fma(u12, x1, u02 * x0);
    }
  }
}

// A = A - x * y^T, with x of length m (inc 1), y of length n (inc incy), A
// m x n (ld lda).
HIPO_FMA_CLONES
static void tinyGerMinus(Int m, Int n, const double* x, const double* y,
                         Int incy, double* A, Int lda) {
  for (Int j = 0; j < n; ++j) {
    const double yj = -y[(Int64)incy * j];
    double* a = &A[(Int64)lda * j];
    for (Int i = 0; i < m; ++i) a[i] = std::fma(yj, x[i], a[i]);
  }
}

}  // namespace hipo

#endif
