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

// The dense partial factorisation of small fronts (at most smallScalarMaxK()
// pivot columns and fewer than smallScalarMaxN() rows) makes no BLAS calls:
// trsm, gemm, ger, swap, scal, axpy and copy run as the scalar loops below,
// which avoids the per-call overhead of the BLAS on these tiny problems.
//
// The loops reproduce, entry by entry, the order of operations of the bundled
// OpenBLAS (0.3.30, Haswell kernels, as run on x86-64) for k <= 7: gemm
// accumulates from +0 with fma over k and stores -acc + c; trsm solves in row
// blocks of 4, 2, 1 (generic trsm_kernel_LT, GEMM_UNROLL_M = 4); ger, scal and
// axpy use one fma per entry. Checked bit-identical there:
// gemm for k <= 7, trsm for k <= 11, ger, scal and axpy for every size. From
// k = 8 the Haswell gemm kernel splits k into four partial sums in one tile
// shape, so a larger maximum k changes the rounding.
// Other BLAS libraries round differently (with Accelerate even k <= 7 does).
//
// On except on Apple (Accelerate, where the tiny kernels are also disabled).
const Int kSmallScalarMaxK = 7;
const Int kSmallScalarMaxN = 64;

inline bool smallFrontScalarEnabled() {
#if defined(__APPLE__)
  return false;
#else
  return true;
#endif
}

inline Int smallScalarMaxK() { return kSmallScalarMaxK; }

inline Int smallScalarMaxN() { return kSmallScalarMaxN; }

// C = beta * C - P^T * R, with P k x m (ld k), R k x n (ld k), C m x n (ld
// ldc), beta 0 or 1: accumulator from +0, fma over k in order, then -acc + c
// (c = +0 for beta 0), as the OpenBLAS Haswell dgemm kernel for k <= 7
// (signed zeros included).
HIPO_FMA_CLONES
static void smallGemmTNminus(Int m, Int n, Int k, const double* P,
                             const double* R, double beta, double* C,
                             Int ldc) {
  for (Int j = 0; j < n; ++j) {
    const double* r = &R[(Int64)k * j];
    double* c = &C[(Int64)ldc * j];
    for (Int i = 0; i < m; ++i) {
      const double* p = &P[(Int64)k * i];
      double acc = 0.0;
      for (Int l = 0; l < k; ++l) acc = std::fma(p[l], r[l], acc);
      const double cc = beta == 0.0 ? 0.0 : c[i];
      c[i] = (-1.0 * acc) + cc;
    }
  }
}

// Solve U^T X = B in place, with U upper triangular with unit diagonal, of
// order jb (ld jb), and B jb x M (ld jb). Rows in blocks of 4, then 2, then 1
// (OpenBLAS generic trsm_kernel_LT, GEMM_UNROLL_M = 4): a block first gets
// -dot + b over the rows already solved (gemm order above), then an fma solve
// inside the block.
HIPO_FMA_CLONES
static void smallTrsmLUTunit(Int jb, Int M, const double* U, double* B) {
  for (Int j = 0; j < M; ++j) {
    double* b = &B[(Int64)jb * j];
    Int s0 = 0;
    while (s0 < jb) {
      // block of rows s0 .. s1-1: 4 rows, then 2, then 1 for the remainder
      const Int s1 = s0 + (jb - s0 >= 4 ? 4 : (jb - s0 >= 2 ? 2 : 1));
      if (s0 > 0) {
        for (Int i = s0; i < s1; ++i) {
          const double* u = &U[(Int64)jb * i];
          double acc = 0.0;
          for (Int l = 0; l < s0; ++l) acc = std::fma(u[l], b[l], acc);
          b[i] = (-1.0 * acc) + b[i];
        }
      }
      for (Int l = s0; l < s1; ++l)
        for (Int i = l + 1; i < s1; ++i)
          b[i] = std::fma(-b[l], U[l + (Int64)jb * i], b[i]);
      s0 = s1;
    }
  }
}

// swap x and y, of length n, with increments incx and incy
static inline void smallSwap(Int n, double* x, Int incx, double* y, Int incy) {
  for (Int i = 0; i < n; ++i) {
    const double t = x[(Int64)incx * i];
    x[(Int64)incx * i] = y[(Int64)incy * i];
    y[(Int64)incy * i] = t;
  }
}

// x = alpha * x, length n, increment incx
static inline void smallScal(Int n, double alpha, double* x, Int incx) {
  for (Int i = 0; i < n; ++i) x[(Int64)incx * i] *= alpha;
}

// y = y + alpha * x, length n
HIPO_FMA_CLONES
static void smallAxpy(Int n, double alpha, const double* x, Int incx,
                      double* y, Int incy) {
  for (Int i = 0; i < n; ++i)
    y[(Int64)incy * i] = std::fma(alpha, x[(Int64)incx * i], y[(Int64)incy * i]);
}

}  // namespace hipo

#endif
