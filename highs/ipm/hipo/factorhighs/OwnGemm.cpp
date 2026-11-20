#include "OwnGemm.h"

#if defined(__linux__) && defined(__x86_64__) && \
    (defined(__GNUC__) || defined(__clang__))
#define HIPO_OWN_GEMM_AVAILABLE 1
#endif

#ifdef HIPO_OWN_GEMM_AVAILABLE

#include <immintrin.h>
#include <strings.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "HighsExternalApi.h"

// OpenBLAS entry points, resolved only when OpenBLAS is linked in.
extern "C" {
char* openblas_get_corename(void) __attribute__((weak));
int openblas_get_num_threads(void) __attribute__((weak));
}

namespace hipo {

namespace {

typedef int64_t Off64;

// Range in which the per-entry rule has been checked bit for bit against
// OpenBLAS 0.3.30 Haswell (experiment 1053: 0 / 235.5M entries).
const int kOwnMaxM = 512;
const int kOwnMaxK = 128;
const int kOwnMaxN = 15600;

// Column class of column j of an n-column call, from the driver's 24 / 8 /
// rest column chunks and the kernel's 12 / 8 / 4 / 2 / 1 column blocks:
// 0 = 4-row tiles start with a product (vmulpd), 1 = zero start (4x2 block),
// 2 = 4x1 column with four accumulators.
int colClass(int n, int j) {
  const int s = n % 24;
  if (s == 0) return 0;
  const int r = s % 8;
  if (r == 0) return 0;
  const int c0 = n - r;
  if (j < c0) return 0;
  int off = j - c0;
  if (r & 4) {
    if (off < 4) return 0;
    off -= 4;
  }
  if (r & 2) {
    if (off < 2) return 1;
    off -= 2;
  }
  return 2;
}

#define OG_TARGET __attribute__((target("avx512f,fma")))

// NP panels of 8 rows x NR columns, accumulators in registers; each lane is
// one entry of C with its own sequential sum over l.
template <int NP, int NR>
OG_TARGET inline void micro(int k, const double* Ap, const double* R, int j0,
                            double* C, int ldc, int row0, int rowsValid,
                            const __m512d* sRow, const bool* colMul,
                            double alpha) {
  __m512d acc[NP][NR];
  const double* rc[NR];
  #pragma GCC unroll 8
  for (int j = 0; j < NR; ++j) rc[j] = R + (Off64)k * (j0 + j);
  {
    __m512d a[NP];
    #pragma GCC unroll 8
    for (int q = 0; q < NP; ++q) a[q] = _mm512_load_pd(Ap + (Off64)q * 8 * k);
    #pragma GCC unroll 8
    for (int j = 0; j < NR; ++j) {
      const __m512d b = _mm512_set1_pd(rc[j][0]);
      #pragma GCC unroll 8
      for (int q = 0; q < NP; ++q) {
        // -0 lanes keep the product (mul start), +0 lanes give fma(p,r,+0)
        acc[q][j] = _mm512_add_pd(_mm512_mul_pd(a[q], b),
                                  colMul[j] ? sRow[q] : _mm512_setzero_pd());
      }
    }
  }
  for (int l = 1; l < k; ++l) {
    __m512d a[NP];
    #pragma GCC unroll 8
    for (int q = 0; q < NP; ++q)
      a[q] = _mm512_load_pd(Ap + (Off64)q * 8 * k + (Off64)l * 8);
    #pragma GCC unroll 8
    for (int j = 0; j < NR; ++j) {
      const __m512d b = _mm512_set1_pd(rc[j][l]);
      #pragma GCC unroll 8
      for (int q = 0; q < NP; ++q)
        acc[q][j] = _mm512_fmadd_pd(a[q], b, acc[q][j]);
    }
  }
  const __m512d alphaV = _mm512_set1_pd(alpha);
  #pragma GCC unroll 8
  for (int j = 0; j < NR; ++j) {
    double* c = C + (Off64)ldc * (j0 + j) + row0;
    #pragma GCC unroll 8
    for (int q = 0; q < NP; ++q) {
      const int nv = std::min(8, rowsValid - q * 8);
      if (nv <= 0) break;
      // alpha is -1: alpha * acc is exact, so the result does not depend on
      // whether the compiler fuses the multiply and the add
      if (nv == 8) {
        const __m512d cv = _mm512_loadu_pd(c + q * 8);
        _mm512_storeu_pd(c + q * 8,
                         _mm512_add_pd(_mm512_mul_pd(alphaV, acc[q][j]), cv));
      } else {
        const __mmask8 mk = (__mmask8)((1u << nv) - 1);
        const __m512d cv = _mm512_maskz_loadu_pd(mk, c + q * 8);
        _mm512_mask_storeu_pd(
            c + q * 8, mk, _mm512_add_pd(_mm512_mul_pd(alphaV, acc[q][j]), cv));
      }
    }
  }
}

template <int NP>
OG_TARGET void microNR(int nr, int k, const double* Ap, const double* R,
                       int j0, double* C, int ldc, int row0, int rowsValid,
                       const __m512d* sRow, const bool* colMul, double alpha) {
  switch (nr) {
    case 6:
      micro<NP, 6>(k, Ap, R, j0, C, ldc, row0, rowsValid, sRow, colMul, alpha);
      break;
    case 5:
      micro<NP, 5>(k, Ap, R, j0, C, ldc, row0, rowsValid, sRow, colMul, alpha);
      break;
    case 4:
      micro<NP, 4>(k, Ap, R, j0, C, ldc, row0, rowsValid, sRow, colMul, alpha);
      break;
    case 3:
      micro<NP, 3>(k, Ap, R, j0, C, ldc, row0, rowsValid, sRow, colMul, alpha);
      break;
    case 2:
      micro<NP, 2>(k, Ap, R, j0, C, ldc, row0, rowsValid, sRow, colMul, alpha);
      break;
    default:
      micro<NP, 1>(k, Ap, R, j0, C, ldc, row0, rowsValid, sRow, colMul, alpha);
      break;
  }
}

double* packBuffer(size_t n) {
  static thread_local std::vector<double> buf;
  if (buf.size() < n + 8) buf.resize(n + 8);
  double* p = buf.data();
  while (((uintptr_t)p) & 63) ++p;
  return p;
}

// 8 x 8 transpose: rows r[0..7] (8 consecutive l each) -> out[l] = lanes
// r[0][l] .. r[7][l]. Moves only, so the packed values are bit for bit P's.
OG_TARGET inline void transpose8(const __m512d* r, double* out) {
  const __m512i iA = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
  const __m512i iB = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
  const __m512i iLo = _mm512_set_epi64(11, 10, 9, 8, 3, 2, 1, 0);
  const __m512i iHi = _mm512_set_epi64(15, 14, 13, 12, 7, 6, 5, 4);
  // t: pairs of rows, lanes (r_a[2i], r_b[2i]) / (r_a[2i+1], r_b[2i+1])
  const __m512d t0 = _mm512_unpacklo_pd(r[0], r[1]);
  const __m512d t1 = _mm512_unpackhi_pd(r[0], r[1]);
  const __m512d t2 = _mm512_unpacklo_pd(r[2], r[3]);
  const __m512d t3 = _mm512_unpackhi_pd(r[2], r[3]);
  const __m512d t4 = _mm512_unpacklo_pd(r[4], r[5]);
  const __m512d t5 = _mm512_unpackhi_pd(r[4], r[5]);
  const __m512d t6 = _mm512_unpacklo_pd(r[6], r[7]);
  const __m512d t7 = _mm512_unpackhi_pd(r[6], r[7]);
  // u: rows 0-3 (or 4-7) of steps (0, 4), (2, 6), (1, 5), (3, 7)
  const __m512d u0 = _mm512_permutex2var_pd(t0, iA, t2);
  const __m512d u1 = _mm512_permutex2var_pd(t0, iB, t2);
  const __m512d u2 = _mm512_permutex2var_pd(t1, iA, t3);
  const __m512d u3 = _mm512_permutex2var_pd(t1, iB, t3);
  const __m512d u4 = _mm512_permutex2var_pd(t4, iA, t6);
  const __m512d u5 = _mm512_permutex2var_pd(t4, iB, t6);
  const __m512d u6 = _mm512_permutex2var_pd(t5, iA, t7);
  const __m512d u7 = _mm512_permutex2var_pd(t5, iB, t7);
  _mm512_store_pd(out + 0 * 8, _mm512_permutex2var_pd(u0, iLo, u4));
  _mm512_store_pd(out + 4 * 8, _mm512_permutex2var_pd(u0, iHi, u4));
  _mm512_store_pd(out + 2 * 8, _mm512_permutex2var_pd(u1, iLo, u5));
  _mm512_store_pd(out + 6 * 8, _mm512_permutex2var_pd(u1, iHi, u5));
  _mm512_store_pd(out + 1 * 8, _mm512_permutex2var_pd(u2, iLo, u6));
  _mm512_store_pd(out + 5 * 8, _mm512_permutex2var_pd(u2, iHi, u6));
  _mm512_store_pd(out + 3 * 8, _mm512_permutex2var_pd(u3, iLo, u7));
  _mm512_store_pd(out + 7 * 8, _mm512_permutex2var_pd(u3, iHi, u7));
}

// pack P: panel q, step l, lane -> P[(q*8+lane)*k + l]; rows >= m are 0.
// Ap must be 64-byte aligned and hold ((m + 7) / 8) * 8 * k doubles.
OG_TARGET void packP(int m, int k, const double* P, double* Ap, bool fast) {
  const int np = (m + 7) / 8;
  for (int q = 0; q < np; ++q) {
    double* const panel = Ap + (Off64)q * 8 * k;
    int l0 = 0;
    if (fast && q * 8 + 8 <= m) {
      const double* const src = P + (Off64)k * q * 8;
      for (; l0 + 8 <= k; l0 += 8) {
        __m512d r[8];
        #pragma GCC unroll 8
        for (int lane = 0; lane < 8; ++lane)
          r[lane] = _mm512_loadu_pd(src + (Off64)k * lane + l0);
        transpose8(r, panel + (Off64)l0 * 8);
      }
    }
    for (int lane = 0; lane < 8; ++lane) {
      const int i = q * 8 + lane;
      double* dst = panel + lane;
      if (i < m) {
        const double* src = P + (Off64)k * i;
        for (int l = l0; l < k; ++l) dst[(Off64)l * 8] = src[l];
      } else {
        for (int l = l0; l < k; ++l) dst[(Off64)l * 8] = 0.0;
      }
    }
  }
}

// Apre: P already packed (packP), or null. triOff >= 0: column j is column
// triOff + j of an update with a diagonal square on top; entries (i, j) with
// i > triOff + j are dead and tiles made only of dead entries are skipped
// (the other entries get exactly the same bits). triOff < 0: full update.
OG_TARGET void ownGemm512(int m, int n, int k, double alpha, const double* P,
                          const double* R, double beta, double* C,
                          const double* Apre = nullptr, int triOff = -1,
                          bool fastPack = false) {
  const int ldc = m;
  if (beta == 0.0) {
    for (int j = 0; j < n; ++j)
      std::memset(C + (Off64)ldc * j, 0, sizeof(double) * m);
  }
  const int np = (m + 7) / 8;
  const int m4 = m & ~3;
  const double* Ap = Apre;
  if (!Ap) {
    double* buf = packBuffer((size_t)np * 8 * k);
    packP(m, k, P, buf, fastPack);
    Ap = buf;
  }
  // start-sign lanes per panel: -0 keeps the product (rows of 4-row tiles)
  __m512d sRow[kOwnMaxM / 8];
  for (int q = 0; q < np; ++q) {
    alignas(64) double lanes[8];
    for (int lane = 0; lane < 8; ++lane)
      lanes[lane] = (k >= 8 && q * 8 + lane < m4) ? -0.0 : 0.0;
    sRow[q] = _mm512_load_pd(lanes);
  }
  const bool split = (n & 1) && k >= 8 && m4 > 0;
  const int nMain = split ? n - 1 : n;
  const int NPB = 4, NR = 6, JB = 48;
  const int MB = NPB * 8;
  bool colMul[JB + NR];
  for (int jb0 = 0; jb0 < nMain; jb0 += JB) {
    const int jb1 = std::min(nMain, jb0 + JB);
    for (int j = jb0; j < jb1; ++j)
      colMul[j - jb0] = k >= 8 && colClass(n, j) == 0;
    for (int r0 = 0; r0 < m; r0 += MB) {
      const int rows = std::min(MB, m - r0);
      const int npb = (rows + 7) / 8;
      const double* Ab = Ap + (Off64)(r0 / 8) * 8 * k;
      const __m512d* sb = sRow + r0 / 8;
      for (int j0 = jb0; j0 < jb1; j0 += NR) {
        const int nr = std::min(NR, jb1 - j0);
        const bool* cm = colMul + (j0 - jb0);
        int npt = npb;
        int rowsT = rows;
        if (triOff >= 0) {
          // live rows of the tile: i <= triOff + j0 + nr - 1 (its last col)
          const int live = triOff + j0 + nr - r0;
          if (live <= 0) continue;
          if (live < rows) {
            npt = (live + 7) / 8;
            rowsT = std::min(rows, npt * 8);
          }
        }
        switch (npt) {
          case 4:
            microNR<4>(nr, k, Ab, R, j0, C, ldc, r0, rowsT, sb, cm, alpha);
            break;
          case 3:
            microNR<3>(nr, k, Ab, R, j0, C, ldc, r0, rowsT, sb, cm, alpha);
            break;
          case 2:
            microNR<2>(nr, k, Ab, R, j0, C, ldc, r0, rowsT, sb, cm, alpha);
            break;
          default:
            microNR<1>(nr, k, Ab, R, j0, C, ldc, r0, rowsT, sb, cm, alpha);
            break;
        }
      }
    }
  }
  if (split) {
    // last column, 4x1 tile: four accumulators (l % 4), the k % 8 tail goes
    // into accumulator 0; the result is (a0 + a1) + (a2 + a3)
    const int j = n - 1;
    const double* r = R + (Off64)k * j;
    double* c = C + (Off64)ldc * j;
    const int k8 = k & ~7;
    double save[4];
    for (int i = m4; i < m; ++i) save[i - m4] = c[i];
    const __m512d alphaV = _mm512_set1_pd(alpha);
    for (int q = 0; q < np; ++q) {
      const double* a = Ap + (Off64)q * 8 * k;
      __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
      __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
      for (int l = 0; l < k8; l += 4) {
        s0 = _mm512_fmadd_pd(_mm512_load_pd(a + (Off64)(l + 0) * 8),
                             _mm512_set1_pd(r[l + 0]), s0);
        s1 = _mm512_fmadd_pd(_mm512_load_pd(a + (Off64)(l + 1) * 8),
                             _mm512_set1_pd(r[l + 1]), s1);
        s2 = _mm512_fmadd_pd(_mm512_load_pd(a + (Off64)(l + 2) * 8),
                             _mm512_set1_pd(r[l + 2]), s2);
        s3 = _mm512_fmadd_pd(_mm512_load_pd(a + (Off64)(l + 3) * 8),
                             _mm512_set1_pd(r[l + 3]), s3);
      }
      for (int l = k8; l < k; ++l)
        s0 = _mm512_fmadd_pd(_mm512_load_pd(a + (Off64)l * 8),
                             _mm512_set1_pd(r[l]), s0);
      const __m512d sum =
          _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
      const int nv = std::min(8, m - q * 8);
      const __mmask8 mk = (__mmask8)((1u << nv) - 1);
      const __m512d cv = _mm512_maskz_loadu_pd(mk, c + q * 8);
      _mm512_mask_storeu_pd(c + q * 8, mk,
                            _mm512_add_pd(_mm512_mul_pd(alphaV, sum), cv));
    }
    // tail rows (>= m4) of that column are 2/1-row tiles: sequential sum
    // from +0, recomputed from the saved values
    for (int i = m4; i < m; ++i) {
      const double* p = P + (Off64)k * i;
      double acc = 0.0;
      for (int l = 0; l < k; ++l) acc = std::fma(p[l], r[l], acc);
      c[i] = alpha * acc + save[i - m4];
    }
  }
}

// ---------------------------------------------------------------------------
// dtrsm('L', 'U', 'T', 'U', jb, n, 1, U, jb, B, jb): solve U^T X = B with U
// unit upper (U(l, i) = U[l + jb * i]); column j of B is B[jb * j ..]. The
// order is that of OpenBLAS 0.3.30's generic trsm_kernel_LT on the Haswell
// gemm kernel (single thread, jb <= GEMM_Q): row blocks of 4 (then 2, 1 for
// jb % 4); a block first gets b_i = (-1 * dot) + b_i, the dot over the solved
// rows l < s0 taken by the gemm kernel with the per-entry rule of ownGemm512
// (column class from the driver's 24 / 8 / rest chunks, 4-row tile rows only
// for i < 4 * floor(jb / 4)); then b_i = fma(-b_l, U(l, i), b_i) inside the
// block, l in order.

// dot over l < k for row i of column class cls, per the gemm tile rule
inline double trsmDot(const double* u, const double* b, int k, bool row4,
                      int cls) {
  if (row4 && k >= 8 && cls == 2) {
    const int k8 = k & ~7;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    for (int l = 0; l < k8; l += 4) {
      a0 = std::fma(u[l], b[l], a0);
      a1 = std::fma(u[l + 1], b[l + 1], a1);
      a2 = std::fma(u[l + 2], b[l + 2], a2);
      a3 = std::fma(u[l + 3], b[l + 3], a3);
    }
    for (int l = k8; l < k; ++l) a0 = std::fma(u[l], b[l], a0);
    return (a0 + a1) + (a2 + a3);
  }
  double acc;
  int l0;
  if (row4 && k >= 8 && cls == 0) {
    acc = u[0] * b[0];
    l0 = 1;
  } else {
    acc = 0.0;
    l0 = 0;
  }
  for (int l = l0; l < k; ++l) acc = std::fma(u[l], b[l], acc);
  return acc;
}

// one column of B, any class (reference form)
void trsmColumn(int jb, const double* U, double* b, int cls) {
  const int m4 = jb & ~3;
  int s0 = 0;
  while (s0 < jb) {
    const int bs = s0 < m4 ? 4 : ((jb - s0) & 2 ? 2 : 1);
    if (s0 > 0)
      for (int i = s0; i < s0 + bs; ++i) {
        const double acc = trsmDot(U + (Off64)jb * i, b, s0, i < m4, cls);
        b[i] = -1.0 * acc + b[i];
      }
    for (int l = s0; l < s0 + bs; ++l)
      for (int i = l + 1; i < s0 + bs; ++i)
        b[i] = std::fma(-b[l], U[l + (Off64)jb * i], b[i]);
    s0 += bs;
  }
}

// 8 columns of class 0 at once, one per lane; X is the transposed panel
// (X[l * 8 + lane] = entry l of column lane), 64-byte aligned
OG_TARGET void trsmPanel8(int jb, const double* U, double* X) {
  const int m4 = jb & ~3;
  int s0 = 0;
  while (s0 < jb) {
    const int bs = s0 < m4 ? 4 : ((jb - s0) & 2 ? 2 : 1);
    if (s0 > 0) {
      const bool row4 = s0 < m4;
      const bool mul = row4 && s0 >= 8;
      __m512d acc[4];
      const double* u[4];
      for (int r = 0; r < bs; ++r) u[r] = U + (Off64)jb * (s0 + r);
      int l0 = 0;
      const __m512d x0 = _mm512_load_pd(X);
      if (mul) {
        for (int r = 0; r < bs; ++r)
          acc[r] = _mm512_mul_pd(_mm512_set1_pd(u[r][0]), x0);
        l0 = 1;
      } else {
        for (int r = 0; r < bs; ++r) acc[r] = _mm512_setzero_pd();
      }
      if (bs == 4) {
        for (int l = l0; l < s0; ++l) {
          const __m512d x = _mm512_load_pd(X + (Off64)l * 8);
          acc[0] = _mm512_fmadd_pd(_mm512_set1_pd(u[0][l]), x, acc[0]);
          acc[1] = _mm512_fmadd_pd(_mm512_set1_pd(u[1][l]), x, acc[1]);
          acc[2] = _mm512_fmadd_pd(_mm512_set1_pd(u[2][l]), x, acc[2]);
          acc[3] = _mm512_fmadd_pd(_mm512_set1_pd(u[3][l]), x, acc[3]);
        }
      } else {
        for (int l = l0; l < s0; ++l) {
          const __m512d x = _mm512_load_pd(X + (Off64)l * 8);
          for (int r = 0; r < bs; ++r)
            acc[r] = _mm512_fmadd_pd(_mm512_set1_pd(u[r][l]), x, acc[r]);
        }
      }
      const __m512d m1 = _mm512_set1_pd(-1.0);
      for (int r = 0; r < bs; ++r) {
        double* xi = X + (Off64)(s0 + r) * 8;
        _mm512_store_pd(xi, _mm512_add_pd(_mm512_mul_pd(m1, acc[r]),
                                          _mm512_load_pd(xi)));
      }
    }
    for (int l = s0; l < s0 + bs; ++l) {
      const __m512d xl = _mm512_load_pd(X + (Off64)l * 8);
      for (int i = l + 1; i < s0 + bs; ++i) {
        double* xi = X + (Off64)i * 8;
        _mm512_store_pd(
            xi, _mm512_fnmadd_pd(xl, _mm512_set1_pd(U[l + (Off64)jb * i]),
                                 _mm512_load_pd(xi)));
      }
    }
    s0 += bs;
  }
}

// columns [j, j + 8) of B (ld jb) <-> panel X (transposes; moves only)
OG_TARGET void trsmGather8(int jb, const double* B, double* X) {
  int l0 = 0;
  for (; l0 + 8 <= jb; l0 += 8) {
    __m512d r[8];
    for (int lane = 0; lane < 8; ++lane)
      r[lane] = _mm512_loadu_pd(B + (Off64)jb * lane + l0);
    transpose8(r, X + (Off64)l0 * 8);
  }
  for (int lane = 0; lane < 8; ++lane)
    for (int l = l0; l < jb; ++l) X[(Off64)l * 8 + lane] = B[(Off64)jb * lane + l];
}

OG_TARGET void trsmScatter8(int jb, const double* X, double* B) {
  alignas(64) double t[64];
  int l0 = 0;
  for (; l0 + 8 <= jb; l0 += 8) {
    __m512d r[8];
    for (int q = 0; q < 8; ++q) r[q] = _mm512_load_pd(X + (Off64)(l0 + q) * 8);
    // r[q] holds entry l0 + q of the 8 columns: transposing gives columns
    transpose8(r, t);
    for (int lane = 0; lane < 8; ++lane)
      _mm512_storeu_pd(B + (Off64)jb * lane + l0, _mm512_load_pd(t + lane * 8));
  }
  for (int lane = 0; lane < 8; ++lane)
    for (int l = l0; l < jb; ++l) B[(Off64)jb * lane + l] = X[(Off64)l * 8 + lane];
}

OG_TARGET void ownTrsm512(int jb, int n, const double* U, double* B) {
  static thread_local std::vector<double> xbuf;
  const size_t need = (size_t)jb * 8 + 8;
  if (xbuf.size() < need) xbuf.resize(need);
  double* X = xbuf.data();
  while (((uintptr_t)X) & 63) ++X;
  int j = 0;
  for (; j + 8 <= n; j += 8) {
    // all 8 columns class 0? (classes 1 / 2 only in the last 3 columns)
    if (colClass(n, j + 7) != 0) break;
    double* Bj = B + (Off64)jb * j;
    trsmGather8(jb, Bj, X);
    trsmPanel8(jb, U, X);
    trsmScatter8(jb, X, Bj);
  }
  for (; j < n; ++j) trsmColumn(jb, U, B + (Off64)jb * j, colClass(n, j));
}

// packs P (vectorised) into buf, 64-byte aligned; returns the packed copy
const double* packAligned(int m, int k, const double* P,
                          std::vector<double>& buf) {
  const size_t need = (size_t)((m + 7) / 8) * 8 * k;
  if (buf.size() < need + 8) buf.resize(need + 8);
  double* p = buf.data();
  while (((uintptr_t)p) & 63) ++p;
  packP(m, k, P, p, true);
  return p;
}

// Bitwise check of the replica against the linked BLAS on shapes that cover
// every tile rule (mul start, zero start, 4x1 split column, tail rows,
// k < 8, beta 0 and 1), with signed zeros in the data. A static link does
// not always provide openblas_get_corename, so this decides when the core
// name is unknown. Variant 0 is the M1 kernel; 1 the vectorised pack and a
// prepacked P (all entries compared); 2 the triangle skip (live entries
// i <= off + j compared, for several offsets).
bool selfTest(int variant) {
  static const int kShapes[][4] = {
      {8, 25, 9, 1},     {7, 31, 128, 1},  {12, 47, 16, 0},  {5, 3, 3, 1},
      {128, 49, 128, 1}, {33, 23, 77, 0},  {64, 129, 101, 1}, {3, 13, 8, 1},
      {128, 301, 128, 1}, {96, 130, 64, 0}, {40, 41, 12, 1},  {77, 200, 31, 0}};
  static const int kOffsets[] = {0, 3, 17, 64};
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  auto next = [&state]() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint64_t u = state >> 11;
    const int bucket = (int)(u % 20);
    if (bucket < 4) return 0.0;
    if (bucket == 4) return -0.0;
    return (double)(u >> 5) / (double)(1ULL << 48) * 2.0 - 1.0;
  };
  if (variant == 3) {
    // trsm: jb x n, both signed zeros and the column classes / row blocks
    static const int kTrsm[][2] = {
        {12, 9},   {13, 30}, {16, 41}, {31, 53}, {64, 256}, {77, 25},
        {101, 17}, {128, 300}, {5, 7}, {2, 3},  {3, 1},    {128, 1},
        {11, 24},  {100, 13}, {9, 8},  {127, 47}, {8, 2},   {63, 31}};
    bool ok = true;
    for (const auto& s : kTrsm) {
      const int jb = s[0], n = s[1];
      std::vector<double> U((size_t)jb * jb), B((size_t)jb * n);
      for (double& x : U) x = 0.125 * next();
      for (double& x : B) x = next();
      const std::vector<double> B0 = B;
      std::vector<double> B1 = B;
      HighsExtras::blas::dtrsm(CblasColMajor, CblasLeft, CblasUpper,
                               CblasTrans, CblasUnit, jb, n, 1.0, U.data(), jb,
                               B.data(), jb);
      ownTrsm512(jb, n, U.data(), B1.data());
      std::vector<double> B2 = B0;
      for (int j = 0; j < n; ++j)
        trsmColumn(jb, U.data(), B2.data() + (size_t)jb * j, colClass(n, j));
      long long d1 = 0, d2 = 0;
      for (size_t i = 0; i < B.size(); ++i) {
        d1 += std::memcmp(&B[i], &B1[i], sizeof(double)) != 0;
        d2 += std::memcmp(&B[i], &B2[i], sizeof(double)) != 0;
      }
      if (d1 || d2) ok = false;
    }
    return ok;
  }
  for (const auto& s : kShapes) {
    const int m = s[0], n = s[1], k = s[2];
    const double beta = (double)s[3];
    std::vector<double> P((size_t)m * k), R((size_t)n * k), C((size_t)m * n);
    for (double& x : P) x = next();
    for (double& x : R) x = next();
    for (double& x : C) x = next();
    std::vector<double> C0 = C;
    HighsExtras::blas::dgemm(CblasColMajor, CblasTrans, CblasNoTrans, m, n, k,
                             -1.0, P.data(), k, R.data(), k, beta, C.data(), m);
    if (variant == 0) {
      std::vector<double> C1 = C0;
      ownGemm512(m, n, k, -1.0, P.data(), R.data(), beta, C1.data());
      if (std::memcmp(C.data(), C1.data(), sizeof(double) * C.size()) != 0)
        return false;
    } else if (variant == 1) {
      std::vector<double> C1 = C0, C2 = C0;
      ownGemm512(m, n, k, -1.0, P.data(), R.data(), beta, C1.data(), nullptr,
                 -1, true);
      std::vector<double> buf;
      const double* Ap = packAligned(m, k, P.data(), buf);
      ownGemm512(m, n, k, -1.0, P.data(), R.data(), beta, C2.data(), Ap);
      if (std::memcmp(C.data(), C1.data(), sizeof(double) * C.size()) != 0 ||
          std::memcmp(C.data(), C2.data(), sizeof(double) * C.size()) != 0)
        return false;
    } else {
      for (int off : kOffsets) {
        std::vector<double> C1 = C0;
        ownGemm512(m, n, k, -1.0, P.data(), R.data(), beta, C1.data(), nullptr,
                   off);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m && i <= off + j; ++i)
            if (std::memcmp(&C[(size_t)m * j + i], &C1[(size_t)m * j + i],
                            sizeof(double)) != 0)
              return false;
      }
    }
  }
  return true;
}

struct OwnState {
  bool on = false;
  bool tri = false;
  bool pack = false;
  bool trsm = false;
};

// fallback reasons of inRange
enum { kStOwn, kStN, kStM, kStK, kStAlphaBeta, kStLd, kStThreads };

OwnState initOwnGemm() {
  OwnState s;
  const bool avx512 = __builtin_cpu_supports("avx512f");
  const char* core = openblas_get_corename ? openblas_get_corename() : nullptr;
  // the rule is that of OpenBLAS's Haswell kernel: a known other core is out
  const bool core_ok = !core || strcasecmp(core, "haswell") == 0;
  const int threads =
      openblas_get_num_threads ? openblas_get_num_threads() : -1;
  // bitwise self-tests against the linked BLAS; any failure keeps BLAS
  s.on = avx512 && core_ok && threads <= 1 && selfTest(0);
  s.tri = s.on && selfTest(2);
  s.pack = s.on && selfTest(1);
  s.trsm = s.on && selfTest(3);
  return s;
}

const OwnState& ownState() {
  static const OwnState s = initOwnGemm();
  return s;
}

// range check shared by both entry points
bool inRange(const OwnState& s, Int m, Int n, Int k, double alpha,
             double beta, Int lda, Int ldb, Int ldc) {
  int reason = kStOwn;
  if (alpha != -1.0 || (beta != 0.0 && beta != 1.0))
    reason = kStAlphaBeta;
  else if (m < 1 || n < 1 || k < 1)
    reason = kStAlphaBeta;
  else if (k > kOwnMaxK)
    reason = kStK;
  else if (m > kOwnMaxM)
    reason = kStM;
  else if (n > kOwnMaxN)
    reason = kStN;
  else if (lda != k || ldb != k || ldc != m)
    reason = kStLd;
  // the rule is that of a single-threaded OpenBLAS call
  else if (openblas_get_num_threads && openblas_get_num_threads() != 1)
    reason = kStThreads;
  return reason == kStOwn;
}

}  // namespace

void ownGemmInit() { (void)ownState(); }

bool ownGemmTN(Int m, Int n, Int k, double alpha, const double* A, Int lda,
               const double* B, Int ldb, double beta, double* C, Int ldc) {
  const OwnState& s = ownState();
  if (!s.on) return false;
  if (!inRange(s, m, n, k, alpha, beta, lda, ldb, ldc)) return false;
  ownGemm512((int)m, (int)n, (int)k, alpha, A, B, beta, C);
  return true;
}

bool ownGemmUpdate(Int m, Int n, Int k, const double* P, const double* R,
                   double beta, double* C, Int row0, const double* Ppacked) {
  const OwnState& s = ownState();
  if (!s.on) return false;
  if (!inRange(s, m, n, k, -1.0, beta, k, k, m)) return false;
  // only the columns before m - row0 hold dead entries
  const int triOff = s.tri && row0 >= 0 && row0 < m ? (int)row0 : -1;
  ownGemm512((int)m, (int)n, (int)k, -1.0, P, R, beta, C,
             s.pack ? Ppacked : nullptr, triOff, s.pack);
  return true;
}

const double* ownGemmPrepack(Int m, Int k, const double* P,
                             std::vector<double>& buf) {
  const OwnState& s = ownState();
  if (!s.pack || m < 1 || k < 1 || m > kOwnMaxM || k > kOwnMaxK)
    return nullptr;
  return packAligned((int)m, (int)k, P, buf);
}

bool ownTrsmLUTunit(Int jb, Int n, double alpha, const double* U, Int lda,
                    double* B, Int ldb) {
  const OwnState& s = ownState();
  if (!s.trsm) return false;
  const bool ok = alpha == 1.0 && jb >= 1 && n >= 1 && jb <= kOwnMaxK &&
                  n <= kOwnMaxN && lda == jb && ldb == jb &&
                  !(openblas_get_num_threads && openblas_get_num_threads() != 1);
  if (!ok) return false;
  ownTrsm512((int)jb, (int)n, U, B);
  return true;
}

}  // namespace hipo

#else

namespace hipo {

void ownGemmInit() {}

bool ownGemmTN(Int, Int, Int, double, const double*, Int, const double*, Int,
               double, double*, Int) {
  return false;
}

bool ownGemmUpdate(Int, Int, Int, const double*, const double*, double,
                   double*, Int, const double*) {
  return false;
}

const double* ownGemmPrepack(Int, Int, const double*, std::vector<double>&) {
  return nullptr;
}

bool ownTrsmLUTunit(Int, Int, double, const double*, Int, double*, Int) {
  return false;
}

}  // namespace hipo

#endif
