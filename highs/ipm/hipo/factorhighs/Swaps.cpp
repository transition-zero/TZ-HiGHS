#include "Swaps.h"

#include "CallAndTimeBlas.h"
#include "DataCollector.h"
#include "TinyKernels.h"

namespace hipo {

void permuteWithSwaps(double* x, const Int* swaps, Int n, bool reverse) {
  // Apply swaps to vector x of length n

  if (!reverse) {
    // apply the swaps in forward order
    for (Int i = 0; i < n; ++i) {
      if (swaps[i] != i) std::swap(x[i], x[swaps[i]]);
    }
  } else {
    // apply the swaps in backward order
    for (Int i = n - 1; i >= 0; --i) {
      if (swaps[i] != i) std::swap(x[i], x[swaps[i]]);
    }
  }
}

void swapCols(char uplo, Int n, double* A, Int lda, Int i, Int j, Int* swaps,
              Int* sign, DataCollector& data, bool scalar) {
  // Exchange rows/cols i and j of symmetric matrix A

  // make sure that i < j
  if (i == j) return;
  if (i > j) std::swap(i, j);

  // swap diagonal elements
  std::swap(A[i + i * lda], A[j + j * lda]);

  // swap rest of rows/cols
  if (uplo == 'L') {
    callAndTime_dswap(i, &A[i], lda, &A[j], lda, data);
    callAndTime_dswap(n - j - 1, &A[j + 1 + i * lda], 1, &A[j + 1 + j * lda], 1,
                      data);
    callAndTime_dswap(j - i - 1, &A[i + 1 + i * lda], 1, &A[j + (i + 1) * lda],
                      lda, data);
  } else {
    // plain loops at every size (no BLAS call overhead; same moves)
    smallSwap(i, &A[i * lda], 1, &A[j * lda], 1);
    smallSwap(n - j - 1, &A[i + (j + 1) * lda], lda, &A[j + (j + 1) * lda],
              lda);
    smallSwap(j - i - 1, &A[i + (i + 1) * lda], lda, &A[i + 1 + j * lda], 1);
  }

  // swap pivot sign
  std::swap(sign[i], sign[j]);

  // keep track of order of swaps
  swaps[i] = j;

  data.countSwap();
}

void applySwaps(const Int* pairs, Int npairs, Int nrow, Int ncol,
                double* R) {
  // Apply the column swaps to block R one row at a time: each row is
  // contiguous and receives the same swaps, in the same order, as a
  // column-by-column pass, while it stays in L1.
  if (npairs == 0) return;
  for (Int r = 0; r < nrow; ++r) {
    double* const row = &R[(Int64)r * ncol];
    for (Int t = 0; t < npairs; ++t) {
      const Int a = pairs[2 * t];
      const Int b = pairs[2 * t + 1];
      const double tmp = row[a];
      row[a] = row[b];
      row[b] = tmp;
    }
  }
}

}  // namespace hipo