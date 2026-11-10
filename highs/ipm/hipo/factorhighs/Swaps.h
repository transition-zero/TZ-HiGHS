#ifndef FACTORHIGHS_SWAPS_H
#define FACTORHIGHS_SWAPS_H

#include "DataCollector.h"
#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

void permuteWithSwaps(double* x, const Int* swaps, Int n, bool reverse = false);

void swapCols(char uplo, Int n, double* A, Int lda, Int i, Int j, Int* swaps,
              Int* sign, DataCollector& data, bool scalar = false);

// Apply the compressed list of column swaps (pairs[2t], pairs[2t+1]),
// t = 0..npairs-1, in order, to block R (nrow rows, row stride ncol).
void applySwaps(const Int* pairs, Int npairs, Int nrow, Int ncol, double* R);

}  // namespace hipo

#endif