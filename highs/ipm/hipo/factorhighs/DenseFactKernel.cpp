#include "CallAndTimeBlas.h"
#include "DataCollector.h"
#include "DenseFact.h"
#include "FactorHighsOptions.h"
#include "FactorHighsSettings.h"
#include "ReturnValues.h"
#include "Swaps.h"
#include "TinyKernels.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "util/HighsRandom.h"

namespace hipo {

// Dense Factorisation kernel

static std::pair<Int, double> maxInCol(Int j, Int n, Int m, double* A,
                                       Int lda) {
  // Given the symemtric matrix A, of size nxn, accessed with leading dimension
  // lda, in upper triangular format, ignoring rows 0:j-1, find the maximum in
  // row/col m.

  double maxval = -1.0;
  Int r = -1;
  // scan column m, rows j:m-1
  for (Int row = j; row < m; ++row) {
    double val = std::abs(A[row + lda * m]);
    if (val > maxval) {
      maxval = val;
      r = row;
    }
  }
  // scan row m, columns m+1:n
  for (Int col = m + 1; col < n; ++col) {
    double val = std::abs(A[m + lda * col]);
    if (val > maxval) {
      maxval = val;
      r = col;
    }
  }
  return {r, maxval};
}

static void staticReg(double& pivot, Int sign, const FHoptions& options,
                      double& totalreg) {
  // apply static regularisation

  double old_pivot = pivot;
  if (sign == 0) sign = pivot > 0 ? 1 : -1;
  if (sign > 0)
    pivot += options.reg_p;
  else
    pivot -= options.reg_d;
  totalreg = pivot - old_pivot;
}

static bool blockBunchKaufman(const Int j, Int n, double* A, Int lda,
                              Int* swaps, Int* sign, double thresh,
                              const FHoptions& options, double* totalreg,
                              DataCollector& data, bool scalar) {
  // Perform Bunch-Kaufman pivoting within a block of the supernode (see Schenk,
  // Gartner, ETNA 2006).
  // It works only for upper triangular A.
  // Return true if 2x2 pivot should be used, false otherwise.
  // Swap of columns may be performed.
  // Regularisation of pivot may be performed.

  HIPO_CLOCK_CREATE;

  bool flag_2x2 = false;

  // Find largest diagonal entry in the residual part of the block
  Int ind_max_diag = -1;
  double max_diag = -1.0;
  for (Int i = j; i < n; ++i) {
    double val = std::abs(A[i + lda * i]);
    if (val > max_diag) {
      max_diag = val;
      ind_max_diag = i;
    }
  }
  assert(ind_max_diag >= j);

  // put column with max pivot as first column
  swapCols('U', n, A, lda, j, ind_max_diag, swaps, sign, data, scalar);

  // Max in column j of diagonal block
  auto res = maxInCol(j, n, j, A, lda);
  double gamma_j = res.second;
  const Int r = res.first;
  const Int sign_j = sign[j] != 0 ? sign[j] : (A[j + lda * j] > 0 ? 1 : -1);
  // regularised value of the pivot, consistent with staticReg (and with Arr)
  double Ajj = sign_j > 0 ? A[j + lda * j] + options.reg_p
                          : A[j + lda * j] - options.reg_d;

  if (std::max(std::abs(Ajj), gamma_j) <= thresh || sign_j * Ajj < 0 ||
      j == n - 1) {
    // Must accept current pivot
    double old_pivot = A[j + lda * j];
    staticReg(A[j + lda * j], sign_j, options, totalreg[j]);

    if (sign_j * A[j + lda * j] < 0) {
      data.setWrongSign(A[j + lda * j]);
      // A[j + lda * j] = sign_j * thresh;
    }

    if (std::max(std::abs(Ajj), gamma_j) < thresh) {
      // perturbe pivot
      A[j + lda * j] =
          sign_j * (options.drop_bad_pivots ? kDroppedPivot : thresh);
      data.countRegPiv();
    }
    totalreg[j] = A[j + lda * j] - old_pivot;
    data.setMaxReg(std::abs(totalreg[j]));

  } else {
    // Max in column r of diagonal block
    assert(r >= 0);
    res = maxInCol(j, n, r, A, lda);
    double gamma_r = res.second;
    const Int sign_r = sign[r] != 0 ? sign[r] : (A[r + lda * r] > 0 ? 1 : -1);
    double Arr = sign_r > 0 ? A[r + lda * r] + options.reg_p
                            : A[r + lda * r] - options.reg_d;

    if ((std::abs(Ajj) >= kAlphaBK * gamma_j ||
         std::abs(Ajj) * gamma_r >= kAlphaBK * gamma_j * gamma_j)) {
      // Accept current pivot
      staticReg(A[j + lda * j], sign_j, options, totalreg[j]);

      if (sign_j * A[j + lda * j] < 0) data.setWrongSign(A[j + lda * j]);

    } else if (std::abs(Arr) >= kAlphaBK * gamma_r) {
      // Use pivot r.
      // swaps[j] records a single interchange, so the swap with the largest
      // diagonal entry cannot be followed by a second swap at position j:
      // undo it, then bring the column chosen as pivot to position j (it is
      // at position r, or at position j after the undo if r == ind_max_diag).
      Int r_orig = r;
      if (ind_max_diag != j) {
        swapCols('U', n, A, lda, j, ind_max_diag, swaps, sign, data, scalar);
        swaps[j] = j;
        if (r == ind_max_diag) r_orig = j;
      }
      swapCols('U', n, A, lda, j, r_orig, swaps, sign, data, scalar);

      // the pivot is the column that was at r: regularise with its sign
      staticReg(A[j + lda * j], sign_r, options, totalreg[j]);

      if (sign_r * A[j + lda * j] < 0) data.setWrongSign(A[j + lda * j]);

    } else {
      // Use 2x2 pivot (j,r)

      // the column that was at r moves to j+1: regularise it with its sign
      swapCols('U', n, A, lda, j + 1, r, swaps, sign, data, scalar);
      flag_2x2 = true;
      staticReg(A[j + lda * j], sign_j, options, totalreg[j]);
      staticReg(A[j + 1 + lda * (j + 1)], sign_r, options, totalreg[j + 1]);

      if (sign_j * A[j + lda * j] < 0) data.setWrongSign(A[j + lda * j]);
      if (sign_r * A[j + 1 + lda * (j + 1)] < 0)
        data.setWrongSign(A[j + 1 + lda * (j + 1)]);
    }
  }

  HIPO_CLOCK_STOP(2, data, kTimeDenseFact_pivoting);
  return flag_2x2;
}

Int denseFactK(char uplo, Int n, double* A, Int lda, Int* pivot_sign,
               double thresh, double* totalreg, Int* swaps, double* pivot_2x2,
               DataCollector& data, const FHoptions& options, bool scalar) {
  // ===========================================================================
  // Factorisation kernel
  // Matrix A is in format F
  // BLAS calls: dscal, dcopy, dger
  // ===========================================================================

  // check input
  if (n < 0 || !A || lda < n) return kRetInvalidInput;

  // quick return
  if (n == 0) return kRetOk;

  HIPO_CLOCK_CREATE;

  if (uplo == 'L') {
    assert(1 == 0);
  } else {
    if (!swaps || !pivot_2x2) return kRetInvalidInput;

    // initialise order of pivots
    for (Int i = 0; i < n; ++i) swaps[i] = i;

    // allocate space for copy of col(s)
    // (thread-local, no nested parallelism inside this kernel)
    thread_local std::vector<double> temp_tl, temp2_tl;
    if ((Int)temp_tl.size() < n) temp_tl.resize(n);
    if ((Int)temp2_tl.size() < n) temp2_tl.resize(n);
    std::vector<double>& temp = temp_tl;
    std::vector<double>& temp2 = temp2_tl;

    Int step = 1;

    for (Int j = 0; j < n; j += step) {
      bool flag_2x2 = false;

      if (options.pivoting) {
        flag_2x2 = blockBunchKaufman(j, n, A, lda, swaps, pivot_sign, thresh,
                                     options, totalreg, data, scalar);
      }

      // cannot do 2x2 pivoting on last column
      assert(j < n - 1 || flag_2x2 == false);

      if (!flag_2x2) {
        // 1x1 pivots
        step = 1;

        // diagonal element
        double Ajj = A[j + lda * j];

        if (std::isnan(Ajj)) return kRetInvalidPivot;

        // add regularisation; with pivoting, blockBunchKaufman has already
        // regularised (and possibly perturbed) this pivot and recorded it in
        // totalreg[j]: optionally record the total change
        const double reg_before =
            options.pivoting && options.record_total_reg ? totalreg[j] : 0.0;
        staticReg(Ajj, pivot_sign[j], options, totalreg[j]);
        totalreg[j] += reg_before;

        if (!options.pivoting) {
          // add static regularisation
          staticReg(Ajj, pivot_sign[j], options, totalreg[j]);
          data.setMaxReg(std::abs(totalreg[j]));
        }

        // save reciprocal of pivot
        A[j + lda * j] = 1.0 / Ajj;

        const Int M = n - j - 1;
        if (M > 0) {
          // make copy of row and scale row j (same operations as dcopy and
          // dscal, without the calls)
          double* const row_j = &A[j + (j + 1) * lda];
          const double inv_Ajj = 1.0 / Ajj;
          for (Int i = 0; i < M; ++i) {
            temp[i] = row_j[(Int64)i * lda];
            row_j[(Int64)i * lda] *= inv_Ajj;
          }

          // update rest of the matrix
          if (M <= kTinyGerSize || scalar)
            tinyGerMinus(M, M, temp.data(), row_j, lda,
                         &A[j + 1 + (j + 1) * lda], lda);
          else
            callAndTime_dger(M, M, -1.0, temp.data(), 1, row_j, lda,
                             &A[j + 1 + (j + 1) * lda], lda, data);
        }
      } else {
        // 2x2 pivots
        step = 2;

        // diagonal pivot elements
        const double d1 = A[j + lda * j];
        const double d2 = A[j + 1 + lda * (j + 1)];

        if (std::isnan(d1) || std::isnan(d2)) return kRetInvalidPivot;

        // off-diagonal pivot element
        const double offd = A[j + lda * (j + 1)];
        A[j + lda * (j + 1)] = 0.0;

        // compute coefficients of 2x2 inverse
        const double denom = d1 * d2 - offd * offd;
        const double i_d1 = d2 / denom;
        const double i_d2 = d1 / denom;
        const double i_off = -offd / denom;

        // save them in place of pivots
        A[j + lda * j] = i_d1;
        A[j + 1 + lda * (j + 1)] = i_d2;
        pivot_2x2[j] = i_off;

        const Int M = n - j - 2;
        if (M > 0) {
          double* r1 = &A[j + (j + 2) * lda];
          double* r2 = &A[j + 1 + (j + 2) * lda];

          if (scalar) {
            // same operations as below, as plain loops
            for (Int i = 0; i < M; ++i) {
              temp[i] = r1[(Int64)i * lda];
              temp2[i] = r2[(Int64)i * lda];
            }
            smallScal(M, i_d1, r1, lda);
            smallAxpy(M, i_off, temp2.data(), 1, r1, lda);
            smallScal(M, i_d2, r2, lda);
            smallAxpy(M, i_off, temp.data(), 1, r2, lda);
          } else {
            // make a copy of first row
            callAndTime_dcopy(M, r1, lda, temp.data(), 1, data);

            // make a copy of second row
            callAndTime_dcopy(M, r2, lda, temp2.data(), 1, data);

            // solve rows j,j+1
            callAndTime_dscal(M, i_d1, r1, lda, data);
            callAndTime_daxpy(M, i_off, temp2.data(), 1, r1, lda, data);
            callAndTime_dscal(M, i_d2, r2, lda, data);
            callAndTime_daxpy(M, i_off, temp.data(), 1, r2, lda, data);
          }

          // update rest of the matrix
          double* const A22 = &A[j + 2 + (j + 2) * lda];
          if (M <= kTinyGerSize || scalar) {
            tinyGerMinus(M, M, temp.data(), r1, lda, A22, lda);
            tinyGerMinus(M, M, temp2.data(), r2, lda, A22, lda);
          } else {
            callAndTime_dger(M, M, -1.0, temp.data(), 1, r1, lda, A22, lda,
                             data);
            callAndTime_dger(M, M, -1.0, temp2.data(), 1, r2, lda, A22, lda,
                             data);
          }
        }

        data.count2x2();
      }
    }
  }

  HIPO_CLOCK_STOP(2, data, kTimeDenseFact_kernel);
  return kRetOk;
}

}  // namespace hipo
