#include "DgemmParallel.h"

#include <vector>

#include "CallAndTimeBlas.h"
#include "FactorHighsSettings.h"
#include "OwnGemm.h"
#include "parallel/HighsParallel.h"

namespace hipo {

dgemmParalleliser::dgemmParalleliser(const double* P, const double* R,
                                     double* Q, Int col, Int jb,
                                     const double* P_packed,
                                     DataCollector& data)
    : P_{P},
      R_{R},
      Q_{Q},
      col_{col},
      jb_{jb},
      P_packed_{P_packed},
      data_{data} {}

void dgemmParalleliser::run(Int start, Int end, double beta) const {
  callAndTime_dgemmUpd(col_, end - start, jb_, P_, &R_[start * jb_], beta,
                       &Q_[start * col_], start, P_packed_, data_);
}

void dgemmParallel(const double* P, const double* R, double* Q, Int col, Int jb,
                   Int row, Int nb, double beta, DataCollector& data) {
  // if there is enough work to be done, parallelise
  if (col >= nb / 2 && jb >= nb / 2 && row >= kBlockParallelThreshold * nb) {
    // the own kernel (pack-once arm) packs P once for all the row tasks; the
    // buffer lives in this frame, which outlives the tasks
    std::vector<double> pack_buf;
    const double* P_packed = ownGemmPrepack(col, jb, P, pack_buf);
    dgemmParalleliser gemmP(P, R, Q, col, jb, P_packed, data);
    dgemmParalleliser* pt = &gemmP;

    // I need to use an object to call gemm, otherwise the task is too large and
    // static_assert in the parallel deque fails.
    highs::parallel::for_each(
        0, row, [pt, beta](Int start, Int end) { pt->run(start, end, beta); },
        kBlockGrainSize * jb);
  } else {
    callAndTime_dgemmUpd(col, row, jb, P, R, beta, Q, 0, nullptr, data);
  }
}

}  // namespace hipo
