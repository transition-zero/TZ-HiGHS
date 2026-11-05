#ifndef HIPO_PARAMETERS_H
#define HIPO_PARAMETERS_H

#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

// parameters for termination
const Int kMaxIterDefault = 200;
const double kIpmTolDefault = 1e-8;
const Int kMaxBadIter = 5;
const double kDivergeTol = 1e3;

// Primal infeasibility verdict (dual objective diverging): y is accepted as a
// Farkas certificate only if, with the artificial bounds of free variables
// taken as infinite, (A^T y)_j is within kInfeasCertZeroTol * |y|_inf *
// max(1, |A_j|_inf) + |r4_j| of [min(c_j, 0), max(c_j, 0)] on every side
// without a bound (A^T y = c - zl + zu - r4, with z = 0 there), and b^T y
// exceeds sup { y^T A x : lb <= x <= ub } by more than kInfeasCertMargin *
// |y|_inf * (1 + |b|_inf).
// Dual infeasibility verdict (primal objective diverging, LPs): the last
// primal direction dx, projected onto the recession cone of the bounds (free
// variables' artificial bounds taken as infinite), is accepted as a ray d
// only if |(A d)_i| <= kInfeasCertZeroTol * |d|_inf * max(1, |A_i|_inf) on
// every row and c^T d < -kInfeasCertMargin * |d|_inf * max(1, |c|_inf).
// Without a certificate, the iterate is handled as a stagnation.
const double kInfeasCertZeroTol = 1e-7;
const double kInfeasCertMargin = 1e-9;

// parameters for correctors
const double kGammaCorrector = 0.1;
const double kSigmaAffine = 0.01;
const Int kMaxCorrectors = 10;
const double kMccIncreaseAlpha = 0.1;
const double kMccIncreaseMin = 0.1;
const double kSmallProduct = 1e-3;
const double kLargeProduct = 1e3;

// parameters for choice of AS or NE
const double kSystemSpopsWeight = 30.0;
const double kSystemRatioOpsThresh = 10.0;
const double kSystemRatioSnThresh = 1.5;
const double kSystemSymbNzMult = 5.0;

// parameters for choice of parallelism
const double kParallelLargeFlopsThresh = 1e7;
const Int kParallelMinNumberSn = 10;
const double kParallelLargeStorageGB = 20.0;
const double kParallelMaxTreeDepth = 1000;

// parameters for choice of ordering
const double kOrderingFlopsThresh = 1.2;

// parameters for choice of factorisation
const double kUplookFlopsThresh = 1e6;
const double kUplookNzPerColLower = 10;
const double kUplookNzPerColUpper = 25;
const double kUplookSpopsRatioLower = 20;
const double kUplookSpopsRatioUpper = 100;

// parameters for skipping AS or NE
const double kSkipSystemNzBoundsRatio = 50.0;

// parameters for iterative refinement
const Int kRefineMaxIter = 3;
const double kRefineTol = 1e-12;

// parameters for scaling
const double kScalingSmallCoeff = 1e-4;
const double kScalingLargeCoeff = 1e4;
const double kScalingSmallBoundDiff = 1e-3;

// parameters for free variables
const double kFreeVarsInitialBound = 1e4;
const double kFreeVarsCloseRatio = 0.5;

// parameters for parallel NE
const Int kParallelNEStructTasks = 50;   // 32 < . <= 64
const Int kParallelNEValuesTasks = 100;  // 64 < . <= 128
const Int kParallelNEnzPerColThresh = 10;
const Int kParallelNEnzPerRowThresh = 30;
const Int kParallelNEsizeThresh = 1e4;

// parameters for parallel solve
const double kParallelSolveMinSize = 1e4;
const double kParallelForwardMinSpeedup = 2;
const double kParallelBackwardMinSpeedup = 1.2;

// parameters for parallel refinement residuals and omega: fixed blocks of
// rows/columns, so that results do not depend on the number of threads; only
// worth it when a pass over A costs much more than spawning the tasks
const Int kParallelRefineBlock = 16384;
const Int kParallelRefineMinNnz = 200000;
// ... and the flops of a factorisation per nonzero of A (small models: <= 200)
const double kParallelRefineMinFlopsPerNnz = 500;

// static regularisation
struct Regularisation {
  double primal = 1e-12;
  double dual = 1e-10;
};

}  // namespace hipo

#endif