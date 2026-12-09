#ifndef HIPO_PARAMETERS_H
#define HIPO_PARAMETERS_H

#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

// parameters for termination
const Int kMaxIterDefault = 200;
const double kIpmTolDefault = 1e-8;
const Int kMaxBadIter = 5;
const double kDivergeTol = 1e3;
// Linear solver breakdown: stop if, for kMaxBadIter consecutive iterations,
// the backward error after refinement exceeds kOmegaBreakdown and none of
// pinf, dinf, gap that is above its tolerance is reduced below
// kBreakdownProgress times its value at the start of these iterations
const double kOmegaBreakdown = 1e-2;
const double kBreakdownProgress = 0.9;
// On a breakdown with short steps, the static regularisation is multiplied
// by kBreakdownRegMult and the ipm restarts from the best iterate, at most
// kMaxBreakdownRetries times
const double kBreakdownRegMult = 100.0;
const Int kMaxBreakdownRetries = 2;
// Exit certificate (exitCertificate): an iterate that passes HiGHS's KKT
// check is declared optimal without a basis (normal exit, dual polish,
// stagnation accept) only if, on the original lp, its largest row or column
// bound violation relative to 1 + max(|bound|, sum_j |a_ij x_j|) is below
// kAcceptRowResMult * feasibility_tol, its largest dual infeasibility (column
// j relative to 1 + max(|c_j|, sum_i |a_ij y_i|), rows absolute) is below
// kAcceptDualResMult * feasibility_tol, and its gap |pobj - dobj| /
// (1 + |pobj| + |dobj|) is below kAcceptGapMult * optimality_tol (1e-6 each
// at default tolerances); reduced costs within kCertZeroDualRel of their
// column's dual scale add nothing to dobj (round-off). Otherwise it is handed
// to IPX
const double kAcceptRowResMult = 10.0;
const double kAcceptDualResMult = 10.0;
const double kAcceptGapMult = 100.0;
const double kCertZeroDualRel = 1e-12;
// A frozen end-game iterate (breakdown, or no progress after a retry, or a
// converged one failing the exit certificate) that is feasible and within
// kFrozenHandoffGapMult times that gap limit is handed to IPX for crossover
// without IPX iterations
const double kFrozenHandoffGapMult = 50.0;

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
// minimum number of correctors when the factorise/solve cost ratio is at least
// kCorrectorsFloorRatio
const Int kCorrectorsFloor = 2;
const double kCorrectorsFloorRatio = 0.4;
const double kMccIncreaseAlpha = 0.1;
const double kMccIncreaseMin = 0.1;
const double kSmallProduct = 1e-3;
const double kLargeProduct = 1e3;

// parameters for choice of AS or NE
const double kSystemSpopsWeight = 30.0;
// Fixed cost of a supernode, in flop equivalents: every supernode pays task
// scheduling, frontal allocation, assembly bookkeeping and short BLAS calls in
// each factorisation, plus short triangular solves in each of the several
// solves per iteration. AS typically has 5-30x more (and much smaller)
// supernodes than NE, so comparing flops alone underestimates its cost.
const double kSystemSnOverhead = 3e4;
// AS is chosen when NE needs more than kSystemRatioOpsThresh times the
// estimated cost of AS (flops + weighted spops + supernode overhead).
// Fitted on forced NE/AS solves of energy-system LPs: the estimate
// overstates the advantage of AS by ~1.2-1.5x, so per-iteration time
// favours NE up to a ratio of ~1.05 and AS from ~1.4 on.
const double kSystemRatioOpsThresh = 1.3;
// Lower bound on ops_NE/ops_AS for AS to be chosen for its larger supernodes
const double kSystemRatioOpsMin = 0.1;
const double kSystemRatioSnThresh = 1.5;
const double kSystemSymbNzMult = 5.0;
// NE is not used if its predicted factor storage exceeds this fraction of the
// physical memory and AS fits; fallback memory size (GB) if it is unknown.
const double kSystemMemoryFraction = 0.5;
const double kSystemMemoryFallbackGB = 16.0;
// NE whose predicted factor storage exceeds this fraction of the memory does
// not fit next to A, the IPM vectors and the parallel stacks: AS is used if it
// needs less storage than NE, even if AS does not fit under
// kSystemMemoryFraction (see MemoryGuard.h).
const double kSystemMemoryHardFraction = 0.8;

// parameters for choice of parallelism
const double kParallelLargeFlopsThresh = 1e7;
const Int kParallelMinNumberSn = 10;
const double kParallelLargeStorageGB = 20.0;
const double kParallelMaxTreeDepth = 1000;

// parameters for choice of ordering
const double kOrderingFlopsThresh = 1.2;

// AMD first runs with rows of more than
//   min(10 sqrt(n), max(kAmdDenseAlpha sqrt(n), kAmdDenseMinDegree))
// entries treated as dense and ordered last (AMD's own threshold is
// 10 sqrt(n)). Rows just below 10 sqrt(n) are rescanned in the degree update
// of every neighbour that pivots, which makes AMD's run time quadratic in their
// degree on large systems (seen on large energy-system LPs). The lower threshold only serves to
// show cheaply that AMD is not competitive: if its flops are within
// kAmdRecheckRatio of the best other ordering, AMD is run again with its own
// threshold and that ordering competes, so the factor is the one AMD's default
// gives wherever AMD can be chosen (ordering the near-dense rows last changed
// the path of one large energy-system LP from Optimal to a timeout).
const double kAmdDenseAlpha = 2.0;
const double kAmdDenseMinDegree = 1024.0;
const double kAmdRecheckRatio = 4.0;
// The screen runs only when the rescan work of the near-dense rows (sum of
// their degree^2) is at least this much, i.e. where AMD with its own threshold
// is expected to run for minutes (measured: ~3e8 rescanned entries / s, so
// 1e11 is ~5 min). Below it, AMD runs once with its own threshold, exactly as
// without the screen, so the screen and its rerun cost nothing where they
// cannot save much.
const double kAmdScreenWork = 1e11;

// parameters for choice of factorisation
const double kUplookFlopsThresh = 1e6;
const double kUplookNzPerColLower = 10;
const double kUplookNzPerColUpper = 25;
const double kUplookSpopsRatioLower = 20;
const double kUplookSpopsRatioUpper = 100;

// parameters for uplooking factorisation
const Int64 kUplookTimeCheckWork = 10000000;

// parameters for skipping AS or NE
const double kSkipSystemNzBoundsRatio = 50.0;
// NE is skipped (not formed, not analysed) when the lower bound on nnz(A*A^T)
// exceeds this multiple of nnz(AS). In analyse-only surveys of energy-system
// LPs, NE was chosen only up to a ratio of ~4, while AS was chosen at every
// ratio above ~10 where both were analysed. Analysing a large NE matrix is costly
// (pypsa-eur-elec-100-12h, ratio 35: NE METIS 85-98 s, 17 GB peak footprint,
// AS alone 16 s, 10 GB).
const double kSkipNENzBoundsRatio = 20.0;

// margins over the serial storage of the factorisation when checking memory.
// Measured peaks were up to 1.15 times the storage in serial, and 2.3 times
// with a parallel tree. These are conservative guesses, to be refined
const double kMemoryMarginSerial = 1.2;
const double kMemoryMarginParallelTree = 2.5;

// Below this many bytes required, memory is not checked, since reading the
// available memory costs about 30us of file reads on Linux
const double kMemoryCheckMinBytes = 256.0 * 1024 * 1024;

// parameters for iterative refinement
const Int kRefineMaxIter = 3;
const double kRefineTol = 1e-12;
// adaptive refinement stop: tolerance kRefineForcing * max(pinf, dinf, gap),
// at most kRefineTolMax (Solver::refineTol)
const double kRefineForcing = 1e-2;
const double kRefineTolMax = 1e-6;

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
// chunk of Iterate::residualsOmegaParallel: the vectors of one chunk of
// residuals and backward error stay in a core's L2 cache
const Int kResidualOmegaChunk = 2048;
const Int kParallelRefineMinNnz = 200000;
// ... and the flops of a factorisation per nonzero of A (small models: <= 200)
const double kParallelRefineMinFlopsPerNnz = 500;
// ... and, for the normal equations products with A (makeStepAndIndicators,
// residual8), the nonzeros of A: below this one product takes about a
// millisecond or less and the spawned tasks mostly spin
const Int kParallelNEMinNnz = 1000000;
// ... on factor-light models (refine_factor_heavy false, nnz(A) >= the
// above), at most about this many tasks per pass: passes are short, and every
// worker woken spins between them (3 keeps the process CPU near 1.1x)
const Int kParallelVecLightTasks = 3;
// static regularisation of the augmented system with FactorHighs
const double kRegAugmentedFactorHighsPrimal = 1e-9;  // x block
const double kRegAugmentedFactorHighsDual = 1e-8;    // y block

// Rows whose primal residual the y-block regularisation absorbs: if the
// residual of a row exceeds the feasibility tolerance (relative to 1 + |b_i|)
// while its diagonal of A Theta A^T is below the y-block regularisation Rd,
// the direction satisfies A dx + Rd dy = r1 with A dx ~ 0 on that row: y
// moves by r1 / Rd instead of x fixing the row, and the iterate stalls on a
// perturbed problem late in the solve. From the first such row on, the
// y-block regularisation is multiplied by kAbsorbedRowRegScale.
const double kAbsorbedRowRegScale = 0.1;
// The scaling is not applied while the dual objective exceeds the primal one
// by more than kAbsorbedDivergeGap * (1 + |pobj|): y is then already moving
// by r1 / Rd on the absorbed rows, and a smaller Rd only speeds that up.
const double kAbsorbedDivergeGap = 1.0;

// Short-step guard (augmented system with FactorHighs): if the predictor's
// step is below kGuardAlpha and nearly free columns (Theta^-1 below
// kGuardNearFree * kRegAugmentedFactorHighsPrimal) would move by more than
// 1 / kGuardRatio times their distance to a bound (or their z by more than
// 1 / kGuardRatio times z), those columns get an extra x-block
// regularisation kGuardReg * kRegAugmentedFactorHighsPrimal and the
// predictor is solved again with a new factorisation, at most kGuardPasses
// times per iteration. The columns keep it while they stay nearly free.
const double kGuardAlpha = 0.01;
const double kGuardNearFree = 1e3;
const double kGuardRatio = 0.1;
const double kGuardReg = 30.0;
const Int kGuardPasses = 2;

// Speculative start (FactorHighsSolver::chooseNla): the IPM runs on AS while
// NE analyse finishes; at the latest at this iteration it waits for NE analyse
// and makes the choice.
const Int kNlaSpeculativeMaxIter = 25;
// Memory guard of the speculative start: speculate only if the NE matrix has
// at least this many nonzeros per nonzero of the AS factor. NE analyse (NE
// matrix, full pattern, ordering workspace, symbolics) holds memory in
// proportion to the NE nonzeros, the IPM on AS in proportion to the AS factor.
// When the AS factor dominates, the IPM sets the peak and all of NE analyse
// would come on top of it; when NE is comparable or larger, the analyse phase
// sets the peak already and the overlap mostly fits under it.
const double kNlaSpeculativeNzRatio = 0.5;

// Orderings of a matrix with at least this many nonzeros (lower triangle) run
// each on its own thread, outside the HiGHS scheduler: a spawned task is
// only picked up by an idle worker, so with every worker busy (the other
// matrix's orderings) the second ordering would wait for the first.
const Int64 kOrderingThreadMinNnz = 100000;

// Speculative ordering start (AS only): the IPM starts on the ordering that
// would be chosen among those finished while the others still run, only if
// the memory that analyse still holds (full pattern, plus the symbolic of an
// unfinished ordering, estimated by that of the speculative one) is at most
// this fraction of the speculative factor's storage, which the IPM's peak
// grows with: otherwise the overlap adds too much to the peak.
const double kSpecOrderingMemoryRatio = 1.0;

// dual polish after convergence: number of polish calls, solves with the
// polish factorisation per call, and refinement steps per solve
const Int kMaxDualPolish = 1;
const Int kDualPolishSolves = 2;
const Int kDualPolishRefineIter = 10;
// second polish stage: pivot of the free columns in its factorisation, in
// units of the x-block regularisation (refinement targets 0 on them); it runs
// when the first stage leaves more than this fraction of the residual
const double kDualPolishFreePivot = 100.0;
const double kDualPolishFallbackRatio = 0.1;

// static regularisation
struct Regularisation {
  double primal = 1e-12;
  double dual = 1e-10;
};

}  // namespace hipo

#endif