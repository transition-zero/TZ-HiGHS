#ifndef FACTOR_HIGHS_SETTINGS_H
#define FACTOR_HIGHS_SETTINGS_H

#include <cmath>

#include "ipm/hipo/auxiliary/IntConfig.h"

// ===========================================================================
// SWITCHES
// ===========================================================================

// Collect data during regularisation, e.g. number of regularised pivots, 2x2
// pivots, pivot swaps, pivots with wrong sign, min and max entry of L and D.
// This can be quite expensive and should only be used for debugging.
// #define HIPO_COLLECT_EXPENSIVE_DATA

// Choose level of timing:
// - 0: no timing
// - 1: basic timing
// - 2: advanced timing
// - 3: extreme timing (timing of each BLAS call, considerably slower)
#define HIPO_TIMING_LEVEL 0

// ===========================================================================
// PARAMETERS
// ===========================================================================

namespace hipo {

const Int kBlockSize = 128;

// supernode amalgamation
const Int kStartThreshRelax = 256;
const double kUpperRatioRelax = 0.02;
const double kLowerRatioRelax = 0.01;
const Int kMaxIterRelax = 20;
const Int kSnSizeRelax = 16;
const double kSpopsWeightSn = 50.0;

// tree parallelism: subtrees with cost below the cutoff are processed serially
// in a single task. Cost is dense flops plus kSubtreeNodeOps per supernode; the
// cutoff is total cost / (kSubtreeTasksPerThread * threads), at least
// kSubtreeMinOps.
const double kSubtreeNodeOps = 2000.0;
const double kSubtreeMinOps = 1e5;
const double kSubtreeTasksPerThread = 16.0;
// tree parallelism: a supernode with more children than this (and a forest
// with more roots) processes them with a recursive split instead of one spawn
// per child (the task deque of a thread holds 8192 tasks). Below it the spawn
// loop is kept: the recursive split costs more on ordinary trees.
const Int kTreeMaxSpawnChildren = 2048;

// dense factorisation
const double kAlphaBK = 0.01;  //(sqrt(17.0) + 1.0) / 8.0;
const Int kBlockGrainSize = 1;
const Int kBlockParallelThreshold = 5;
// node parallelism: the blocks of columns updated after factorising a block of
// jb columns with M rows below it are processed in parallel if the update
// costs at least this much (jb * M * M, about twice the multiply-adds of the
// update, i.e. at least ~0.1 ms of gemm).
const double kNodeParallelMinOps = 4e6;
// node parallelism: rows per task when solving the block of columns below a
// diagonal block (used if there are at least two such chunks of rows).
const Int kNodeParallelRows = 256;
// node parallelism: a child contribution of at least this size is assembled
// into the frontal matrix and clique of its parent in parallel.
const Int kNodeParallelAssembleSize = 512;

// assembly maps (FHoptions::assembly_maps): a supernode whose front has fewer
// than kAssemblyMapMaxFront rows assembles the cliques of its children through
// offsets precomputed once per matrix pattern. The default can be changed at
// run time with the environment variable HIPO_SUBTREE_ARENA=0/1.
const Int kAssemblyMapMaxFront = 1024;
const bool kAssemblyMapsDefault = true;

const Int kMinConsecutiveSums = 1;

// regularisation
const double kDynamicDiagCoeff = 1e-24;
// value of a dropped pivot (FHoptions::drop_bad_pivots)
const double kDroppedPivot = 1e128;

// parallel solve
const double kLargeTaskRelativeThresh = 0.01;
const double kLargeTaskRelativeThreshBackward = 0.001;
const double kLargeTaskAbsoluteThres = 1e3;
const double kParallelDiagTargetNumTasks = 32;

struct Regul {
  double primal{};
  double dual{};
};

}  // namespace hipo

#endif