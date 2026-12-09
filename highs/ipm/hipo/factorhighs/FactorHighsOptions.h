#ifndef FACTOR_HIGHS_OPTIONS_H
#define FACTOR_HIGHS_OPTIONS_H

#include "FactorHighsSettings.h"
#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

struct FHoptions {
  // C-style callback that returns nonzero to stop a long computation early.
  // It must not throw and may be called concurrently.
  using StopCallback = int (*)(void* data);
  StopCallback should_stop = nullptr;
  void* stop_data = nullptr;
  bool stopRequested() const { return should_stop && should_stop(stop_data); }
  double reg_p = 0.0;
  double reg_d = 0.0;
  Int nb = kBlockSize;
  bool pivoting = true;
  bool one_indexing = false;
  bool parallel_tree = false;
  bool parallel_node = false;
  // with parallel_tree off: the subtrees below the cutoff (see
  // Symbolic::serialRoots) are processed in parallel first, then the rest of
  // the tree serially
  bool parallel_subtrees = false;
  bool parallel_forward = false;
  bool parallel_backward = false;
  bool parallel_diag = false;
  // with pivoting, record the total regularisation applied to a 1x1 pivot
  // (Bunch-Kaufman shift plus the kernel's static shift) instead of only the
  // kernel's static shift
  bool record_total_reg = false;
  // with pivoting, a 1x1 pivot that must be accepted although its column is
  // below the dynamic regularisation threshold is replaced by kDroppedPivot
  // instead of the threshold (Wright, SIAM J. Optim. 9(4), 1999: the component
  // of the solution along it is dropped instead of amplified)
  bool drop_bad_pivots = false;
  // assemble the children of every front through precomputed maps;
  // bit-identical to the default assembly
  bool assembly_maps = kAssemblyMapsDefault;
};

}  // namespace hipo

#endif