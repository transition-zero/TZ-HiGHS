#ifndef FACTOR_HIGHS_OPTIONS_H
#define FACTOR_HIGHS_OPTIONS_H

#include "FactorHighsSettings.h"
#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

struct FHoptions {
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
};

}  // namespace hipo

#endif