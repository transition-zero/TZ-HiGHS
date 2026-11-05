#ifndef FACTORHIGHS_HYBRID_HYBRID_FORMAT_H
#define FACTORHIGHS_HYBRID_HYBRID_FORMAT_H

#include "DataCollector.h"
#include "FormatHandler.h"

namespace hipo {

class HybridHybridFormatHandler : public FormatHandler {
  // Start of the diagonal blocks of frontal: inline storage for the common
  // case of few blocks, a vector otherwise (no allocation per supernode).
  static constexpr Int kInlineBlocks = 4;
  Int64 diag_start_inline_[kInlineBlocks];
  std::vector<Int64> diag_start_vec_;
  Int64* diag_start_ = diag_start_inline_;
  DataCollector& data_;
  const Int nb_;

  void initFrontal() override;
  void initClique() override;
  void assembleFrontal(Int i, Int j, double val) override;
  void assembleChild(Int child_sn, const double* child) override;
  Int denseFactorise(double reg_thresh) override;
  void extremeEntries() override;

  void assembleFrontalMultiple(Int& num, const double* child, Int nc,
                               Int child_sn, Int row, Int col, Int i, Int j);
  void assembleClique(const double* child, Int nc, Int child_sn);

 public:
  HybridHybridFormatHandler(const Symbolic& S, Int sn, DataCollector& data,
                            std::vector<double>& frontal, double* clique_ptr,
                            const FHoptions& FH_opt, double* total_reg,
                            std::vector<Int>& swaps,
                            std::vector<double>& pivot_2x2);
};

}  // namespace hipo

#endif