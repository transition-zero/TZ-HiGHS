#ifndef FACTORHIGHS_HYBRID_HYBRID_FORMAT_H
#define FACTORHIGHS_HYBRID_HYBRID_FORMAT_H

#include <cstdint>

#include "DataCollector.h"
#include "FormatHandler.h"

namespace hipo {

class HybridHybridFormatHandler final : public FormatHandler {
  DataCollector& data_;
  const Int nb_;

  // The clique memory is not initialised: the first child assembled writes
  // every entry of it.
  bool clique_init_by_child_;

  // start of diagonal block j of the frontal matrix (closed form of
  // getDiagStart, no storage)
  Int64 diagStart(Int j) const {
    return (Int64)nb_ * ((Int64)j * ldf_ - (Int64)nb_ * j * (j - 1) / 2);
  }

  void initFrontal() override;
  void initClique() override;
  void assembleFrontal(Int i, Int j, double val) override;
  void assembleChild(Int child_sn, const double* child) override;
  Int denseFactorise(double reg_thresh) override;
  void extremeEntries() override;

  void assembleClique(const double* child, Int nc, Int child_sn);
  void assembleCliqueInit(const double* child, Int nc, Int child_sn);

 public:
  // assemble a child through precomputed offsets of the columns of its clique
  // (see PermutedMatrix); same sums as assembleChild
  void assembleChildMapped(Int child_sn, const double* child,
                           const int32_t* base, const int32_t* stride,
                           Int frontal_cols);
  void assembleChildMapped(Int child_sn, const double* child,
                           const Int64* base, const Int64* stride,
                           Int frontal_cols);

 private:
  template <typename Index>
  void assembleChildMappedImpl(Int child_sn, const double* child,
                               const Index* base, const Index* stride,
                               Int frontal_cols);

 public:

  // number of entries of the frontal matrix of a supernode with sn_size
  // columns and ldf rows, stored in blocks of nb columns
  static Int64 frontalSize(Int ldf, Int sn_size, Int nb);

  // number of entries of the stored columns of the supernode: the frontal
  // matrix without the strictly upper triangle of each diagonal block
  static Int64 packedSize(Int ldf, Int sn_size, Int nb);

  // copy the factorised frontal matrix into its packed storage
  static void packFrontal(const double* frontal, double* packed, Int ldf,
                          Int sn_size, Int nb);

  HybridHybridFormatHandler(const Symbolic& S, Int sn, DataCollector& data,
                            double* frontal, double* clique_ptr,
                            const FHoptions& FH_opt, double* total_reg,
                            Int* swaps, double* pivot_2x2,
                            bool clique_init_by_child = false);
};

}  // namespace hipo

#endif