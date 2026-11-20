#include "HybridHybridFormatHandler.h"

#include <algorithm>
#include <cassert>
#include <cstring>

#include "CallAndTimeBlas.h"
#include "DataCollector.h"
#include "DenseFact.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "parallel/HighsParallel.h"

namespace hipo {

HybridHybridFormatHandler::HybridHybridFormatHandler(
    const Symbolic& S, Int sn, DataCollector& data,
    double* frontal, double* clique_ptr, const FHoptions& FH_opt,
    double* total_reg, Int* swaps, double* pivot_2x2,
    bool clique_init_by_child)
    : FormatHandler(S, sn, frontal, clique_ptr, FH_opt, total_reg, swaps,
                    pivot_2x2),
      data_{data},
      nb_{FH_opt_.nb},
      clique_init_by_child_{clique_init_by_child && clique_ptr != nullptr} {
  // initialise frontal and clique
  initFrontal();

  // if CliqueStack is used, clique_ptr already points to a valid region of
  // memory for the clique. Otherwise, allocate it locally.
  if (!clique_ptr_) initClique();
}

Int64 HybridHybridFormatHandler::frontalSize(Int ldf, Int sn_size, Int nb) {
  // blocks of nb columns; block j stores (ldf - j * nb) rows of jb columns
  const Int n_blocks = (sn_size - 1) / nb + 1;
  const Int last_jb = sn_size - (n_blocks - 1) * nb;
  const Int64 j = n_blocks - 1;
  const Int64 last_diag_start =
      (Int64)nb * (j * ldf - (Int64)nb * j * (j - 1) / 2);
  return last_diag_start + (Int64)(ldf - j * nb) * last_jb;
}

Int64 HybridHybridFormatHandler::packedSize(Int ldf, Int sn_size, Int nb) {
  // as frontalSize, without the strictly upper triangle of the jb x jb
  // diagonal block of each block of columns
  const Int n_blocks = (sn_size - 1) / nb + 1;
  const Int last_jb = sn_size - (n_blocks - 1) * nb;
  const Int64 upper = (Int64)(n_blocks - 1) * nb * (nb - 1) / 2 +
                      (Int64)last_jb * (last_jb - 1) / 2;
  return frontalSize(ldf, sn_size, nb) - upper;
}

void HybridHybridFormatHandler::packFrontal(const double* frontal,
                                            double* packed, Int ldf,
                                            Int sn_size, Int nb) {
  // Block j of the frontal stores ldb = ldf - j * nb rows of jb entries. In
  // the packed copy, row r < jb of the diagonal block keeps its first r + 1
  // entries; the rows below the diagonal block are copied as they are.
  const Int n_blocks = (sn_size - 1) / nb + 1;
  for (Int j = 0; j < n_blocks; ++j) {
    const Int jb = std::min(nb, sn_size - nb * j);
    const Int ldb = ldf - nb * j;
    for (Int r = 0; r < jb; ++r) {
      std::memcpy(packed, frontal + (Int64)jb * r, (r + 1) * sizeof(double));
      packed += r + 1;
    }
    const Int64 rect = (Int64)(ldb - jb) * jb;
    std::memcpy(packed, frontal + (Int64)jb * jb, rect * sizeof(double));
    packed += rect;
    frontal += (Int64)ldb * jb;
  }
}

void HybridHybridFormatHandler::initFrontal() {
  // frontal_ points to the full frontal matrix (scratch space, or the factor
  // storage for a supernode of one column), with extra_space_frontal entries
  // after it; here it is only initialised.
  const Int64 frontal_size = frontalSize(ldf_, sn_size_, nb_);
  std::memset(frontal_, 0, frontal_size * sizeof(double));
}

void HybridHybridFormatHandler::initClique() {
  clique_.resize(S_->cliqueSize(sn_));

  // If the clique size is zero, do not access the underlying pointer. This
  // causes strange issues on windows. It's not a problem if clique_ptr_ remains
  // null, because it will never be used in that case.
  if (!clique_.empty()) clique_ptr_ = clique_.data();
}

void HybridHybridFormatHandler::assembleFrontal(Int i, Int j, double val) {
  Int block_id = j / nb_;
  Int ldb = ldf_ - block_id * nb_;
  Int i_in_block = i - block_id * nb_;
  Int j_in_block = j - block_id * nb_;
  frontal_[diagStart(block_id) + i_in_block + ldb * j_in_block] = val;
}

Int HybridHybridFormatHandler::denseFactorise(double reg_thresh) {
  Int status;

  // either clique is valid, or clique is not needed
  assert(clique_ptr_ || ldf_ == sn_size_);

  status = denseFactFP2FH(frontal_, ldf_, sn_size_, nb_, data_);
  if (status) return status;

  // find the position within pivot_sign corresponding to this supernode
  Int sn_start = S_->snStart(sn_);
  const Int* pivot_sign = &S_->pivotSign().data()[sn_start];

  status = denseFactFH('H', ldf_, sn_size_, frontal_, clique_ptr_,
                       pivot_sign, reg_thresh, local_reg_, swaps_,
                       pivot_2x2_, data_, FH_opt_);

  return status;
}

namespace {
// A run of consecutive columns of a child block of columns that go into
// consecutive columns of one block of columns of the parent clique. Computed
// once per block, then reused for every row of the child: the column-only
// index work (relative index, run length, parent block, offsets) is not
// repeated per (row, run).
struct AssemblyRun {
  Int col;       // first column of the run in the child
  Int len;       // number of columns (before the cut at the diagonal)
  Int ld_src;    // leading dimension of the child block
  Int ld_dst;    // leading dimension of the parent block
  Int64 src;     // child_data offset of the entry in row 0 (virtual)
  Int64 dst;     // offset of the entry in row 0 (virtual) of the destination
};
}  // namespace

void HybridHybridFormatHandler::assembleClique(const double* child_data,
                                               Int child_size, Int child_sn) {
  // assemble the child clique into the current clique by blocks of columns.
  // within a block, assemble by rows.
  // Each entry of the clique receives at most one entry of the child, so the
  // grouping of the entries into runs does not change any sum.

  const Int* const relind = S_->relindCliqueData(child_sn);
  const Int* const consecutive_sums = S_->consecutiveSumsData(child_sn);
  const Int64* const child_block_start = S_->cliqueBlockStartData(child_sn);
  const Int64* const block_start_clique = S_->cliqueBlockStartData(sn_);

  // the child indices that go into the clique are [first, child_size)
  // (the relative indices are increasing)
  Int first = 0;
  while (first < child_size && relind[first] < sn_size_) ++first;

  const Int blocks = (child_size - 1) / nb_ + 1;

  // Each block of columns of the child writes a distinct set of columns of the
  // clique, so with node parallelism the blocks of a large child are assembled
  // in parallel (every entry receives the same single sum).
  auto assemble_block = [&](Int block) {
    const Int row_start = block * nb_;
    const Int jb_child = std::min(nb_, child_size - row_start);
    const Int col_end = row_start + jb_child;
    const Int col_begin = std::max(row_start, first);
    if (col_begin >= col_end) return;

    // runs of the columns of this block, cut at the edge of the block of the
    // child and at the edge of the blocks of the parent
    thread_local std::vector<AssemblyRun> runs;
    runs.clear();
    for (Int col = col_begin; col < col_end;) {
      const Int col_clique = relind[col] - sn_size_;
      const Int block_in_parent = col_clique / nb_;
      const Int col_end_parent = std::min((block_in_parent + 1) * nb_, ldc_);
      const Int len =
          std::min(consecutive_sums[col],
                   std::min(col_end - col, col_end_parent - col_clique));
      const Int jb_clique = std::min(nb_, ldc_ - nb_ * block_in_parent);
      AssemblyRun r;
      r.col = col;
      r.len = len;
      r.ld_src = jb_child;
      r.ld_dst = jb_clique;
      r.src = child_block_start[block] + (col - row_start) -
              (Int64)jb_child * row_start;
      r.dst = block_start_clique[block_in_parent] +
              (col_clique - block_in_parent * nb_) -
              (Int64)jb_clique * (block_in_parent * nb_ + sn_size_);
      runs.push_back(r);
      col += len;
    }
    const AssemblyRun* const runs_begin = runs.data();
    const AssemblyRun* const runs_end = runs_begin + runs.size();

    // go through the rows within this block (the child stores the lower
    // triangle of the diagonal block: entries of columns <= row)
    for (Int row = col_begin; row < child_size; ++row) {
      const Int64 row_clique = relind[row];
      for (const AssemblyRun* r = runs_begin; r < runs_end; ++r) {
        if (r->col > row) break;
        const Int len = std::min(r->len, row + 1 - r->col);
        const double* x = &child_data[r->src + (Int64)r->ld_src * row];
        double* y = &clique_ptr_[r->dst + r->ld_dst * row_clique];
        for (Int k = 0; k < len; ++k) y[k] += x[k];
      }
    }
  };

  if (FH_opt_.parallel_node && child_size >= kNodeParallelAssembleSize) {
    highs::parallel::for_each(
        0, blocks,
        [&](Int start, Int end) {
          for (Int block = start; block < end; ++block) assemble_block(block);
        },
        1);
  } else {
    for (Int block = 0; block < blocks; ++block) assemble_block(block);
  }
}

void HybridHybridFormatHandler::assembleCliqueInit(const double* child_data,
                                                   Int child_size,
                                                   Int child_sn) {
  // Assemble the first child into a clique whose memory is not initialised.
  // Every entry of the clique is written once: the entries that the child
  // covers get 0.0 + child entry, the others get 0.0. This is exactly what
  // zeroing the clique and then assembling the child gives (each entry of the
  // clique receives at most one entry of a given child), but the clique is
  // written in one sequential pass, block of columns by block of columns and
  // row by row, instead of being zeroed first and summed into later.

  const Int* const relind_child = S_->relindCliqueData(child_sn);
  const Int* const consecutive_sums = S_->consecutiveSumsData(child_sn);
  const Int64* const child_block_start = S_->cliqueBlockStartData(child_sn);
  const Int64* const block_start_clique = S_->cliqueBlockStartData(sn_);

  // parent clique index of child index i (negative: it goes into the frontal)
  auto relind = [&](Int i) { return relind_child[i] - sn_size_; };

  // the child indices that go into the clique are [first, child_size)
  Int first = 0;
  while (first < child_size && relind(first) < 0) ++first;

  const Int blocks = ldc_ > 0 ? (ldc_ - 1) / nb_ + 1 : 0;

  // start in the child of the columns that go into each block of the clique
  // (the relative indices are increasing)
  std::vector<Int> col_begin(blocks + 1);
  {
    Int c = first;
    for (Int pb = 0; pb < blocks; ++pb) {
      col_begin[pb] = c;
      while (c < child_size && relind(c) < (pb + 1) * nb_) ++c;
    }
    col_begin[blocks] = child_size;
  }

  auto assemble_block = [&](Int pb) {
    const Int jbp = std::min(nb_, ldc_ - nb_ * pb);
    double* const block = &clique_ptr_[block_start_clique[pb]];
    double* const block_end = &clique_ptr_[block_start_clique[pb + 1]];
    double* zeroed = block;

    const Int c_begin = col_begin[pb];
    const Int c_end = col_begin[pb + 1];

    // runs of the columns [c_begin, c_end), cut at the edge of the blocks of
    // the child; dst is relative to the row segment of the block
    thread_local std::vector<AssemblyRun> runs;
    runs.clear();
    for (Int col = c_begin; col < c_end;) {
      const Int cb = col / nb_;
      const Int jb_child = std::min(nb_, child_size - nb_ * cb);
      const Int len = std::min(consecutive_sums[col],
                               std::min(c_end, nb_ * cb + jb_child) - col);
      AssemblyRun r;
      r.col = col;
      r.len = len;
      r.ld_src = jb_child;
      r.ld_dst = 0;
      r.src = child_block_start[cb] + (col - nb_ * cb) -
              (Int64)jb_child * (nb_ * cb);
      r.dst = relind(col) - nb_ * pb;
      runs.push_back(r);
      col += len;
    }
    const AssemblyRun* const runs_begin = runs.data();
    const AssemblyRun* const runs_end = runs_begin + runs.size();

    // rows of the child with entries in these columns (lower triangle)
    for (Int row = c_begin; row < child_size && c_begin < c_end; ++row) {
      double* const seg = block + (Int64)jbp * (relind(row) - nb_ * pb);

      // zero the rows of the block up to and including this one
      std::memset(zeroed, 0, (seg + jbp - zeroed) * sizeof(double));
      zeroed = seg + jbp;

      // sum the entries of the child in columns [c_begin, min(c_end, row+1))
      for (const AssemblyRun* r = runs_begin; r < runs_end; ++r) {
        if (r->col > row) break;
        const Int len = std::min(r->len, row + 1 - r->col);
        const double* src = &child_data[r->src + (Int64)r->ld_src * row];
        double* dst = seg + r->dst;
        for (Int k = 0; k < len; ++k) dst[k] += src[k];
      }
    }

    // zero the remaining rows of the block
    std::memset(zeroed, 0, (block_end - zeroed) * sizeof(double));
  };

  if (FH_opt_.parallel_node && child_size >= kNodeParallelAssembleSize) {
    highs::parallel::for_each(
        0, blocks,
        [&](Int start, Int end) {
          for (Int pb = start; pb < end; ++pb) assemble_block(pb);
        },
        1);
  } else {
    for (Int pb = 0; pb < blocks; ++pb) assemble_block(pb);
  }
}

void HybridHybridFormatHandler::assembleChild(Int child_sn,
                                              const double* child_data) {
  HIPO_CLOCK_CREATE;

  const Int child_begin = S_->snStart(child_sn);
  const Int child_end = S_->snStart(child_sn + 1);
  const Int child_sn_size = child_end - child_begin;
  const Int child_clique_size =
      S_->ptr(child_sn + 1) - S_->ptr(child_sn) - child_sn_size;

  const Int* const relind = S_->relindCliqueData(child_sn);
  const Int* const consecutive_sums = S_->consecutiveSumsData(child_sn);
  const Int64* const child_block_start = S_->cliqueBlockStartData(child_sn);

  // ASSEMBLE INTO FRONTAL
  HIPO_CLOCK_START(2);
  // the columns of the contribution that go into the frontal come first
  Int frontal_cols = 0;
  while (frontal_cols < child_clique_size &&
         relind[frontal_cols] < sn_size_)
    ++frontal_cols;

  // assemble columns [c0, c1) of the contribution into the frontal; each
  // column writes a distinct column of the frontal
  auto assemble_cols = [&](Int c0, Int c1) {
    for (Int col = c0; col < c1; ++col) {
      // relative index of column in the frontal matrix
      const Int col_f = relind[col];

      // column col of the child: its block of columns, and row 0 (virtual)
      const Int block_child_id = col / nb_;
      const Int jb_child =
          std::min(nb_, child_clique_size - nb_ * block_child_id);
      const Int64 x_col = child_block_start[block_child_id] +
                          (col - block_child_id * nb_) -
                          (Int64)jb_child * (block_child_id * nb_);

      // column col_f of the frontal, row 0 (virtual)
      const Int block_frontal_id = col_f / nb_;
      const Int ldb = ldf_ - block_frontal_id * nb_;
      const Int64 y_col = diagStart(block_frontal_id) -
                          block_frontal_id * nb_ +
                          (Int64)ldb * (col_f - block_frontal_id * nb_);

      // go through the rows of the contribution of the child, by runs of
      // consecutive rows of the frontal
      Int row = col;
      while (row < child_clique_size) {
        const Int consecutive = consecutive_sums[row];
        const double* x = &child_data[x_col + (Int64)jb_child * row];
        double* y = &frontal_[y_col + relind[row]];
        for (Int k = 0; k < consecutive; ++k) y[k] += x[(Int64)jb_child * k];
        row += consecutive;
      }
    }
  };

  if (FH_opt_.parallel_node && child_clique_size >= kNodeParallelAssembleSize &&
      frontal_cols >= 2 * nb_) {
    const Int col_chunks = (frontal_cols - 1) / nb_ + 1;
    highs::parallel::for_each(
        0, col_chunks,
        [&](Int start, Int end) {
          assemble_cols(start * nb_, std::min(end * nb_, frontal_cols));
        },
        1);
  } else {
    assemble_cols(0, frontal_cols);
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseAssembleChildrenFrontal);

  // ASSEMBLE INTO CLIQUE
  HIPO_CLOCK_START(2);
  if (clique_init_by_child_) {
    assembleCliqueInit(child_data, child_clique_size, child_sn);
    clique_init_by_child_ = false;
  } else {
    assembleClique(child_data, child_clique_size, child_sn);
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseAssembleChildrenClique);
}

void HybridHybridFormatHandler::assembleChildMapped(Int child_sn,
                                                    const double* child_data,
                                                    const int32_t* base,
                                                    const int32_t* stride,
                                                    Int frontal_cols) {
  assembleChildMappedImpl(child_sn, child_data, base, stride, frontal_cols);
}

void HybridHybridFormatHandler::assembleChildMapped(Int child_sn,
                                                    const double* child_data,
                                                    const Int64* base,
                                                    const Int64* stride,
                                                    Int frontal_cols) {
  assembleChildMappedImpl(child_sn, child_data, base, stride, frontal_cols);
}

template <typename Index>
void HybridHybridFormatHandler::assembleChildMappedImpl(
    Int child_sn, const double* child_data, const Index* base,
    const Index* stride, Int frontal_cols) {
  // Same entries and sums as assembleChild: each entry of the frontal and of
  // the clique receives at most one entry of the child, so the order within
  // the child does not change any sum. The child is read once in storage
  // order, by blocks of columns, then by rows. Column cc of the child goes into
  // the frontal (cc < frontal_cols) at base[cc] + row, or into the clique at
  // base[cc] + stride[cc] * row, where row is the relative index of the row of
  // the entry in the front.
  HIPO_CLOCK_CREATE;
  HIPO_CLOCK_START(2);

  const Int cs = S_->ptr(child_sn + 1) - S_->ptr(child_sn) -
                 (S_->snStart(child_sn + 1) - S_->snStart(child_sn));
  const Int* const relind = S_->relindCliqueData(child_sn);
  const Int64* const child_block_start = S_->cliqueBlockStartData(child_sn);
  double* const frontal = frontal_;
  double* const clique = clique_ptr_;

  // The first child of a clique whose memory is not initialised: zeroing the
  // clique and summing gives the same entries as assembleCliqueInit.
  if (clique_init_by_child_) {
    const Int64 size = S_->cliqueSize(sn_);
    if (size > 0) std::memset(clique, 0, size * sizeof(double));
    clique_init_by_child_ = false;
  }

  auto assemble_block = [&](Int b) {
    const Int r0 = b * nb_;
    const Int jb = std::min(nb_, cs - r0);
    const Int nf_block = std::max((Int)0, std::min(jb, frontal_cols - r0));
    const Index* const bb = base + r0;
    const Index* const sb = stride + r0;
    const double* x = child_data + child_block_start[b];
    // diagonal block: row r has r - r0 + 1 entries
    const Int r_diag_end = r0 + jb;
    for (Int r = r0; r < r_diag_end; ++r, x += jb) {
      const Int64 row = relind[r];
      const Int len = r - r0 + 1;
      const Int nf = std::min(len, nf_block);
      for (Int k = 0; k < nf; ++k) frontal[bb[k] + row] += x[k];
      for (Int k = nf; k < len; ++k) clique[bb[k] + sb[k] * row] += x[k];
    }
    // rows below the diagonal block: jb entries each
    for (Int r = r_diag_end; r < cs; ++r, x += jb) {
      const Int64 row = relind[r];
      for (Int k = 0; k < nf_block; ++k) frontal[bb[k] + row] += x[k];
      for (Int k = nf_block; k < jb; ++k) clique[bb[k] + sb[k] * row] += x[k];
    }
  };

  // each block of columns of the child writes distinct columns of the frontal
  // and of the clique
  const Int blocks = cs > 0 ? (cs - 1) / nb_ + 1 : 0;
  if (FH_opt_.parallel_node && cs >= kNodeParallelAssembleSize) {
    highs::parallel::for_each(
        0, blocks,
        [&](Int start, Int end) {
          for (Int b = start; b < end; ++b) assemble_block(b);
        },
        1);
  } else {
    for (Int b = 0; b < blocks; ++b) assemble_block(b);
  }

  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseAssembleChildrenClique);
}

void HybridHybridFormatHandler::extremeEntries() {
#ifdef HIPO_COLLECT_EXPENSIVE_DATA
  double minD = 1e100;
  double maxD = 0.0;
  double minoffD = 1e100;
  double maxoffD = 0.0;

  // number of blocks of columns
  const Int n_blocks = (sn_size_ - 1) / nb_ + 1;

  // index to access frontal
  Int64 index{};

  // go through blocks of columns for this supernode
  for (Int j = 0; j < n_blocks; ++j) {
    // number of columns in the block
    const Int jb = std::min(nb_, sn_size_ - nb_ * j);

    for (Int k = 0; k < jb; ++k) {
      // off diagonal entries
      for (Int i = 0; i < k; ++i) {
        if (frontal_[index] != 0.0) {
          minoffD = std::min(minoffD, std::abs(frontal_[index]));
          maxoffD = std::max(maxoffD, std::abs(frontal_[index]));
        }
        index++;
      }

      // diagonal entry
      minD = std::min(minD, std::abs(1.0 / frontal_[index]));
      maxD = std::max(maxD, std::abs(1.0 / frontal_[index]));

      index += jb - k;
    }

    const Int64 entries_left = (Int64)(ldf_ - nb_ * j - jb) * jb;

    for (Int64 i = 0; i < entries_left; ++i) {
      if (frontal_[index] != 0.0) {
        minoffD = std::min(minoffD, std::abs(frontal_[index]));
        maxoffD = std::max(maxoffD, std::abs(frontal_[index]));
      }
      index++;
    }
  }

  data_.setExtremeEntries(minD, maxD, minoffD, maxoffD);
#endif
}

}  // namespace hipo