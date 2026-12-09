#include "Factorise.h"

#include <algorithm>
#include <fstream>
#include <limits>

#include "DataCollector.h"
#include "FactorHighsSettings.h"
#include "FormatHandler.h"
#include "HybridHybridFormatHandler.h"
#include "ReturnValues.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "parallel/HighsParallel.h"

namespace hipo {

// Build the permuted matrix pattern and the map from input positions to
// permuted positions. The input values are replaced by their positions, so that
// the same permute-and-sort code gives the map.
static void buildPermutedMatrix(PermutedMatrix& pm, const Symbolic& S, Int n,
                                Int nz_in, const Int* rowsM, const Int* ptrM,
                                bool one_indexing, Int64 pattern_id) {
  pm.valid = false;
  pm.S = &S;
  pm.one_indexing = one_indexing;
  pm.n = n;
  pm.nz_in = nz_in;
  pm.pattern_id = pattern_id;
  if (pattern_id == 0) {
    pm.in_ptr.assign(ptrM, ptrM + n + 1);
    pm.in_rows.assign(rowsM, rowsM + nz_in);
  } else {
    std::vector<Int>().swap(pm.in_ptr);
    std::vector<Int>().swap(pm.in_rows);
  }
  pm.in_iperm = S.iperm();

  std::vector<Int> ptr(ptrM, ptrM + n + 1);
  std::vector<Int> rows(rowsM, rowsM + nz_in);

  // adjust data if one-based indexing is used
  if (one_indexing) {
    for (Int& i : rows) --i;
    for (Int& i : ptr) --i;
  }

  std::vector<double> idx(nz_in);
  for (Int k = 0; k < nz_in; ++k) idx[k] = k;

  // This also removes any entry not in the lower triangle.
  permuteSym(S.iperm(), ptr, rows, idx, true);

  const Int nz = ptr.back();

  // Double transpose to sort columns
  std::vector<Int> temp_ptr(n + 1);
  std::vector<Int> temp_rows(nz);
  std::vector<double> temp_val(nz);
  transpose(ptr, rows, idx, temp_ptr, temp_rows, temp_val);
  pm.ptr.assign(n + 1, 0);
  std::vector<Int> pm_rows(nz);
  idx.assign(nz, 0.0);
  transpose(temp_ptr, temp_rows, temp_val, pm.ptr, pm_rows, idx);
  freeVector(temp_ptr);
  freeVector(temp_rows);
  freeVector(temp_val);

  pm.src.assign(nz, 0);
  for (Int p = 0; p < nz; ++p) pm.src[p] = static_cast<Int>(idx[p]);

  // input positions of the strictly lower entries by row, in increasing column
  pm.tptr.assign(n + 1, 0);
  for (Int col = 0; col < n; ++col)
    for (Int el = pm.ptr[col]; el < pm.ptr[col + 1]; ++el)
      if (pm_rows[el] != col) ++pm.tptr[pm_rows[el] + 1];
  for (Int i = 0; i < n; ++i) pm.tptr[i + 1] += pm.tptr[i];
  pm.tsrc.assign(pm.tptr[n], 0);
  std::vector<Int> next(pm.tptr.begin(), pm.tptr.end() - 1);
  for (Int col = 0; col < n; ++col)
    for (Int el = pm.ptr[col]; el < pm.ptr[col + 1]; ++el)
      if (pm_rows[el] != col) pm.tsrc[next[pm_rows[el]]++] = pm.src[el];

  pm.valid = true;
  pm.maps_valid = false;
}

// Assembly maps (see PermutedMatrix). They reproduce the index computations of
// HybridHybridFormatHandler::assembleChild and assembleClique.
static void buildAssemblyMaps(PermutedMatrix& pm, const Symbolic& S, Int nb) {
  const Int sn_count = S.sn();
  auto diagStart = [nb](Int64 ldf, Int64 j) {
    return (Int64)nb * (j * ldf - (Int64)nb * j * (j - 1) / 2);
  };

  pm.sn_mapped.assign(sn_count, 0);
  for (Int sn = 0; sn < sn_count; ++sn)
    pm.sn_mapped[sn] = 1;

  pm.child_start.assign(sn_count + 1, 0);
  pm.child_frontal_cols.assign(sn_count, 0);
  for (Int sn = 0; sn < sn_count; ++sn) {
    const Int parent = S.snParent(sn);
    Int64 cols = 0;
    if (parent != -1 && pm.sn_mapped[parent])
      cols = S.ptr(sn + 1) - S.ptr(sn) - (S.snStart(sn + 1) - S.snStart(sn));
    pm.child_start[sn + 1] = pm.child_start[sn] + cols;
  }
  pm.child_base64.assign(pm.child_start[sn_count], 0);
  pm.child_stride64.assign(pm.child_start[sn_count], 0);
  // whether every offset base + stride * row (0 <= row < ldf of the parent)
  // fits in int32
  bool fits32 = true;
  auto fits = [](Int64 v) {
    return v >= std::numeric_limits<int32_t>::min() &&
           v <= std::numeric_limits<int32_t>::max();
  };
  for (Int sn = 0; sn < sn_count; ++sn) {
    const Int64 start = pm.child_start[sn];
    const Int cs = (Int)(pm.child_start[sn + 1] - start);
    if (cs == 0) continue;
    const Int parent = S.snParent(sn);
    const Int p_size = S.snStart(parent + 1) - S.snStart(parent);
    const Int64 p_ldf = S.ptr(parent + 1) - S.ptr(parent);
    const Int p_ldc = (Int)p_ldf - p_size;
    const Int* relind = S.relindCliqueData(sn);
    const Int64* bsc = S.cliqueBlockStartData(parent);
    Int frontal_cols = 0;
    for (Int cc = 0; cc < cs; ++cc) {
      const Int rel = relind[cc];
      Int64 base;
      Int64 stride;
      if (rel < p_size) {
        // column rel of the frontal, row 0 (virtual)
        ++frontal_cols;
        const Int bf = rel / nb;
        const Int64 ldb = p_ldf - bf * nb;
        base = diagStart(p_ldf, bf) - bf * nb + ldb * (rel - bf * nb);
        stride = 1;
      } else {
        // column rel - p_size of the clique, row 0 (virtual) in front indices
        const Int colc = rel - p_size;
        const Int pb = colc / nb;
        const Int jbc = std::min(nb, p_ldc - nb * pb);
        base = bsc[pb] + (colc - pb * nb) - (Int64)jbc * (pb * nb + p_size);
        stride = jbc;
      }
      pm.child_base64[start + cc] = base;
      pm.child_stride64[start + cc] = stride;
      if (!fits(base) || !fits(stride) || !fits(base + stride * (p_ldf - 1)))
        fits32 = false;
    }
    pm.child_frontal_cols[sn] = frontal_cols;
  }

  pm.maps_wide = !fits32;
  if (fits32) {
    pm.child_base.assign(pm.child_base64.begin(), pm.child_base64.end());
    pm.child_stride.assign(pm.child_stride64.begin(), pm.child_stride64.end());
    std::vector<Int64>().swap(pm.child_base64);
    std::vector<Int64>().swap(pm.child_stride64);
  } else {
    std::vector<int32_t>().swap(pm.child_base);
    std::vector<int32_t>().swap(pm.child_stride);
  }

  pm.maps_nb = nb;
  pm.maps_valid = true;
}

static bool permutedMatrixMatches(const PermutedMatrix& pm, const Symbolic& S,
                                  Int n, Int nz_in, const Int* rowsM,
                                  const Int* ptrM, bool one_indexing,
                                  Int64 pattern_id, bool parallel) {
  if (!(pm.valid && pm.S == &S && pm.one_indexing == one_indexing &&
        pm.n == n && pm.nz_in == nz_in && pm.pattern_id == pattern_id &&
        pm.in_iperm == S.iperm()))
    return false;
  // A pattern identified by id is the same pattern as long as the id is.
  if (pattern_id != 0) return true;
  if (!(static_cast<Int>(pm.in_ptr.size()) == n + 1 &&
        static_cast<Int>(pm.in_rows.size()) == nz_in &&
        std::equal(pm.in_ptr.begin(), pm.in_ptr.end(), ptrM)))
    return false;
  std::atomic<bool> equal{true};
  parallelBlocks(parallel, nz_in, [&](Int64 begin, Int64 end) {
    if (!std::equal(pm.in_rows.begin() + begin, pm.in_rows.begin() + end,
                    rowsM + begin))
      equal.store(false, std::memory_order_relaxed);
  });
  return equal.load(std::memory_order_relaxed);
}

Factorise::Factorise(const Symbolic& S, Int n, Int nz, const Int* rowsM,
                     const Int* ptrM, const double* valM,
                     const FHoptions& FH_opt, const Logger* logger,
                     DataCollector& data,
                     SnColumns& sn_columns,
                     CliqueStack* stack, PermutedMatrix& pm,
                     Int64 pattern_id)
    : pm_{pm},
      ptrM_{pm.ptr},
      valM_{valM},
      S_{S},
      first_child_{S.firstChild()},
      next_child_{S.nextChild()},
      first_child_reverse_{S.firstChildReverse()},
      next_child_reverse_{S.nextChildReverse()},
      sn_columns_{sn_columns},
      logger_{logger},
      data_{data},
      FH_opt_{FH_opt},
      stack_{stack} {
  // Input the symmetric matrix to be factorised in CSC format and the symbolic
  // factorisation coming from Analyse.
  // Only the lower triangular part of the matrix is used.
  // Diagonal entries must be stored for each column, even if zero.

  n_ = n;

  if (n_ != S_.size()) {
    if (logger_)
      logger_->printInfo(
          "Matrix provided to Factorise has size incompatible with symbolic "
          "object.\n");
    return;
  }

  // The work below is proportional to the size of the matrix and is done
  // before every factorisation. When the tree is processed in parallel, split
  // it into blocks of independent entries (columns), so that the results are
  // identical to the serial loops.
  const bool parallel = FH_opt_.parallel_tree || FH_opt_.parallel_subtrees;

  // The permuted matrix has fixed pattern. Build it the first time; its values
  // are read from the input through src.
  if (!permutedMatrixMatches(pm_, S_, n, nz, rowsM, ptrM, FH_opt_.one_indexing,
                             pattern_id, parallel))
    buildPermutedMatrix(pm_, S_, n, nz, rowsM, ptrM, FH_opt_.one_indexing,
                        pattern_id);

  maps_ = FH_opt_.assembly_maps;
  if (maps_ && !(pm_.maps_valid && pm_.maps_nb == FH_opt_.nb))
    buildAssemblyMaps(pm_, S_, FH_opt_.nb);

  nzM_ = ptrM_.back();

  // In one pass over the columns: the largest and smallest diagonal entry in
  // absolute value and the one norm of column col of M. The one norm sums the
  // strictly lower entries of row col (in increasing order of column, read
  // from the input), then the entries of column col (in their order), as the
  // column-wise accumulation would. Only the largest column norm is kept: it
  // is taken as std::max_element over all columns would (the first column, or
  // the first strictly larger one after it).
  const Int n_blocks =
      std::max((Int)1, (Int)((n_ + kParallelBlockSize - 1) / kParallelBlockSize));
  std::vector<double> block_max(n_blocks, 0.0);
  std::vector<double> block_min(n_blocks, kHighsInf);
  std::vector<double> block_norm(n_blocks, -kHighsInf);
  parallelBlocks(parallel, n_, [&](Int64 begin, Int64 end) {
    const Int64 block = begin / kParallelBlockSize;
    double max_diag = 0.0;
    double min_diag = kHighsInf;
    double max_norm = -kHighsInf;
    bool first_col = begin == 0;
    for (Int col = begin; col < end; ++col) {
      double norm = 0.0;
      for (Int p = pm_.tptr[col]; p < pm_.tptr[col + 1]; ++p)
        norm += std::abs(valM[pm_.tsrc[p]]);
      for (Int el = ptrM_[col]; el < ptrM_[col + 1]; ++el)
        norm += std::abs(valM[pm_.src[el]]);
      if (first_col) {
        max_norm = norm;
        first_col = false;
      } else if (max_norm < norm) {
        max_norm = norm;
      }

      const double diag = std::abs(valM[pm_.src[ptrM_[col]]]);
      max_diag = std::max(max_diag, diag);
      min_diag = std::min(min_diag, diag);
    }
    block_max[block] = max_diag;
    block_min[block] = min_diag;
    block_norm[block] = max_norm;
  });
  max_diag_ = 0.0;
  min_diag_ = kHighsInf;
  for (Int block = 0; block < n_blocks; ++block) {
    max_diag_ = std::max(max_diag_, block_max[block]);
    min_diag_ = std::min(min_diag_, block_min[block]);
  }
  M_norm1_ = n_ > 0 ? block_norm[0] : 0.0;
  for (Int block = 1; block < n_blocks; ++block)
    if (M_norm1_ < block_norm[block]) M_norm1_ = block_norm[block];

  data_.setNorms(M_norm1_, max_diag_);
}

void Factorise::processSubtree(Int root) {
  // Process the subtree rooted at root serially, using a local CliqueStack.
  // The clique of root is not put on the stack, because it is used by tasks
  // outside of this subtree.

  CliqueStack stack;
  stack.init(S_.stackSubtree(root));

  for (Int sn = S_.firstDesc(root); sn <= root; ++sn) {
    processSupernode(sn, &stack, root);
    if (flag_stop_.load(std::memory_order_relaxed)) return;
  }
}

void Factorise::processSupernode(Int sn, CliqueStack* st, Int subtree_root) {
  // Assemble frontal matrix for supernode sn, perform partial factorisation and
  // store the result.

  highs::parallel::TaskGroup tg;
  HIPO_CLOCK_CREATE;

  // Cliques of children are found in schur_contribution_ if the tree is
  // processed in parallel, in the CliqueStack otherwise.
  const bool serial = st != nullptr;
  const bool parallel = !serial;
  // The clique of the supernode is stored in the CliqueStack, unless it is the
  // root of a serial subtree.
  const bool clique_on_stack = serial && sn != subtree_root;

  if (flag_stop_.load(std::memory_order_relaxed)) return;
  // Called from parallel tasks, so the stop callback must be thread safe
  if (FH_opt_.stopRequested()) {
    flag_stop_.store(true, std::memory_order_relaxed);
    return;
  }

  if (parallel && serial_root_ && !serial_root_->empty() &&
      (*serial_root_)[sn]) {
    processSubtree(sn);
    return;
  }

  // With many children, spawning one task per child in a loop would fill the
  // task deque of this thread (beyond its capacity the remaining spawns run
  // inline, i.e. serially). The children are then processed with a recursive
  // split instead, and all of them are finished before any is assembled.
  bool children_done = false;
  if (parallel) {
    Int num_children = 0;
    for (Int c = first_child_[sn]; c != -1; c = next_child_[c]) {
      if (++num_children > kTreeMaxSpawnChildren) break;
    }

    if (num_children > kTreeMaxSpawnChildren) {
      std::vector<Int> children;
      for (Int c = first_child_[sn]; c != -1; c = next_child_[c])
        children.push_back(c);
      highs::parallel::for_each(
          0, (Int)children.size(), [&](Int begin, Int end) {
            for (Int i = begin; i < end; ++i) processSupernode(children[i]);
          });
      children_done = true;
    } else {
      // spawn children of this supernode in forward order
      Int child_to_spawn = first_child_[sn];
      while (child_to_spawn != -1) {
        tg.spawn([=]() { processSupernode(child_to_spawn); });
        child_to_spawn = next_child_[child_to_spawn];
      }

      // wait for first child to finish, before starting the parent (if there
      // is a first child)
      if (first_child_[sn] != -1) tg.sync();

      // Wait for the other children as well, before the frontal matrix of sn
      // takes scratch space: a child that runs inline in a sync would
      // otherwise stack its own scratch frontal on top of the one of sn, all
      // the way down the tree. The children are still assembled in the same
      // order.
      for (Int i = 1; i < num_children; ++i) tg.sync();
      children_done = true;
    }
  }

  // ===================================================
  // Supernode information
  // ===================================================
  HIPO_CLOCK_START(2);
  // first and last+1 column of the supernodes
  const Int sn_begin = S_.snStart(sn);
  const Int sn_end = S_.snStart(sn + 1);
  const Int sn_size = sn_end - sn_begin;

  // When the tree is processed in serial, use CliqueStack to store the cliques.
  // Otherwise, use local storage in FormatHandler.
  double* clique_ptr = nullptr;
  // A clique on the stack is zeroed only if sn has no children. Otherwise the
  // first child assembled writes every entry of the clique (see
  // HybridHybridFormatHandler::assembleCliqueInit).
  const bool clique_init_by_child =
      clique_on_stack && first_child_reverse_[sn] != -1;
  if (clique_on_stack) {
    bool reallocation = false;
    clique_ptr = st->setup(S_.cliqueSize(sn), sn_on_top_[sn],
                           !clique_init_by_child, reallocation);
    if (reallocation && logger_)
      logger_->printInfo("Reallocation of CliqueStack\n");
  }

  // The frontal matrix is factorised in full in scratch space of this thread,
  // then the stored columns keep only the lower triangle of its diagonal
  // blocks. A supernode of one column has nothing to drop: it is factorised
  // in place.
  const Int ldf = (Int)(S_.ptr(sn + 1) - S_.ptr(sn));
  const bool use_scratch = sn_size > 1;
  struct ScratchFrontal {
    SnColumns& cols;
    Int thread = 0;
    Int64 size = 0;
    double* ptr = nullptr;
    explicit ScratchFrontal(SnColumns& c) : cols(c) {}
    ~ScratchFrontal() {
      if (ptr) cols.popScratch(thread, size);
    }
  } scratch(sn_columns_);
  if (use_scratch) {
    if (FH_opt_.parallel_tree || FH_opt_.parallel_subtrees)
      scratch.thread = highs::parallel::thread_num();
    scratch.size =
        HybridHybridFormatHandler::frontalSize(ldf, sn_size, FH_opt_.nb) +
        extra_space_frontal;
    scratch.ptr = sn_columns_.pushScratch(scratch.thread, scratch.size);
  }

  // initialise the format handler
  // this also allocates space for the frontal matrix and schur complement
  HybridHybridFormatHandler FH_obj(S_, sn, data_,
                                   use_scratch ? scratch.ptr : sn_columns_[sn],
                                   clique_ptr,
                                   FH_opt_, total_reg_.data(),
                                   swaps_.data() + sn_begin,
                                   pivot_2x2_.data() + sn_begin,
                                   clique_init_by_child);
  FormatHandler* FH = &FH_obj;

  HIPO_CLOCK_STOP(2, data_, kTimeFactorisePrepare);

  // ===================================================
  // Assemble original matrix M into frontal
  // ===================================================
  HIPO_CLOCK_START(2);
  // j is relative column index in the frontal matrix
  for (Int j = 0; j < sn_size; ++j) {
    // column index in the original matrix
    const Int col = sn_begin + j;

    // go through the column
    for (Int el = ptrM_[col]; el < ptrM_[col + 1]; ++el) {
      // relative row index in the frontal matrix
      const Int i = S_.relindCols(el);

      FH->assembleFrontal(i, j, valM_[pm_.src[el]]);
    }
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseAssembleOriginal);

  // ===================================================
  // Assemble frontal matrices of children
  // ===================================================
  // small fronts, serial or parallel mode, use the assembly maps
  const bool use_maps = maps_ && pm_.sn_mapped[sn];
  Int child_sn = first_child_reverse_[sn];
  while (child_sn != -1) {
    // Child contribution is found:
    // - in cliquestack, if we are processing the tree in serial.
    // - in schur_contribution_ if we are processing the tree in parallel.
    // Children are always summed from last to first.

    const double* child_clique;

    if (parallel) {
      // sync with spawned child, apart from the first one
      if (!children_done && child_sn != first_child_reverse_[sn]) tg.sync();

      if (flag_stop_.load(std::memory_order_relaxed)) return;

      TSAN_ANNOTATE_HAPPENS_AFTER(&schur_contribution_[child_sn]);

      child_clique = schur_contribution_[child_sn].data();

      if (!child_clique) {
        if (logger_)
          logger_->printInfo("Missing child supernode contribution\n");
        flag_stop_.store(true, std::memory_order_relaxed);
        return;
      }
    } else if (subtree_cliques_ && (*serial_root_)[child_sn]) {
      // root of a subtree processed in parallel before
      child_clique = schur_contribution_[child_sn].data();
      if (!child_clique) {
        if (logger_)
          logger_->printInfo("Missing child supernode contribution\n");
        flag_stop_.store(true, std::memory_order_relaxed);
        return;
      }
    } else {
      Int child;
      child_clique = st->getChild(child);
      assert(child == child_sn);
    }

    if (use_maps) {
      const Int64 start = pm_.child_start[child_sn];
      if (pm_.maps_wide)
        FH_obj.assembleChildMapped(child_sn, child_clique,
                                   pm_.child_base64.data() + start,
                                   pm_.child_stride64.data() + start,
                                   pm_.child_frontal_cols[child_sn]);
      else
        FH_obj.assembleChildMapped(child_sn, child_clique,
                                   pm_.child_base.data() + start,
                                   pm_.child_stride.data() + start,
                                   pm_.child_frontal_cols[child_sn]);
    } else {
      FH->assembleChild(child_sn, child_clique);
    }

    // Schur contribution of the child is no longer needed
    if (parallel || (subtree_cliques_ && (*serial_root_)[child_sn])) {
      freeVector(schur_contribution_[child_sn]);
    } else {
      st->popChild();
    }

    // move on to the next child
    child_sn = next_child_reverse_[child_sn];
  }

  if (flag_stop_.load(std::memory_order_relaxed)) return;

  // ===================================================
  // Partial factorisation
  // ===================================================
  HIPO_CLOCK_START(2);
  // threshold for regularisation
  // const double reg_thresh = max_diag_ * kDynamicDiagCoeff;
  const double reg_thresh = M_norm1_ * kDynamicDiagCoeff;

  if (Int flag = FH->denseFactorise(reg_thresh)) {
    flag_stop_.store(true, std::memory_order_relaxed);

    if (logger_ && flag == kRetInvalidInput)
      logger_->printInfo("DenseFact: invalid input\n");
    else if (logger_ && flag == kRetInvalidPivot)
      logger_->printInfo("DenseFact: invalid pivot\n");

    return;
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseDenseFact);

  if (FH_opt_.pivoting) {
    // which blocks of columns of sn require swaps, while swaps_[sn] is hot
    const Int nb = FH_opt_.nb;
    const Int n_blocks = (sn_size - 1) / nb + 1;
    char* any_swaps = any_swaps_.data() + sn_begin;
    const Int* swaps = swaps_.data() + sn_begin;
    std::fill_n(any_swaps, n_blocks, 0);
    for (Int j = 0; j < n_blocks; ++j) {
      const Int jb = std::min(nb, sn_size - nb * j);
      for (Int i = 0; i < jb; ++i) {
        if (swaps[nb * j + i] != i) {
          any_swaps[j] = 1;
          break;
        }
      }
    }
  }

  HIPO_CLOCK_START(2);
  // compute largest elements in factorisation
  FH->extremeEntries();

  // terminate the format handler
  FH->terminate(schur_contribution_[sn]);

  if (use_scratch)
    HybridHybridFormatHandler::packFrontal(scratch.ptr, sn_columns_[sn], ldf,
                                           sn_size, FH_opt_.nb);

  if (clique_on_stack) st->pushWork(sn);

  TSAN_ANNOTATE_HAPPENS_BEFORE(&schur_contribution_[sn]);

  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseTerminate);
}

void Factorise::processTreeSerial() {
  if (!stack_) {
    // processing the tree in serial requires a CliqueStack
    flag_stop_.store(true, std::memory_order_relaxed);
    return;
  }
  // reset the stack (it keeps its memory from previous factorisations)
  stack_->init(S_.maxStackSize());
  for (Int sn = 0; sn < S_.sn(); ++sn) {
    processSupernode(sn, stack_);
  }
}

void Factorise::processTreeParallel() {
  serial_root_ = &S_.serialRoots(highs::parallel::num_threads());

  // The roots are processed with a recursive split (a forest may have far more
  // roots than the task deque of one thread can hold; spawning them in a loop
  // would run all but the first few thousand serially).
  std::vector<Int> roots;
  for (Int sn = 0; sn < S_.sn(); ++sn) {
    if (S_.snParent(sn) == -1) roots.push_back(sn);
  }
  if ((Int)roots.size() > kTreeMaxSpawnChildren) {
    highs::parallel::for_each(0, (Int)roots.size(), [&](Int begin, Int end) {
      for (Int i = begin; i < end; ++i) processSupernode(roots[i]);
    });
  } else {
    highs::parallel::TaskGroup tg;
    for (Int sn : roots) tg.spawn([=]() { processSupernode(sn); });
    tg.taskWait();
  }
}

void Factorise::processTreeSubtrees() {
  // The tree is not processed in parallel (its critical path is long), but the
  // subtrees below the cutoff are independent of each other and of the rest of
  // the tree: process them in parallel first, each serially with its own stack
  // (as with the tree in parallel), leaving the clique of each subtree root in
  // schur_contribution_. Then process the remaining supernodes serially with
  // the CliqueStack, in the same order as processTreeSerial. Every supernode
  // does the same operations in the same order as in processTreeSerial.
  const std::vector<char>& serial_root =
      S_.serialRoots(highs::parallel::num_threads());
  if (serial_root.empty() || !stack_) {
    processTreeSerial();
    return;
  }
  serial_root_ = &serial_root;

  std::vector<Int> roots;
  for (Int sn = 0; sn < S_.sn(); ++sn)
    if (serial_root[sn]) roots.push_back(sn);
  highs::parallel::for_each(0, (Int)roots.size(), [&](Int begin, Int end) {
    for (Int i = begin; i < end; ++i) processSubtree(roots[i]);
  });
  if (flag_stop_.load(std::memory_order_relaxed)) return;

  subtree_cliques_ = true;
  stack_->init(S_.maxStackSize());
  // the subtrees are contiguous ranges of supernodes ending in their root
  Int next = 0;
  for (Int root : roots) {
    for (Int sn = next; sn < S_.firstDesc(root); ++sn) {
      processSupernode(sn, stack_);
      if (flag_stop_.load(std::memory_order_relaxed)) return;
    }
    next = root + 1;
  }
  for (Int sn = next; sn < S_.sn(); ++sn) {
    processSupernode(sn, stack_);
    if (flag_stop_.load(std::memory_order_relaxed)) return;
  }
}

bool Factorise::run(Numeric& num) {
  HIPO_CLOCK_CREATE;

  // Reuse the memory of the previous factorisation held by num (if any): the
  // per-supernode swaps and 2x2 pivots are rewritten (and zeroed) in place by
  // each supernode, total_reg is zeroed here, so the values are the same as
  // with fresh vectors.
  total_reg_ = std::move(num.total_reg_);
  swaps_ = std::move(num.swaps_);
  pivot_2x2_ = std::move(num.pivot_2x2_);
  any_swaps_ = std::move(num.any_swaps_);
  schur_contribution_ = std::move(num.schur_contribution_);

  total_reg_.assign(n_, 0.0);

  // allocate space
  schur_contribution_.resize(S_.sn());
  swaps_.resize(n_);
  pivot_2x2_.resize(n_);
  if (FH_opt_.pivoting) any_swaps_.resize(n_);

  // Layout of the factor: the frontal matrix of each supernode, one after the
  // other. The buffer is allocated only the first time, then sn_columns_
  // reuses the memory of previous factorisations.
  {
    std::vector<Int64> start(S_.sn() + 1);
    start[0] = 0;
    for (Int sn = 0; sn < S_.sn(); ++sn) {
      const Int sn_size = S_.snStart(sn + 1) - S_.snStart(sn);
      const Int ldf = (Int)(S_.ptr(sn + 1) - S_.ptr(sn));
      start[sn + 1] =
          start[sn] +
          HybridHybridFormatHandler::packedSize(ldf, sn_size, FH_opt_.nb);
    }
    sn_columns_.setLayout(std::move(start), extra_space_frontal);
    // supernodes run as tasks on any thread only with the tree (or its
    // subtrees) in parallel; otherwise they all run on this thread
    const bool sn_tasks = FH_opt_.parallel_tree || FH_opt_.parallel_subtrees;
    sn_columns_.initScratch(sn_tasks ? highs::parallel::num_threads() : 1);
  }

  // parity of the depth of each supernode (parents come after children)
  sn_on_top_.resize(S_.sn());
  for (Int sn = S_.sn() - 1; sn >= 0; --sn) {
    const Int parent = S_.snParent(sn);
    sn_on_top_[sn] = parent == -1 ? 0 : !sn_on_top_[parent];
  }

  if (FH_opt_.parallel_tree) {
    // Owners waiting on stolen children (e.g. the for_each over the children
    // of a wide node) keep stealing instead of sleeping: the waits near the
    // top of the tree are long chains, and sleeping owners leave cores idle.
    HighsTaskExecutor::NoSleepScope no_sleep;
    processTreeParallel();
  } else if (FH_opt_.parallel_subtrees) {
    HighsTaskExecutor::NoSleepScope no_sleep;
    processTreeSubtrees();
  } else {
    processTreeSerial();
  }

  if (flag_stop_.load(std::memory_order_relaxed)) {
    // give the memory back, so that num keeps vectors of the right shape
    num.total_reg_ = std::move(total_reg_);
    num.swaps_ = std::move(swaps_);
    num.pivot_2x2_ = std::move(pivot_2x2_);
    num.any_swaps_ = std::move(any_swaps_);
    num.any_swaps_ready_ = false;
    // contributions left by the interrupted factorisation are not needed
    for (std::vector<double>& clique : schur_contribution_) freeVector(clique);
    num.schur_contribution_ = std::move(schur_contribution_);
    return true;
  }

  // permuteVector(total_reg_, S_.iperm()), into the buffer kept in num
  {
    std::vector<double> permuted = std::move(num.total_reg_scratch_);
    permuted.resize(n_);
    const Int* iperm = S_.iperm().data();
    const double* reg = total_reg_.data();
    double* out = permuted.data();
    parallelBlocks(FH_opt_.parallel_tree || FH_opt_.parallel_subtrees, n_,
                   [&](Int64 begin, Int64 end) {
      for (Int64 i = begin; i < end; ++i) out[i] = reg[iperm[i]];
    });
    num.total_reg_scratch_ = std::move(total_reg_);
    total_reg_ = std::move(permuted);
  }

  // move factorisation to numerical object
  num.S_ = &S_;
  num.sn_columns_ = &sn_columns_;
  num.total_reg_ = std::move(total_reg_);
  num.swaps_ = std::move(swaps_);
  num.pivot_2x2_ = std::move(pivot_2x2_);
  num.any_swaps_ = std::move(any_swaps_);
  num.any_swaps_ready_ = FH_opt_.pivoting;
  // every contribution was freed when its parent assembled it (roots have no
  // contribution), so the vector holds only empty entries
  num.schur_contribution_ = std::move(schur_contribution_);
  num.data_ = &data_;
  num.options_ = &FH_opt_;

  if (num.prepare()) return true;

  HIPO_CLOCK_STOP(1, data_, kTimeFactorise);

  return false;
}

}  // namespace hipo
