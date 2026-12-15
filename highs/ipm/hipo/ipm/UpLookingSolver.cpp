#include "UpLookingSolver.h"

#include <cstdio>
#include <cstring>
#include <thread>

#include "parallel/HighsSpinMutex.h"
#include "HighsExternalApi.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"

namespace hipo {

UpLookingSolver::UpLookingSolver(KktMatrix& kkt, Info& info, IpmData& data,
                                 const Regularisation& regul,
                                 const Model& model, const Control& control)
    : kkt_{kkt},
      ptr_{kkt_.isNE() ? kkt_.ptrNE : kkt_.ptrAS},
      rows_{kkt_.isNE() ? kkt_.rowsNE : kkt_.rowsAS},
      val_{kkt_.isNE() ? kkt_.valNE : kkt_.valAS},
      n_{static_cast<Int>(ptr_.size() - 1)},
      info_{info},
      data_{data},
      regul_{regul},
      model_{model},
      control_{control} {}

void UpLookingSolver::etreeAndCounts(const std::vector<Int>& ptr,
                                     const std::vector<Int>& rows,
                                     std::vector<Int64>& colcount) {
  // compute elimination tree and column counts
  parent_.resize(n_);
  colcount.resize(n_);
  std::vector<Int> work(n_);
  HighsExtras::qdldl::etree(n_, ptr.data(), rows.data(), parent_.data(),
                            colcount.data(), work.data());
}

Int UpLookingSolver::setup() {
  // KktMatrix stores lower triangle, unpermuted.
  // Transform it into upper triangle and permute it.
  // Carry the position of each entry in val_ through transpose and
  // permuteSym, to build a map that is reused at every factorisation.
  {
    std::vector<double> idx(rows_.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<double>(i);
    ptrT_.assign(ptr_.size(), 0);
    rowsT_.assign(rows_.size(), 0);
    valT_.assign(rows_.size(), 0.0);
    transpose(ptr_, rows_, idx, ptrT_, rowsT_, valT_);
    permuteSym(kkt_.iperm(), ptrT_, rowsT_, valT_, false);
    map_.resize(valT_.size());
    for (size_t i = 0; i < valT_.size(); ++i)
      map_[i] = static_cast<Int64>(valT_[i]);
  }

  std::vector<Int64> colcount;
  etreeAndCounts(ptrT_, rowsT_, colcount);

  Int64 nzL{};
  flops_ = 0.0;
  for (Int64 i : colcount) {
    nzL += i;
    flops_ += (i - 1) * (i - 1);
  }

  ptrL_.resize(n_ + 1);
  rowsL_.resize(nzL);
  valL_.resize(nzL);

  counts2Ptr(n_, ptrL_.data(), colcount.data());

  computeRowPatterns(rowwork_);
  buildSchedule(rowwork_);
  buildSolveIndex();

  // Columns c and c+1 share their off-diagonal rows when c+1 is the parent
  // of c and |L(:,c)| == |L(:,c+1)| + 1 (ptrL_ holds the column counts).
  link_.assign(n_, 0);
  for (Int c = 0; c + 1 < n_; ++c)
    if (parent_[c] == c + 1 &&
        ptrL_[c + 1] - ptrL_[c] == ptrL_[c + 2] - ptrL_[c + 1] + 1)
      link_[c] = 1;

  regularisation_.assign(n_, 0.0);

  signs_.assign(n_, 1.0);
  if (kkt_.isAS())
    for (Int i = 0; i < model_.A().num_col_; ++i) signs_[i] = -1.0;
  permuteVectorInverse(signs_, kkt_.iperm());

  return kOk;
}

void UpLookingSolver::computeRowPatterns(std::vector<double>& rowwork) {
  // Sparsity pattern of each row of L, by traversing the row subtree (see
  // ereach in Davis' book). It only depends on the pattern, so it is computed
  // once. Also fills rowsL_.
  std::vector<HighsBool> mark(n_, false);
  std::vector<Int> stack(n_);
  std::vector<Int> revpattern(n_);
  std::vector<Int64> next = ptrL_;

  patptr_.assign(n_ + 1, 0);
  rowwork.assign(n_, 2.0);
  pat_.clear();
  pat_.reserve(rowsL_.size() > static_cast<size_t>(n_)
                   ? rowsL_.size() - static_cast<size_t>(n_)
                   : 0);

  for (Int row = 0; row < n_; ++row) {
    Int rowcount = 0;
    for (Int el = ptrT_[row]; el < ptrT_[row + 1]; ++el) {
      Int i = rowsT_[el];
      Int top = 0;

      assert(i <= row);

      while (i >= 0 && i < row && !mark[i]) {
        mark[i] = true;
        stack[top++] = i;
        i = parent_[i];
      }

      while (top > 0) {
        --top;
        revpattern[rowcount] = stack[top];
        ++rowcount;
      }
    }

    for (Int i = 0; i < rowcount; ++i) {
      const Int col = revpattern[rowcount - 1 - i];
      pat_.push_back(col);
      // inner-loop length of factor() for this entry, plus one
      rowwork[row] += static_cast<double>(next[col] - ptrL_[col]);
      rowsL_[next[col]] = row;
      next[col]++;
      mark[col] = false;
    }
    patptr_[row + 1] = pat_.size();

    rowsL_[next[row]] = row;
    next[row]++;
  }
}

void UpLookingSolver::buildSchedule(const std::vector<double>& rowwork) {
  par_ = false;
  leafroot_.clear();
  subptr_.clear();
  subrows_.clear();
  toprows_.clear();

  const Int threads = highs::parallel::num_threads();
  if (threads <= 1 || n_ < 2) return;

  // work of each subtree; parent_[r] > r
  std::vector<double> subwork(rowwork);
  for (Int r = 0; r < n_; ++r)
    if (parent_[r] >= 0) subwork[parent_[r]] += subwork[r];
  double total = 0.0;
  for (Int r = 0; r < n_; ++r)
    if (parent_[r] < 0) total += subwork[r];
  if (total < kParMinWork) return;

  // Rows whose subtree work exceeds the cutoff form the top region. The
  // cutoff gives tasks of ~1/(64 * threads) of the work, so that subtree
  // tasks can balance between threads.
  const double cutoff = std::max(kParMinCutoff, total / (64.0 * threads));

  std::vector<Int> troot(n_, -1);
  Int num_sub = 0;
  for (Int r = n_ - 1; r >= 0; --r) {
    const Int p = parent_[r];
    if (subwork[r] > cutoff) continue;  // top row
    if (p < 0 || subwork[p] > cutoff) {
      troot[r] = r;
      ++num_sub;
    } else {
      troot[r] = troot[p];
    }
  }

  // subtree tasks, then the top rows in increasing order
  std::vector<Int> task_of_root(n_, -1);
  for (Int r = 0; r < n_; ++r)
    if (troot[r] == r) {
      task_of_root[r] = static_cast<Int>(leafroot_.size());
      leafroot_.push_back(r);
    }
  for (Int r = 0; r < n_; ++r)
    if (subwork[r] > cutoff) toprows_.push_back(r);
  const Int num_top = static_cast<Int>(toprows_.size());
  if (leafroot_.size() + toprows_.size() < 2 || num_top == 0) {
    leafroot_.clear();
    toprows_.clear();
    return;
  }

  // rows of each subtree task, in increasing order (a topological order)
  subptr_.assign(num_sub + 1, 0);
  for (Int r = 0; r < n_; ++r)
    if (troot[r] >= 0) ++subptr_[task_of_root[troot[r]] + 1];
  for (Int i = 0; i < num_sub; ++i) subptr_[i + 1] += subptr_[i];
  subrows_.resize(subptr_[num_sub]);
  {
    std::vector<Int64> pos(subptr_.begin(), subptr_.end() - 1);
    for (Int r = 0; r < n_; ++r)
      if (troot[r] >= 0) subrows_[pos[task_of_root[troot[r]]]++] = r;
  }

  par_ = true;
}

void UpLookingSolver::buildSolveIndex() {
  rcol_.clear();
  pmap_.clear();
  valR_.clear();
  solveleaf_.clear();
  nchild_.clear();
  pending_.reset();
  grpptr_.clear();
  if (!par_) return;

  // Row-major pattern of the off-diagonal entries of L: going through the
  // columns in increasing order, the entries of each row come out sorted.
  const Int64 nzr = patptr_[n_];
  rcol_.resize(nzr);
  {
    std::vector<Int64> pos(patptr_.begin(), patptr_.end() - 1);
    for (Int col = 0; col < n_; ++col)
      for (Int64 el = ptrL_[col] + 1; el < ptrL_[col + 1]; ++el)
        rcol_[pos[rowsL_[el]]++] = col;
  }
  // offset in the sorted row of each entry of pat_ (factorRow order)
  pmap_.resize(nzr);
  {
    std::vector<Int> where(n_);
    for (Int r = 0; r < n_; ++r) {
      for (Int64 k = patptr_[r]; k < patptr_[r + 1]; ++k)
        where[rcol_[k]] = static_cast<Int>(k - patptr_[r]);
      for (Int64 k = patptr_[r]; k < patptr_[r + 1]; ++k)
        pmap_[k] = where[pat_[k]];
    }
  }
  valR_.assign(nzr, 0.0);

  // Solve DAG: the parent of a subtree root or of a top row is a top row (or
  // none). Leaf tasks: the subtree tasks, then the top rows without children.
  nchild_.assign(n_, 0);
  for (Int r = 0; r < n_; ++r)
    if (parent_[r] >= 0) ++nchild_[parent_[r]];
  const Int num_sub = static_cast<Int>(subptr_.size()) - 1;
  solveleaf_.assign(leafroot_.begin(), leafroot_.end());
  for (Int r : toprows_)
    if (nchild_[r] == 0) solveleaf_.push_back(r);
  pending_.reset(new std::atomic<Int>[n_]);

  // Groups of consecutive leaf tasks with at least 1/(64 * threads) of the
  // solve work each, so that many small subtrees do not each pay for a task.
  const Int num_leaf = static_cast<Int>(solveleaf_.size());
  auto rowSolveWork = [&](Int r) {
    return static_cast<double>(patptr_[r + 1] - patptr_[r] + ptrL_[r + 1] -
                               ptrL_[r] + 1);
  };
  std::vector<double> leafwork(num_leaf, 0.0);
  double total = 0.0;
  for (Int t = 0; t < num_leaf; ++t) {
    if (t < num_sub) {
      for (Int64 i = subptr_[t]; i < subptr_[t + 1]; ++i)
        leafwork[t] += rowSolveWork(subrows_[i]);
    } else {
      leafwork[t] = rowSolveWork(solveleaf_[t]);
    }
    total += leafwork[t];
  }
  const double target =
      total / (64.0 * static_cast<double>(highs::parallel::num_threads()));
  grpptr_.push_back(0);
  double acc = 0.0;
  for (Int t = 0; t < num_leaf; ++t) {
    acc += leafwork[t];
    if (acc >= target || t == num_leaf - 1) {
      grpptr_.push_back(t + 1);
      acc = 0.0;
    }
  }
}

template <int kMode>
inline Int64 UpLookingSolver::slot(Int col, Int row) const {
  // Position of the entry of row in column col (the serial next_[col]).
  // kMode 2: wait until every earlier row of col has written its entry, ie
  // until the next free slot of col is the one that belongs to row.
  if (kMode != 2) return next_[col].load(std::memory_order_relaxed);
  Int64 s = next_[col].load(std::memory_order_acquire);
  for (Int spin = 0; rowsL_[s] != row; ++spin) {
    if (spin < kSpinPause)
      HighsSpinMutex::yieldProcessor();
    else
      std::this_thread::yield();
    s = next_[col].load(std::memory_order_acquire);
  }
  return s;
}

template <int kMode>
inline void UpLookingSolver::factorRow(Int row, const double* val,
                                       double* x, double* fy) {
  // One row of the up-looking factorisation. It reads and writes only
  // columns in the etree subtree of row (and next_ of those columns), so rows
  // in disjoint subtrees can run concurrently. x must be zero on entry, and
  // is zero again on exit.
  // kMode 0: serial loop. 1: row of a subtree task (publishes its entries).
  // 2: top row (also waits for the earlier rows of each column it reads).
  constexpr std::memory_order kStore =
      kMode == 0 ? std::memory_order_relaxed : std::memory_order_release;
  const Int* rows = rowsT_.data();
  const Int* pat = pat_.data();

  // ===================================================================
  //  Values of row of L
  // ===================================================================
  // Compute l, by computing L^-1 * b in x, and then multiplying by Dinv

  x[row] = 0.0;
  for (Int el = ptrT_[row]; el < ptrT_[row + 1]; ++el) x[rows[el]] = val[el];
  double d = x[row];
  x[row] = 0.0;

  const Int64 pbegin = patptr_[row];
  const Int64 pend = patptr_[row + 1];
  const char* link = link_.data();
  // row-major copy of the row for the parallel forward solve (if built)
  double* valR = valR_.empty() ? nullptr : valR_.data() + pbegin;
  const Int* pmap = pmap_.data();
  Int64 k = pbegin;
  while (k < pend) {
    const Int col = pat[k];

    // Block of linked columns col, col+1, ..., col+m-1 that are consecutive
    // in the pattern. Their off-diagonal rows so far are the triangle rows
    // col+j+1..col+m-1 followed by the shared rows of column col+m-1.
    Int m = 1;
    while (m < kMaxBlock && k + m < pend && pat[k + m] == col + m &&
           link[col + m - 1])
      ++m;

    if (m == 1) {
      const Int64 nx = slot<kMode>(col, row);
      double value = x[col];
      x[col] = 0.0;
      assert(rowsL_[ptrL_[col]] == col);
      for (Int64 el = ptrL_[col] + 1; el < nx; ++el)
        x[rowsL_[el]] -= valL_[el] * value;

      const double Dinv = valL_[ptrL_[col]];
      valL_[nx] = value * Dinv;
      if (valR) valR[pmap[k]] = valL_[nx];

      d -= value * valL_[nx];
      next_[col].store(nx + 1, kStore);
      ++k;
      continue;
    }

    // Same arithmetic in the same order for every x[i]: the triangle column
    // by column, then the shared rows once, subtracting in column order.
    const Int last = col + m - 1;
    const Int64 nxlast = slot<kMode>(last, row);
    const Int64 nshared = nxlast - ptrL_[last] - 1;
    double v[kMaxBlock];
    const double* L[kMaxBlock];
    for (Int j = 0; j < m; ++j) {
      const Int c = col + j;
      const Int64 base = ptrL_[c];
      const Int64 nx = j == m - 1 ? nxlast : slot<kMode>(c, row);
      assert(nx - base - 1 == m - 1 - j + nshared);
      double value = x[c];
      x[c] = 0.0;
      for (Int t = 1; t < m - j; ++t) {
        assert(rowsL_[base + t] == c + t);
        x[c + t] -= valL_[base + t] * value;
      }
      v[j] = value;
      L[j] = &valL_[base + m - j];

      const double Dinv = valL_[base];
      valL_[nx] = value * Dinv;
      if (valR) valR[pmap[k + j]] = valL_[nx];

      d -= value * valL_[nx];
      next_[c].store(nx + 1, kStore);
    }

    // Four shared rows at a time, so that their dependency chains overlap.
    const Int* srows = &rowsL_[ptrL_[last] + 1];
    Int64 s = 0;
    for (; s + 4 <= nshared; s += 4) {
      double x0 = x[srows[s]];
      double x1 = x[srows[s + 1]];
      double x2 = x[srows[s + 2]];
      double x3 = x[srows[s + 3]];
      for (Int j = 0; j < m; ++j) {
        const double* Lj = L[j] + s;
        const double vj = v[j];
        x0 -= Lj[0] * vj;
        x1 -= Lj[1] * vj;
        x2 -= Lj[2] * vj;
        x3 -= Lj[3] * vj;
      }
      x[srows[s]] = x0;
      x[srows[s + 1]] = x1;
      x[srows[s + 2]] = x2;
      x[srows[s + 3]] = x3;
    }
    for (; s < nshared; ++s) {
      double xi = x[srows[s]];
      for (Int j = 0; j < m; ++j) xi -= L[j][s] * v[j];
      x[srows[s]] = xi;
    }
    k += m;
  }

  // fused forward solve of the first rhs: the gather of the serial column
  // scatter, in increasing column order; every column of the row is
  // factorised (and its fy final) before this row read it
  if (fy) {
    const double* vr = valR_.data();
    const Int* rc = rcol_.data();
    double yr = fy[row];
    for (Int64 kk = pbegin; kk < pend; ++kk) yr -= vr[kk] * fy[rc[kk]];
    fy[row] = yr;
  }

  // diagonal entry
  double old_pivot = d;
  if (signs_[row] > 0)
    d += regul_.dual;
  else
    d -= regul_.primal;

  if (d * signs_[row] < reg_threshold_) {
    d = reg_value_ * signs_[row];
  }

  regularisation_[row] = d - old_pivot;

  valL_[ptrL_[row]] = 1.0 / d;
  next_[row].store(ptrL_[row] + 1, kStore);
}

Int UpLookingSolver::factor(const std::vector<double>& val, double* fy) {
  // Up-looking factorisation.
  // It computes L one row at a time.
  // If the first k rows have been computed, then we already have a
  // factorisation of M(1:k,1:k) = LDL^T (in Matlab notation). The next row of L
  // is [l^T 1], the next element of D is d, and the next row of M is [b^T a]:
  //
  // [ L   ] [D  ] [L^T l] = [ M  b]
  // [l^T 1] [  d] [    1]   [b^T a]
  //
  // Then
  // - l is found solving LDl = b
  // - d is found solving l^TDl + d = a
  //
  // A must be upper triangular (ptrT_, rowsT_, permuted).
  // L is computed as lower triangular. The diagonal of L is used to store D^-1.
  // The patterns of L and of its rows are computed in setup.
  //
  // Returns kErrorFactorise if the time limit is reached; L is then invalid.
  // The limit is checked between rows (serial) or between tasks (parallel),
  // every kUplookTimeCheckWork entries of L scanned (rowwork_).

  if (!next_ || next_n_ != n_) {
    next_.reset(new std::atomic<Int64>[n_]);
    next_n_ = n_;
  }
  for (Int c = 0; c < n_; ++c)
    next_[c].store(ptrL_[c], std::memory_order_relaxed);

  if (!par_ || highs::parallel::num_threads() <= 1) {
    x_.assign(n_, 0.0);
    double work = 0.0;
    for (Int row = 0; row < n_; ++row) {
      if (work >= kUplookTimeCheckWork) {
        work = 0.0;
        if (control_.timeLimitReached()) return kErrorFactorise;
      }
      factorRow<0>(row, val.data(), x_.data(), fy);
      work += rowwork_[row];
    }
    return kOk;
  }

  // Wavefront schedule. Workers claim the subtree tasks, then the top rows
  // in increasing order, from one counter. Subtree tasks never wait; a top
  // row waits in each column for the earlier rows of that column, which
  // were all claimed before it, so there is no deadlock. Each row does the
  // same arithmetic as in the serial loop and every entry lands in the same
  // slot, so L, D and the regularisation are unchanged.
  // A worker stops for the time limit only before claiming a task: every
  // claimed task completes, so a top row never waits for a row that no
  // worker will factorise.
  const Int num_sub = static_cast<Int>(subptr_.size()) - 1;
  const Int total = num_sub + static_cast<Int>(toprows_.size());
  const double* v = val.data();
  std::atomic<Int> claim{0};
  std::atomic<bool> stop{false};
  const Int workers = std::min(highs::parallel::num_threads(), total);

  highs::parallel::for_each(
      0, workers,
      [&](Int, Int) {
        thread_local std::vector<double> x_tl;
        if (x_tl.size() < static_cast<size_t>(n_)) x_tl.resize(n_, 0.0);
        double* x = x_tl.data();
        double work = 0.0;
        for (;;) {
          if (stop.load(std::memory_order_relaxed)) break;
          if (work >= kUplookTimeCheckWork) {
            work = 0.0;
            if (control_.timeLimitReached()) {
              stop.store(true, std::memory_order_relaxed);
              break;
            }
          }
          const Int t = claim.fetch_add(1, std::memory_order_relaxed);
          if (t >= total) break;
          if (t < num_sub) {
            for (Int64 i = subptr_[t]; i < subptr_[t + 1]; ++i) {
              factorRow<1>(subrows_[i], v, x, fy);
              work += rowwork_[subrows_[i]];
            }
          } else {
            const Int row = toprows_[t - num_sub];
            factorRow<2>(row, v, x, fy);
            work += rowwork_[row];
          }
        }
      },
      1);
  return stop.load(std::memory_order_relaxed) ? kErrorFactorise : kOk;
}

void UpLookingSolver::solveParallel(double* x, int part) {
  const Int num_sub = static_cast<Int>(subptr_.size()) - 1;
  const Int num_grp = static_cast<Int>(grpptr_.size()) - 1;
  const Int64* patptr = patptr_.data();
  const Int* rcol = rcol_.data();
  const double* valR = valR_.data();
  const Int64* ptrL = ptrL_.data();
  const Int* rowsL = rowsL_.data();
  const double* valL = valL_.data();

  // forward solve, row r: the subtractions of the serial column scatter, in
  // the same (increasing column) order
  auto fwdRow = [=](Int r) {
    double xr = x[r];
    for (Int64 k = patptr[r]; k < patptr[r + 1]; ++k)
      xr -= valR[k] * x[rcol[k]];
    x[r] = xr;
  };
  // diagonal and backward solve, column i
  auto bwdCol = [=](Int i) {
    double xi = x[i] * valL[ptrL[i]];
    for (Int64 el = ptrL[i] + 1; el < ptrL[i + 1]; ++el)
      xi -= valL[el] * x[rowsL[el]];
    x[i] = xi;
  };

  if (part & 1) {
  for (Int r : toprows_)
    pending_[r].store(nchild_[r], std::memory_order_relaxed);

  highs::parallel::for_each(
      0, num_grp,
      [&](Int gbegin, Int gend) {
        for (Int t = grpptr_[gbegin]; t < grpptr_[gend]; ++t) {
          if (t < num_sub) {
            for (Int64 i = subptr_[t]; i < subptr_[t + 1]; ++i)
              fwdRow(subrows_[i]);
          } else {
            fwdRow(solveleaf_[t]);
          }
          // the last child to finish runs the parent
          Int p = parent_[solveleaf_[t]];
          while (p >= 0 &&
                 pending_[p].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            fwdRow(p);
            p = parent_[p];
          }
        }
      },
      1);
  }
  if (!(part & 2)) return;

  // Backward: a column needs only its etree ancestors. Top rows (their
  // ancestors are top rows) go first, in decreasing order; then the subtree
  // tasks are independent, each in decreasing order.
  for (Int k = static_cast<Int>(toprows_.size()) - 1; k >= 0; --k)
    bwdCol(toprows_[k]);

  highs::parallel::for_each(
      0, num_grp,
      [&](Int gbegin, Int gend) {
        const Int tend = std::min(grpptr_[gend], num_sub);
        for (Int t = grpptr_[gbegin]; t < tend; ++t)
          for (Int64 i = subptr_[t + 1] - 1; i >= subptr_[t]; --i)
            bwdCol(subrows_[i]);
      },
      1);
}

void UpLookingSolver::solve(std::vector<double>& x, int part) {
  if (par_ && highs::parallel::num_threads() > 1) {
    solveParallel(x.data(), part);
    return;
  }

  // forward solve
  if (part & 1)
  for (Int i = 0; i < n_; ++i) {
    for (Int el = ptrL_[i] + 1; el < ptrL_[i + 1]; ++el) {
      x[rowsL_[el]] -= valL_[el] * x[i];
    }
  }

  if (!(part & 2)) return;

  // diag solve
  for (Int i = 0; i < n_; ++i) {
    x[i] *= valL_[ptrL_[i]];
  }

  // backward solve
  for (Int i = n_ - 1; i >= 0; --i) {
    for (Int el = ptrL_[i] + 1; el < ptrL_[i + 1]; ++el) {
      x[i] -= valL_[el] * x[rowsL_[el]];
    }
  }
}

Int UpLookingSolver::factorAS(const std::vector<double>& scaling) {
  assert(!valid_);
  assert(kkt_.isAS());

  Clock clock;
  kkt_.buildASvalues(scaling);
  info_.times[kMatrixValuesTime] += clock.stop();

  // values of permuted upper triangle, through cached map
  for (size_t i = 0; i < map_.size(); ++i) valT_[i] = val_[map_[i]];

  double* fy = fy_pending_ ? fy_.data() : nullptr;
  fy_pending_ = false;
  clock.start();
  if (Int status = factor(valT_, fy)) return status;
  fy_ready_ = fy != nullptr;
  info_.times[kFactoriseTime] += clock.stop();
  info_.factor_number++;

  valid_ = true;
  return kOk;
}
Int UpLookingSolver::factorNE(const std::vector<double>& scaling) {
  assert(!valid_);
  assert(kkt_.isNE());

  Clock clock;
  kkt_.buildNEvalues(scaling);
  info_.times[kMatrixValuesTime] += clock.stop();

  // values of permuted upper triangle, through cached map
  for (size_t i = 0; i < map_.size(); ++i) valT_[i] = val_[map_[i]];

  double* fy = fy_pending_ ? fy_.data() : nullptr;
  fy_pending_ = false;
  clock.start();
  if (Int status = factor(valT_, fy)) return status;
  fy_ready_ = fy != nullptr;
  info_.times[kFactoriseTime] += clock.stop();
  info_.factor_number++;

  valid_ = true;
  return kOk;
}

Int UpLookingSolver::solveAS(const std::vector<double>& rhs_x,
                             const std::vector<double>& rhs_y,
                             std::vector<double>& lhs_x,
                             std::vector<double>& lhs_y) {
  assert(valid_);

  const Int n = rhs_x.size();
  const Int m = rhs_y.size();
  const Int* iperm = kkt_.iperm().data();

  // [rhs_x; rhs_y] permuted straight into the persistent buffer (the same
  // values as copy + permuteVectorInverse), and back out after the solve
  Clock clock;
  as_buffer_.resize(n + m);
  double* w = as_buffer_.data();
  for (Int i = 0; i < n; ++i) w[iperm[i]] = rhs_x[i];
  for (Int i = 0; i < m; ++i) w[iperm[n + i]] = rhs_y[i];
  if (fy_ready_)
    fusedForward(w);
  else
    solve(as_buffer_);
  lhs_x.resize(n);
  lhs_y.resize(m);
  for (Int i = 0; i < n; ++i) lhs_x[i] = w[iperm[i]];
  for (Int i = 0; i < m; ++i) lhs_y[i] = w[iperm[n + i]];
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;
  data_.back().num_solves++;

  return kOk;
}
Int UpLookingSolver::solveNE(const std::vector<double>& rhs,
                             std::vector<double>& lhs) {
  assert(valid_);

  const Int n = rhs.size();
  const Int* iperm = kkt_.iperm().data();

  // permuted straight into the persistent buffer and back (the same values as
  // copy + permuteVectorInverse / permuteVector)
  Clock clock;
  as_buffer_.resize(n);
  double* w = as_buffer_.data();
  for (Int i = 0; i < n; ++i) w[iperm[i]] = rhs[i];
  if (fy_ready_)
    fusedForward(w);
  else
    solve(as_buffer_);
  lhs.resize(n);
  for (Int i = 0; i < n; ++i) lhs[i] = w[iperm[i]];
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;
  data_.back().num_solves++;

  return kOk;
}

void UpLookingSolver::setFusedRhsAS(const std::vector<double>& rhs_x,
                                    const std::vector<double>& rhs_y) {
  // fused only on the parallel path: valR_ / rcol_ exist there already, and
  // the serial forward is cheap
  fy_pending_ = false;
  if (!par_) return;
  const Int n = rhs_x.size();
  const Int m = rhs_y.size();
  const Int* iperm = kkt_.iperm().data();
  fy_.resize(n + m);
  for (Int i = 0; i < n; ++i) fy_[iperm[i]] = rhs_x[i];
  for (Int i = 0; i < m; ++i) fy_[iperm[n + i]] = rhs_y[i];
#ifndef NDEBUG
  fy_rhs_ = fy_;
#endif
  fy_pending_ = true;
}

void UpLookingSolver::setFusedRhsNE(const std::vector<double>& rhs) {
  fy_pending_ = false;
  if (!par_) return;
  const Int n = rhs.size();
  const Int* iperm = kkt_.iperm().data();
  fy_.resize(n);
  for (Int i = 0; i < n; ++i) fy_[iperm[i]] = rhs[i];
#ifndef NDEBUG
  fy_rhs_ = fy_;
#endif
  fy_pending_ = true;
}

void UpLookingSolver::fusedForward(double* w) {
  // w holds the permuted rhs of the first solve after the factorisation;
  // fy_ holds L^-1 of the rhs given to setFusedRhs*
  fy_ready_ = false;
  const size_t bytes = as_buffer_.size() * sizeof(double);
  // the first solve after the factorisation must use the fused rhs
  assert(fy_rhs_.size() == as_buffer_.size() &&
         std::memcmp(fy_rhs_.data(), w, bytes) == 0);
  std::memcpy(w, fy_.data(), bytes);
  solve(as_buffer_, 2);
}

void UpLookingSolver::getReg(std::vector<double>& reg) {
  reg = regularisation_;
  permuteVector(reg, kkt_.iperm());
}

}  // namespace hipo