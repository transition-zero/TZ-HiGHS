#include "UpLookingSolver.h"

#include "ipm/hipo/auxiliary/Auxiliary.h"

namespace hipo {

UpLookingSolver::UpLookingSolver(KktMatrix& kkt, Info& info, IpmData& data,
                                 const Regularisation& regul,
                                 const Model& model)
    : kkt_{kkt},
      ptr_{kkt_.isNE() ? kkt_.ptrNE : kkt_.ptrAS},
      rows_{kkt_.isNE() ? kkt_.rowsNE : kkt_.rowsAS},
      val_{kkt_.isNE() ? kkt_.valNE : kkt_.valAS},
      n_{static_cast<Int>(ptr_.size() - 1)},
      info_{info},
      data_{data},
      regul_{regul},
      model_{model} {}

void UpLookingSolver::etreeAndCounts(const std::vector<Int>& ptr,
                                     const std::vector<Int>& rows,
                                     std::vector<Int64>& colcount) {
  // compute elimination tree and column counts
  parent_.assign(n_, -1);
  colcount.assign(n_, 1);
  std::vector<Int> ancestor(n_, 0);

  for (Int col = 0; col < n_; ++col) {
    ancestor[col] = col;
    for (Int el = ptr[col]; el < ptr[col + 1]; ++el) {
      Int row = rows[el];
      while (ancestor[row] != col) {
        if (parent_[row] < 0) parent_[row] = col;
        ++colcount[row];
        ancestor[row] = col;
        row = parent_[row];
      }
    }
  }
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

  std::vector<double> rowwork;
  computeRowPatterns(rowwork);
  buildSchedule(rowwork);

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
  nchild_.clear();
  pending_.reset();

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
  nchild_.assign(n_, 0);
  Int num_sub = 0;
  for (Int r = n_ - 1; r >= 0; --r) {
    const Int p = parent_[r];
    if (p >= 0) ++nchild_[p];
    if (subwork[r] > cutoff) continue;  // top row
    if (p < 0 || subwork[p] > cutoff) {
      troot[r] = r;
      ++num_sub;
    } else {
      troot[r] = troot[p];
    }
  }

  // leaf tasks: subtree roots first, then childless top rows
  std::vector<Int> task_of_root(n_, -1);
  for (Int r = 0; r < n_; ++r)
    if (troot[r] == r) {
      task_of_root[r] = static_cast<Int>(leafroot_.size());
      leafroot_.push_back(r);
    }
  Int num_top = 0;
  for (Int r = 0; r < n_; ++r)
    if (subwork[r] > cutoff) {
      ++num_top;
      if (nchild_[r] == 0) leafroot_.push_back(r);
    }
  if (leafroot_.size() < 2 || num_top == 0) {
    leafroot_.clear();
    nchild_.clear();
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

  pending_.reset(new std::atomic<Int>[n_]);
  par_ = true;
}

inline void UpLookingSolver::factorRow(Int row, const double* val,
                                       double* x) {
  // One row of the up-looking factorisation. It reads and writes only
  // columns in the etree subtree of row (and next_ of those columns), so rows
  // in disjoint subtrees can run concurrently. x must be zero on entry, and
  // is zero again on exit.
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
      double value = x[col];
      x[col] = 0.0;
      assert(rowsL_[ptrL_[col]] == col);
      for (Int64 el = ptrL_[col] + 1; el < next_[col]; ++el)
        x[rowsL_[el]] -= valL_[el] * value;

      const double Dinv = valL_[ptrL_[col]];
      valL_[next_[col]] = value * Dinv;

      d -= value * valL_[next_[col]];
      next_[col]++;
      ++k;
      continue;
    }

    // Same arithmetic in the same order for every x[i]: the triangle column
    // by column, then the shared rows once, subtracting in column order.
    const Int last = col + m - 1;
    const Int64 nshared = next_[last] - ptrL_[last] - 1;
    double v[kMaxBlock];
    const double* L[kMaxBlock];
    for (Int j = 0; j < m; ++j) {
      const Int c = col + j;
      const Int64 base = ptrL_[c];
      assert(next_[c] - base - 1 == m - 1 - j + nshared);
      double value = x[c];
      x[c] = 0.0;
      for (Int t = 1; t < m - j; ++t) {
        assert(rowsL_[base + t] == c + t);
        x[c + t] -= valL_[base + t] * value;
      }
      v[j] = value;
      L[j] = &valL_[base + m - j];

      const double Dinv = valL_[base];
      valL_[next_[c]] = value * Dinv;

      d -= value * valL_[next_[c]];
      next_[c]++;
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
  next_[row]++;
}

void UpLookingSolver::factor(const std::vector<double>& val) {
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

  next_ = ptrL_;

  if (!par_ || highs::parallel::num_threads() <= 1) {
    x_.assign(n_, 0.0);
    for (Int row = 0; row < n_; ++row) factorRow(row, val.data(), x_.data());
    return;
  }

  // Row-DAG schedule. Each row does the same arithmetic as in the serial loop;
  // next_[col] is advanced only by the ancestors of col, which run one after
  // the other, so every entry lands in the same slot.
  for (Int r = 0; r < n_; ++r)
    pending_[r].store(nchild_[r], std::memory_order_relaxed);

  const Int num_sub = static_cast<Int>(subptr_.size()) - 1;
  const double* v = val.data();

  highs::parallel::for_each(
      0, static_cast<Int>(leafroot_.size()),
      [&](Int begin, Int end) {
        thread_local std::vector<double> x_tl;
        if (x_tl.size() < static_cast<size_t>(n_)) x_tl.resize(n_, 0.0);
        double* x = x_tl.data();
        for (Int t = begin; t < end; ++t) {
          if (t < num_sub) {
            for (Int64 i = subptr_[t]; i < subptr_[t + 1]; ++i)
              factorRow(subrows_[i], v, x);
          } else {
            factorRow(leafroot_[t], v, x);
          }
          // the last child to finish runs the parent
          Int p = parent_[leafroot_[t]];
          while (p >= 0 &&
                 pending_[p].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            factorRow(p, v, x);
            p = parent_[p];
          }
        }
      },
      1);
}

void UpLookingSolver::solve(std::vector<double>& x) {
  // forward solve
  for (Int i = 0; i < n_; ++i) {
    for (Int el = ptrL_[i] + 1; el < ptrL_[i + 1]; ++el) {
      x[rowsL_[el]] -= valL_[el] * x[i];
    }
  }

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

  clock.start();
  factor(valT_);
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

  clock.start();
  factor(valT_);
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

  Int n = rhs_x.size();

  Clock clock;
  as_buffer_.resize(rhs_x.size() + rhs_y.size());
  std::copy(rhs_x.begin(), rhs_x.end(), as_buffer_.begin());
  std::copy(rhs_y.begin(), rhs_y.end(), as_buffer_.begin() + n);
  info_.times[kInsertSplitTime] += clock.stop();

  clock.start();
  permuteVectorInverse(as_buffer_, kkt_.iperm());
  solve(as_buffer_);
  permuteVector(as_buffer_, kkt_.iperm());
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;
  data_.back().num_solves++;

  clock.start();
  lhs_x.assign(as_buffer_.begin(), as_buffer_.begin() + n);
  lhs_y.assign(as_buffer_.begin() + n, as_buffer_.end());
  info_.times[kInsertSplitTime] += clock.stop();

  return kOk;
}
Int UpLookingSolver::solveNE(const std::vector<double>& rhs,
                             std::vector<double>& lhs) {
  assert(valid_);

  lhs = rhs;
  Clock clock;
  permuteVectorInverse(lhs, kkt_.iperm());
  solve(lhs);
  permuteVector(lhs, kkt_.iperm());
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;
  data_.back().num_solves++;

  return kOk;
}

void UpLookingSolver::getReg(std::vector<double>& reg) {
  reg = regularisation_;
  permuteVector(reg, kkt_.iperm());
}

}  // namespace hipo