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

  computeRowPatterns();

  regularisation_.assign(n_, 0.0);

  signs_.assign(n_, 1.0);
  if (kkt_.isAS())
    for (Int i = 0; i < model_.A().num_col_; ++i) signs_[i] = -1.0;
  permuteVectorInverse(signs_, kkt_.iperm());

  return kOk;
}

void UpLookingSolver::computeRowPatterns() {
  // Sparsity pattern of each row of L, by traversing the row subtree (see
  // ereach in Davis' book). It only depends on the pattern, so it is computed
  // once. Also fills rowsL_.
  std::vector<HighsBool> mark(n_, false);
  std::vector<Int> stack(n_);
  std::vector<Int> revpattern(n_);
  std::vector<Int64> next = ptrL_;

  patptr_.assign(n_ + 1, 0);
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
      rowsL_[next[col]] = row;
      next[col]++;
      mark[col] = false;
    }
    patptr_[row + 1] = pat_.size();

    rowsL_[next[row]] = row;
    next[row]++;
  }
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

  x_.assign(n_, 0.0);
  next_ = ptrL_;
  const Int* rows = rowsT_.data();
  const Int* pat = pat_.data();

  for (Int row = 0; row < n_; ++row) {
    // ===================================================================
    //  Values of row of L
    // ===================================================================
    // Compute l, by computing L^-1 * b in x, and then multiplying by Dinv

    x_[row] = 0.0;
    for (Int el = ptrT_[row]; el < ptrT_[row + 1]; ++el)
      x_[rows[el]] = val[el];
    double d = x_[row];
    x_[row] = 0.0;

    const Int64 pbegin = patptr_[row];
    const Int64 pend = patptr_[row + 1];
    for (Int64 k = pbegin; k < pend; ++k) {
      const Int col = pat[k];

      double value = x_[col];
      x_[col] = 0.0;
      assert(rowsL_[ptrL_[col]] == col);
      for (Int64 el = ptrL_[col] + 1; el < next_[col]; ++el)
        x_[rowsL_[el]] -= valL_[el] * value;

      const double Dinv = valL_[ptrL_[col]];
      valL_[next_[col]] = value * Dinv;

      d -= value * valL_[next_[col]];
      next_[col]++;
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