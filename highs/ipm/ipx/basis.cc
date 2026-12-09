#include "ipm/ipx/basis.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <tuple>

#include "ipm/ipx/basiclu_kernel.h"
#include "ipm/ipx/basiclu_wrapper.h"
#include "ipm/ipx/forrest_tomlin.h"
#include "ipm/ipx/guess_basis.h"
#include "ipm/ipx/power_method.h"
#include "ipm/ipx/symbolic_invert.h"
#include "ipm/ipx/timer.h"
#include "ipm/ipx/utils.h"
#include "parallel/HighsParallel.h"

namespace ipx {

// Threads of the HiGHS scheduler, or 1 if none is running: crossover can be
// called (Highs::crossover) before any solve has started the scheduler.
static Int SchedulerThreads() {
    return HighsTaskExecutor::isRunning() ? highs::parallel::num_threads() : 1;
}

namespace {
// Minimum work to split the tableau row product over the HiGHS scheduler:
// columns (dense product) and estimated row nonzeros (sparse product).
constexpr Int kParRowMinDense = 100000;
constexpr Int kParRowMinSparse = 20000;
constexpr Int kParRowDenseBlock = 16384;

// Applies scan(i, x, acc) to the nonzeros of v in for_each_nonzero order and
// returns the accumulated result. Long vectors are split into fixed blocks
// that run on the HiGHS scheduler, each with its own accumulator starting at
// init, and the blocks are merged in index order by merge(acc, block). For an
// argmax with a strict comparison (first index wins ties) this gives the
// serial result bit for bit.
template <typename Acc, typename Scan, typename Merge>
Acc ScanNonzeros(const IndexedVector& v, Int nthreads, const Acc& init,
                 Scan&& scan, Merge&& merge) {
    const bool sparse = v.sparse();
    const Int len = sparse ? v.nnz() : v.dim();
    const Int* pattern = v.pattern();
    auto run = [&](Int pbegin, Int pend, Acc& acc) {
        if (sparse) {
            for (Int p = pbegin; p < pend; p++) {
                const Int i = pattern[p];
                scan(i, v[i], acc);
            }
        } else {
            for (Int i = pbegin; i < pend; i++)
                scan(i, v[i], acc);
        }
    };
    Acc acc = init;
    if (nthreads <= 1 || len < kParRowMinDense) {
        run(0, len, acc);
        return acc;
    }
    const Int nblocks = (len + kParRowDenseBlock-1) / kParRowDenseBlock;
    std::vector<Acc> blocks(nblocks, init);
    highs::parallel::for_each(0, nblocks, [&](HighsInt b0, HighsInt b1) {
        for (HighsInt b = b0; b < b1; b++)
            run(b * kParRowDenseBlock,
                std::min<Int>(len, (b+1) * kParRowDenseBlock), blocks[b]);
    });
    for (const Acc& b : blocks)
        merge(acc, b);
    return acc;
}
}  // namespace

Basis::Basis(const Control& control, const Model& model)
    : control_(control), model_(model) {
    const Int m = model_.rows();
    const Int n = model_.cols();
    basis_.resize(m);
    map2basis_.resize(n+m);
    if (control_.lu_kernel() <= 0) {
        lu_.reset(new BasicLu(control_, m));
    } else {
        std::unique_ptr<LuFactorization> lu(new BasicLuKernel);
        lu_.reset(new ForrestTomlin(control_, m, lu));
    }
    lu_->pivottol(control_.lu_pivottol());
    SetToSlackBasis();
}

void Basis::FixNonbasicVariable(Int j) {
    if (StatusOf(j) == NONBASIC_FIXED)
        return;
    assert(StatusOf(j) == NONBASIC);
    assert(map2basis_[j] == -1);
    map2basis_[j] = -2;
}

void Basis::FreeBasicVariable(Int j) {
    const Int m = model_.rows();
    if (StatusOf(j) == BASIC_FREE)
        return;
    assert(StatusOf(j) == BASIC);
    assert(map2basis_[j] >= 0 && map2basis_[j] < m);
    map2basis_[j] += m;
}

void Basis::UnfixVariables() {
    const Int m = model_.rows();
    const Int n = model_.cols();
    for (Int j = 0; j < n+m; j++)
        if (map2basis_[j] == -2)
            map2basis_[j] = -1;
}

void Basis::UnfreeVariables() {
    const Int m = model_.rows();
    const Int n = model_.cols();
    for (Int j = 0; j < n+m; j++)
        if (map2basis_[j] >= m)
            map2basis_[j] -= m;
}

void Basis::SetToSlackBasis() {
    const Int m = model_.rows();
    const Int n = model_.cols();
    for (Int i = 0; i < m; i++)
        basis_[i] = n+i;
    for (Int j = 0; j < n; j++)
        map2basis_[j] = -1;
    for (Int i = 0; i < m; i++)
        map2basis_[n+i] = i;
    const bool allow_timeout = false;
    Int err = Factorize(allow_timeout);
    // factorization of slack basis cannot fail other than out of memory
    assert(err == 0);
}

Int Basis::Factorize(const bool allow_timeout) {
    // Factorize the basis, where allow_timeout is false for a slack
    // basis
    const Int m = model_.rows();
    const SparseMatrix& AI = model_.AI();
    Timer timer;

    // Build column pointers for passing to LU factorization.
    std::vector<Int> begin(m), end(m);
    Int basis_num_nz = 0;
    for (Int i = 0; i < m; i++) {
        assert(basis_[i] >= 0);
        begin[i] = AI.begin(basis_[i]);
        end[i] = AI.end(basis_[i]);
	basis_num_nz += (end[i]-begin[i]);
    }

    std::stringstream h_logging_stream;
    h_logging_stream.str(std::string());
    h_logging_stream <<
      "    Start  factorization " << Format(num_factorizations_+1, 3) <<
      ": nonzeros in basis = " << Format(basis_num_nz, 9) <<
      Format("", 14) << time(control_.Elapsed()) << "\n";
    control_.hIntervalLog(h_logging_stream);

    Int err = 0;                // return code
    while (true) {
	double highs_time_limit = control_.timeLimit();
	assert(highs_time_limit >= 0);
	lu_->timeStart(luTime());
        double basiclu_time_limit = INFINITY;
	if (allow_timeout && highs_time_limit < INFINITY) {
	  basiclu_time_limit = highs_time_limit - control_.Elapsed();
	  if (basiclu_time_limit <= 0) return IPX_ERROR_time_interrupt;
	}
	lu_->timeLimit(basiclu_time_limit);
        Int flag = lu_->Factorize(begin.data(), end.data(), AI.rowidx(),
                                  AI.values(), false);
	if (flag == IPX_ERROR_time_interrupt) return flag;
        num_factorizations_++;
        fill_factors_.push_back(lu_->fill_factor());
        if (flag & 2) {
            AdaptToSingularFactorization();
            err = IPX_ERROR_basis_singular;
            break;
        }
        if ((flag & 1) && TightenLuPivotTol()) {
            // The factorization was numerically unstable and the pivot
            // tolerance could be tightened. Repeat.
            continue;
        }
        if (flag & 1) {
            control_.Debug(3)
                << " LU factorization unstable with pivot tolerance "
                << lu_->pivottol() << '\n';
            // ignore instability
        }
        break;
    }
    time_factorize_ += timer.Elapsed();
    factorization_is_fresh_ = true;
    h_logging_stream.str(std::string());
    h_logging_stream <<
      "    Finish factorization " << Format(num_factorizations_, 3) <<
      ": fill factor = " << Fixed(lu_->fill_factor(), 6, 2) <<
      Format("", 23) << time(control_.Elapsed()) << "\n";
    control_.hIntervalLog(h_logging_stream);
    return err;
}

bool Basis::FactorizationIsFresh() const {
    return factorization_is_fresh_;
}

void Basis::GetLuFactors(SparseMatrix *L, SparseMatrix *U, Int *rowperm,
                         Int *colperm) const {
    assert(FactorizationIsFresh());
    lu_->GetFactors(L, U, rowperm, colperm, nullptr);
}

void Basis::SolveDense(const Vector& rhs, Vector& lhs, char trans) const {
    lu_->SolveDense(rhs, lhs, trans);
}

void Basis::SolveForUpdate(Int j, IndexedVector& lhs) {
    const Int p = PositionOf(j);
    Timer timer;
    const Int dim = model_.rows();
    assert(dim>0);
    if (p < 0) {                // ftran
        const SparseMatrix& AI = model_.AI();
        Int begin = AI.begin(j);
        Int end = AI.end(j);
        Int nz = end-begin;
        const Int* bi = AI.rowidx() + begin;
        const double* bx = AI.values() + begin;
        lu_->FtranForUpdate(nz, bi, bx, lhs);
        num_ftran_++;
	const double density = (1.0 * lhs.nnz()) / dim;
	sum_ftran_density_ += density;
        if (lhs.sparse())
            num_ftran_sparse_++;
        time_ftran_ += timer.Elapsed();
    }
    else {                      // btran
        lu_->BtranForUpdate(p, lhs);
        num_btran_++;
	const double density = (1.0 * lhs.nnz()) / dim;
	sum_btran_density_ += density;
        if (lhs.sparse())
            num_btran_sparse_++;
        time_btran_ += timer.Elapsed();
	//	updateValueDistribution(density, btran_density);
    }
}

void Basis::SolveForUpdate(Int j) {
    const Int p = PositionOf(j);
    Timer timer;
    if (p < 0) {
        const SparseMatrix& AI = model_.AI();
        Int begin = AI.begin(j);
        Int end = AI.end(j);
        Int nz = end-begin;
        const Int* bi = AI.rowidx() + begin;
        const double* bx = AI.values() + begin;
        lu_->FtranForUpdate(nz, bi, bx);
        time_ftran_ += timer.Elapsed();
    }
    else {
        lu_->BtranForUpdate(p);
        time_btran_ += timer.Elapsed();
    }
}

void Basis::TableauRow(Int jb, IndexedVector& btran, IndexedVector& row,
                       bool ignore_fixed) {
    assert(IsBasic(jb));
    SolveForUpdate(jb, btran);
    TableauRowProduct(btran, row, ignore_fixed, nullptr, nullptr);
}

void Basis::TableauRowMasked(const IndexedVector& btran, IndexedVector& row,
                             const char* colmask,
                             std::vector<Int>& wlist) {
    assert(colmask);
    TableauRowProduct(btran, row, false, colmask, &wlist);
}

void Basis::TableauRowProduct(const IndexedVector& btran, IndexedVector& row,
                              bool ignore_fixed, const char* colmask,
                              std::vector<Int>* wlist) {
    const Int m = model_.rows();
    const Int n = model_.cols();

    // Estimate if tableau row is sparse.
    bool is_sparse = btran.sparse();
    Int nz_estimate = 0;
    if (is_sparse) {
        const SparseMatrix& AIt = model_.AIt();
        const Int* bi = btran.pattern();
        Int nz = 0;
        for (Int k = 0; k < btran.nnz(); k++) {
            Int i = bi[k];
            nz += AIt.end(i) - AIt.begin(i);
        }
        nz /= 2;                // guess for overlap
        nz_estimate = nz;
        if (nz > kHypersparseThreshold*n)
            is_sparse = false;
    }

    const Int nthreads = SchedulerThreads();

    if (is_sparse) {
        if (nthreads > 1 && nz_estimate >= kParRowMinSparse) {
            TableauRowSparseParallel(btran, row, ignore_fixed, nthreads,
                                     colmask);
        } else {
            TableauRowSparseSerial(btran, row, ignore_fixed, colmask);
        }
    } else if (colmask) {
        // Product over the watched columns only. Each entry is computed as in
        // TableauRowDenseProduct and the pattern lists them in ascending
        // order, the order in which the dense loops visit them.
        const bool par = nthreads > 1 &&
            (Int)wlist->size() >= kParRowMinDense;
        TableauRowDenseMasked(btran, row, colmask, *wlist, par ? nthreads : 1);
    } else {
        const bool par = nthreads > 1 && n+m >= kParRowMinDense;
        TableauRowDenseProduct(btran, row, ignore_fixed, par ? nthreads : 1);
        row.InvalidatePattern();
    }
}

namespace {
// Sparse tableau row product (sparse btran * AIt). With kMask, columns with
// colmask[j] == 0 are skipped: they get no entry, and every other entry is
// computed by the same operations in the same order as without the mask.
template <bool kMask>
Int SparseRowProduct(const SparseMatrix& AIt, const IndexedVector& btran,
                     Int* map2basis, bool ignore_fixed, const char* colmask,
                     double* rowx, Int* row_pattern) {
    const Int* Ati = AIt.rowidx();
    const double* Atx = AIt.values();
    const Int* bi = btran.pattern();
    Int nz = 0;
    for (Int k = 0; k < btran.nnz(); k++) {
        Int i = bi[k];
        double temp = btran[i];
        Int begin = AIt.begin(i);
        Int end = AIt.end(i);
        for (Int p = begin; p < end; p++) {
            Int j = Ati[p];
            if (kMask && !colmask[j])
                continue;
            if (map2basis[j] == -1 || (map2basis[j] == -2 && !ignore_fixed))
            {
                map2basis[j] -= 2; // mark column
                row_pattern[nz++] = j;
            }
            if (map2basis[j] < -2) // marked column
                rowx[j] += temp * Atx[p];
        }
    }
    for (Int k = 0; k < nz; k++) // reset marked
        map2basis[row_pattern[k]] += 2;
    return nz;
}
}  // namespace

void Basis::TableauRowSparseSerial(const IndexedVector& btran,
                                   IndexedVector& row, bool ignore_fixed,
                                   const char* colmask) {
    // sparse vector * sparse matrix: accesses A rowwise
    const SparseMatrix& AIt = model_.AIt();
    row.set_to_zero();
    Int nz = colmask ?
        SparseRowProduct<true>(AIt, btran, map2basis_.data(), ignore_fixed,
                               colmask, row.elements(), row.pattern()) :
        SparseRowProduct<false>(AIt, btran, map2basis_.data(), ignore_fixed,
                                nullptr, row.elements(), row.pattern());
    row.set_nnz(nz);
}

void Basis::TableauRowSparseParallel(const IndexedVector& btran,
                                     IndexedVector& row, bool ignore_fixed,
                                     Int nthreads, const char* colmask) {
    // The columns are split into nthreads contiguous ranges. Each task runs
    // the serial loop over all btran entries in the same order, restricted to
    // its column range (the rows of AIt are sorted by column index), so every
    // row[j] is accumulated by the same operations in the same order as the
    // serial loop. Each task records its new pattern entries with the btran
    // position k of their first touch; the serial pattern order is "by k, then
    // by column index", which the merge below reproduces.
    const Int m = model_.rows();
    const Int n = model_.cols();
    const SparseMatrix& AIt = model_.AIt();
    const Int* Ati = AIt.rowidx();
    const double* Atx = AIt.values();
    const Int* bi = btran.pattern();
    const Int bnz = btran.nnz();
    const Int nchunks = nthreads;
    if ((Int)par_row_k_.size() < nchunks) {
        par_row_k_.resize(nchunks);
        par_row_j_.resize(nchunks);
    }
    row.set_to_zero();
    Int* map2basis = map2basis_.data();
    double* rowx = row.elements();

    auto chunk = [&](Int c) {
        const Int jlo = (Int)((int64_t)(n+m) * c / nchunks);
        const Int jhi = (Int)((int64_t)(n+m) * (c+1) / nchunks);
        std::vector<Int>& ks = par_row_k_[c];
        std::vector<Int>& js = par_row_j_[c];
        ks.clear();
        js.clear();
        for (Int k = 0; k < bnz; k++) {
            Int i = bi[k];
            double temp = btran[i];
            Int begin = AIt.begin(i);
            Int end = AIt.end(i);
            Int p = begin;
            if (c > 0)
                p = std::lower_bound(Ati+begin, Ati+end, jlo) - Ati;
            for (; p < end; p++) {
                Int j = Ati[p];
                if (j >= jhi)
                    break;
                if (colmask && !colmask[j])
                    continue;
                if (map2basis[j] == -1 || (map2basis[j] == -2 && !ignore_fixed))
                {
                    map2basis[j] -= 2; // mark column
                    ks.push_back(k);
                    js.push_back(j);
                }
                if (map2basis[j] < -2) // marked column
                    rowx[j] += temp * Atx[p];
            }
        }
    };
    highs::parallel::for_each(0, nchunks, [&](HighsInt c0, HighsInt c1) {
        for (HighsInt c = c0; c < c1; c++)
            chunk(c);
    });

    // Pattern in serial order: by first-touch k, ties by chunk (= column).
    par_row_start_.assign(bnz+1, 0);
    Int* start = par_row_start_.data();
    for (Int c = 0; c < nchunks; c++)
        for (Int k : par_row_k_[c])
            start[k+1]++;
    for (Int k = 0; k < bnz; k++)
        start[k+1] += start[k];
    Int* row_pattern = row.pattern();
    for (Int c = 0; c < nchunks; c++) {
        const std::vector<Int>& ks = par_row_k_[c];
        const std::vector<Int>& js = par_row_j_[c];
        for (size_t e = 0; e < ks.size(); e++)
            row_pattern[start[ks[e]]++] = js[e];
    }
    const Int nz = start[bnz];
    for (Int k = 0; k < nz; k++) // reset marked
        map2basis[row_pattern[k]] += 2;
    row.set_nnz(nz);
}

void Basis::TableauRowDenseProduct(const IndexedVector& btran,
                                   IndexedVector& row, bool ignore_fixed,
                                   Int nthreads) {
    // dense vector * sparse matrix: accesses A columnwise
    const Int m = model_.rows();
    const Int n = model_.cols();
    const SparseMatrix& AI = model_.AI();
    const Int* Ai = AI.rowidx();
    const double* Ax = AI.values();
    const Int* map2basis = map2basis_.data();
    double* rowx = row.elements();
    auto product = [&](Int jbegin, Int jend) {
        for (Int j = jbegin; j < jend; j++) {
            double result = 0.0;
            if (map2basis[j] == -1 || (map2basis[j] == -2 && !ignore_fixed)) {
                Int begin = AI.begin(j);
                Int end = AI.end(j);
                for (Int p = begin; p < end; p++)
                    result += Ax[p] * btran[Ai[p]];
            }
            rowx[j] = result;
        }
    };
    if (nthreads <= 1) {
        product(0, n+m);
        return;
    }
    const Int nblocks = (n+m + kParRowDenseBlock-1) / kParRowDenseBlock;
    highs::parallel::for_each(0, nblocks, [&](HighsInt b0, HighsInt b1) {
        product(b0 * kParRowDenseBlock,
                std::min<Int>(n+m, b1 * kParRowDenseBlock));
    });
}

void Basis::TableauRowDenseMasked(const IndexedVector& btran,
                                  IndexedVector& row, const char* colmask,
                                  std::vector<Int>& wlist,
                                  Int nthreads) {
    // dense vector * sparse matrix over the columns in wlist with
    // colmask[j] != 0 that are nonbasic (NONBASIC_FIXED included, as in
    // TableauRowDenseProduct with ignore_fixed = false), in ascending order.
    // wlist is a sorted prefix plus appended entries: sort and merge the
    // tail, then drop duplicates.
    auto sorted_end = std::is_sorted_until(wlist.begin(), wlist.end());
    if (sorted_end != wlist.end()) {
        std::sort(sorted_end, wlist.end());
        std::inplace_merge(wlist.begin(), sorted_end, wlist.end());
    }
    wlist.erase(std::unique(wlist.begin(), wlist.end()), wlist.end());
    const SparseMatrix& AI = model_.AI();
    const Int* Ai = AI.rowidx();
    const double* Ax = AI.values();
    const Int* map2basis = map2basis_.data();
    row.set_to_zero();
    double* rowx = row.elements();
    Int* row_pattern = row.pattern();
    Int nz = 0;
    for (Int j : wlist) {
        if (colmask[j] && map2basis[j] < 0)
            row_pattern[nz++] = j;
    }
    auto product = [&](Int kbegin, Int kend) {
        for (Int k = kbegin; k < kend; k++) {
            const Int j = row_pattern[k];
            double result = 0.0;
            Int begin = AI.begin(j);
            Int end = AI.end(j);
            for (Int p = begin; p < end; p++)
                result += Ax[p] * btran[Ai[p]];
            rowx[j] = result;
        }
    };
    if (nthreads <= 1) {
        product(0, nz);
    } else {
        const Int nblocks = (nz + kParRowDenseBlock-1) / kParRowDenseBlock;
        highs::parallel::for_each(0, nblocks, [&](HighsInt b0, HighsInt b1) {
            product(b0 * kParRowDenseBlock,
                    std::min<Int>(nz, b1 * kParRowDenseBlock));
        });
    }
    row.set_nnz(nz);
}

Int Basis::ExchangeIfStable(Int jb, Int jn, double tableau_entry, int sys,
                       bool* exchanged) {
    assert(IsBasic(jb));
    assert(IsNonbasic(jn));
    if (sys > 0)                // forward system needs to be solved
        SolveForUpdate(jn);
    if (sys < 0)                // transposed system needs to be solved
        SolveForUpdate(jb);

    // Update factorization.
    *exchanged = false;
    Timer timer;
    Int err = lu_->Update(tableau_entry);
    time_update_ += timer.Elapsed();
    if (err != 0) {
        if (FactorizationIsFresh() && !TightenLuPivotTol())
            return IPX_ERROR_basis_too_ill_conditioned;
        control_.Debug(3)
            << " stability check forced refactorization after "
            << lu_->updates()-1 << " updates\n";
        return Factorize();     // refactorizes the old basis
    }

    // Update basis.
    Int ib = PositionOf(jb);
    assert(basis_[ib] == jb);
    basis_[ib] = jn;
    map2basis_[jn] = ib;        // status now BASIC
    map2basis_[jb] = -1;        // status now NONBASIC
    num_updates_++;
    factorization_is_fresh_ = false;
    *exchanged = true;

    if (lu_->NeedFreshFactorization())
        return Factorize();
    return 0;
}

void Basis::ComputeBasicSolution(Vector& x, Vector& y, Vector& z) const {
    const Int m = model_.rows();
    const Int n = model_.cols();
    const Vector& b = model_.b();
    const Vector& c = model_.c();
    const SparseMatrix& AI = model_.AI();

    // Compute x[basic] so that Ax=b. Use y as workspace.
    y = b;
    for (Int j = 0; j < n+m; j++)
        if (IsNonbasic(j))
            ScatterColumn(AI, j, -x[j], y);
    SolveDense(y, y, 'N');
    for (Int p = 0; p < m; p++)
        x[basis_[p]] = y[p];

    // Compute y and z[nonbasic] so that AI'y+z=c.
    for (Int p = 0; p < m; p++)
        y[p] = c[basis_[p]] - z[basis_[p]];
    SolveDense(y, y, 'T');
    for (Int j = 0; j < n+m; j++) {
        if (IsNonbasic(j))
            z[j] = c[j] - DotColumn(AI, j, y);
    }
}

void Basis::ConstructBasisFromWeights(const double* colscale, Info* info) {
    assert(colscale);
    info->errflag = 0;
    info->dependent_rows = 0;
    info->dependent_cols = 0;

    if (control_.crash_basis()) {
	bool interrupt = false;
        CrashBasis(colscale, interrupt);
	if (interrupt) {
	  info->errflag = IPX_ERROR_time_interrupt;
	  return;
	}
        // MinSingularValue is expensive and has no time check
        if (control_.Debug())
            control_.Debug()
                << Textline("Minimum singular value of crash basis:")
                << sci2(MinSingularValue()) << '\n';
        Repair(info, interrupt);
        if (info->errflag)
            return;
	if (interrupt) {
	  info->errflag = IPX_ERROR_time_interrupt;
	  return;
	}
        if (info->basis_repairs < 0) {
	  control_.hLog(" discarding crash basis\n");
	     SetToSlackBasis();
        }
        else if (info->basis_repairs > 0 && control_.Debug()) {
            control_.Debug()
                << Textline("Minimum singular value of repaired crash basis:")
                << sci2(MinSingularValue()) << '\n';
        }
    } else {
        SetToSlackBasis();
    }
    PivotFreeVariablesIntoBasis(colscale, info);
    if (info->errflag)
        return;
    PivotFixedVariablesOutOfBasis(colscale, info);
    if (info->errflag)
        return;
}

double Basis::MinSingularValue() const {
    const Int m = model_.rows();
    Vector v(m);

    // Computes maximum eigenvalue of inverse(B*B').
    double lambda = PowerMethod(
        [this](const Vector& x, Vector& fx) {
            SolveDense(x, fx, 'N');
            SolveDense(fx, fx, 'T'); }, v);
    return std::sqrt(1.0/lambda);
}

void Basis::SymbolicInvert(Int* rowcounts, Int* colcounts) const {
    ipx::SymbolicInvert(model_, basis_, rowcounts, colcounts);
}

double Basis::DensityInverse() const {
    Int m = model_.rows();
    std::vector<Int> rowcounts(m);
    SymbolicInvert(rowcounts.data(), nullptr);
    // Accumulating rowcounts would result in overflow for large LPs.
    double density = 0.0;
    for (Int i = 0; i < m; i++)
        density += 1.0*rowcounts[i]/m;
    return density/m;
}

const Model& Basis::model() const {
    return model_;
}

Int Basis::factorizations() const {
    return num_factorizations_;
}

Int Basis::updates_total() const {
    return num_updates_;
}

double Basis::frac_ftran_sparse() const {
    return 1.0 * num_ftran_sparse_ / num_ftran_;
}

double Basis::frac_btran_sparse() const {
    return 1.0 * num_btran_sparse_ / num_btran_;
}

double Basis::time_factorize() const {
    return time_factorize_;
}

double Basis::time_ftran() const {
    return time_ftran_;
}

double Basis::time_btran() const {
    return time_btran_;
}

double Basis::time_update() const {
    return time_update_;
}

double Basis::mean_fill() const {
    if (fill_factors_.empty())
        return 0.0;
    double mean = 1.0;
    Int num_factors = fill_factors_.size();
    for (double f : fill_factors_)
        mean *= std::pow(f, 1.0/num_factors);
    return mean;
}

double Basis::max_fill() const {
    if (fill_factors_.empty())
        return 0.0;
    return *std::max_element(fill_factors_.begin(), fill_factors_.end());
}

Int Basis::AdaptToSingularFactorization() {
    const Int m = model_.rows();
    const Int n = model_.cols();
    std::vector<Int> rowperm(m), colperm(m), dependent_cols;

    lu_->GetFactors(nullptr, nullptr, rowperm.data(), colperm.data(),
                    &dependent_cols);
    for (Int k : dependent_cols) {
        // Column p of the basis matrix was replaced by the i-th unit
        // column. Insert the corresponding slack variable jn into
        // position p of the basis.
        Int p = colperm[k];
        Int i = rowperm[k];
        Int jb = basis_[p];
        Int jn = n+i;
        assert(map2basis_[jn] < 0);
        basis_[p] = jn;
        map2basis_[jn] = p; // now BASIC at position p
        if (jb >= 0)
            map2basis_[jb] = -1; // now NONBASIC
    }
    return dependent_cols.size();
}

bool Basis::TightenLuPivotTol() {
    double tol = lu_->pivottol();
    if (tol <= 0.05)
        lu_->pivottol(0.1);
    else if (tol <= 0.25)
        lu_->pivottol(0.3);
    else if (tol <= 0.5)
        lu_->pivottol(0.9);
    else
        return false;
    std::stringstream h_logging_stream;
    h_logging_stream.str(std::string());
    h_logging_stream << " LU pivot tolerance tightened to " << lu_->pivottol() << '\n';
    control_.hLog(h_logging_stream);
    return true;
}

  void Basis::CrashBasis(const double* colweights, bool& interrupt) {
    const Int m = model_.rows();

    // Make a guess for a basis. Then use LU factorization with a strict
    // absolute pivot tolerance to remove dependent columns. This is not a
    // rank revealing factorization, but it detects many dependencies in
    // practice.
    std::vector<Int> cols_guessed = GuessBasis(control_, model_, colweights, interrupt);
    if (interrupt) return;

    assert((Int)cols_guessed.size() <= m);
    assert((Int)cols_guessed.size() == m); // at the moment

    // Initialize the Basis object and factorize the (partial) basis. If
    // basis_[p] is negative, the p-th column of the basis matrix is zero,
    // and a slack column will be inserted by CrashFactorize().
    std::fill(basis_.begin(), basis_.end(), -1);
    std::fill(map2basis_.begin(), map2basis_.end(), -1);
    for (size_t k = 0; k < cols_guessed.size(); k++) {
        basis_[k] = cols_guessed[k];
        assert(map2basis_[basis_[k]] == -1); // must not have duplicates
        map2basis_[basis_[k]] = k;
    }
    Int num_dropped = 0;
    CrashFactorize(&num_dropped, interrupt);
    if (interrupt) return;
    control_.Debug()
        << Textline("Number of columns dropped from guessed basis:")
        << num_dropped << '\n';
}

// Rook search for a large entry in inverse(B). If successful, returns [p,i,x]
// where x is the entry at position (p,i) of inverse(B). Notice that p
// corresponds to a column of B and i corresponds to a row of B. If overflow
// occurs, returns [-1,-1,INFINITY]. See [1] for a discussion of the algorithm.
//
// [1] N.J. Higham and S.D. Relton, "Estimating the Largest Elements of a
//     Matrix", MIMS EPrint 2015.116, University of Manchester (2015).
//
static std::tuple<Int,Int,double> InverseSearch(const Basis& basis,
                                                Vector& work) {
    const Int m = work.size();
    double inverse_max = 0.0;

    for (Int i = 0; i < m; i++)
        work[i] = 1.0/(i+1);

    while (true) {
        basis.SolveDense(work, work, 'N');
        if (!AllFinite(work))
            break;
        Int pmax = FindMaxAbs(work);
        work = 0.0;
        work[pmax] = 1.0;
        basis.SolveDense(work, work, 'T');
        if (!AllFinite(work))
            break;
        Int imax = FindMaxAbs(work);
        double inverse_entry = work[imax];
        if (std::abs(inverse_entry) <= 2.0*inverse_max)
            return std::make_tuple(pmax, imax, inverse_entry);
        inverse_max = std::abs(inverse_entry);
        work = 0.0;
        work[imax] = 1.0;
    }
    return std::make_tuple(-1,-1,INFINITY); // failure
}

void Basis::Repair(Info* info, bool& interrupt) {
    const Int m = model_.rows();
    const Int n = model_.cols();
    Vector work(m);
    info->basis_repairs = 0;

    while (true) {
        if ((info->errflag = control_.InterruptCheck()) != 0)
            return;
        std::tuple<Int,Int,double> entry = InverseSearch(*this, work);
        Int pmax = std::get<0>(entry);
        Int imax = std::get<1>(entry);
        double pivot = std::get<2>(entry);
        if (pmax < 0 || imax < 0 || !std::isfinite(pivot)) {
            info->basis_repairs = -1;
            break;
        }
        if (std::abs(pivot) < kBasisRepairThreshold)
            break;
        Int jb = basis_[pmax];
        Int jn = n + imax;
        if (!IsNonbasic(jn)) {
            info->basis_repairs = -2;
            break;
        }
        if (info->basis_repairs >= kMaxBasisRepair) {
            info->basis_repairs = -3;
            break;
        }
        SolveForUpdate(jb);
        SolveForUpdate(jn);
        CrashExchange(jb, jn, pivot, 0, nullptr, interrupt);
	if (interrupt) return;

        info->basis_repairs++;
        control_.Debug(3) << " basis repair: |pivot| = "
                      << sci2(std::abs(pivot)) << '\n';
    }
}

void Basis::CrashFactorize(Int* num_dropped, bool& interrupt) {
    const Int m = model_.rows();
    const SparseMatrix& AI = model_.AI();
    Timer timer;

    // Build column pointers for passing to LU factorization. A negative index
    // in basis_ means an empty slot. This option is kept for use by the crash
    // procedure, if an incomplete basis was constructed. The zero column in the
    // basis matrix causes a singularity in the LU factorization, so that the
    // empty slot will be replaced by a slack variable below.
    std::vector<Int> begin(m), end(m);
    for (Int i = 0; i < m; i++) {
        if (basis_[i] >= 0) {
            begin[i] = AI.begin(basis_[i]);
            end[i] = AI.end(basis_[i]);
        } else {
            begin[i] = 0;
            end[i] = 0;
        }
    }
    double highs_time_limit = control_.timeLimit();
    assert(highs_time_limit >= 0);
    lu_->timeStart(luTime());
    double basiclu_time_limit = INFINITY;
    if (highs_time_limit < INFINITY) {
      basiclu_time_limit = highs_time_limit - control_.Elapsed();
      if (basiclu_time_limit <= 0) {
	interrupt = true;
	return;
      }
    }
    lu_->timeLimit(basiclu_time_limit);
    Int flag = lu_->Factorize(begin.data(), end.data(), AI.rowidx(),
                              AI.values(), true);
    if (flag == IPX_ERROR_time_interrupt) {
      interrupt = true;
      return;
    }
    num_factorizations_++;
    fill_factors_.push_back(lu_->fill_factor());
    Int ndropped = 0;
    if (flag & 2)
        ndropped = AdaptToSingularFactorization();
    if (num_dropped)
        *num_dropped = ndropped;

    time_factorize_ += timer.Elapsed();
    factorization_is_fresh_ = true;

    #ifndef NDEBUG
    // All empty slots must have been replaced by slack variables.
    for (Int i = 0; i < m; i++)
        assert(basis_[i] >= 0);
    #endif
}

void Basis::CrashExchange(Int jb, Int jn, double tableau_entry, int sys,
                          Int* num_dropped, bool& interrupt) {
    assert(IsBasic(jb));
    assert(IsNonbasic(jn));
    if (sys > 0)                // forward system needs to be solved
        SolveForUpdate(jn);
    if (sys < 0)                // transposed system needs to be solved
        SolveForUpdate(jb);

    // Update basis.
    Int ib = PositionOf(jb);
    assert(basis_[ib] == jb);
    basis_[ib] = jn;
    map2basis_[jn] = ib;        // status now BASIC
    map2basis_[jb] = -1;        // status now NONBASIC
    num_updates_++;
    factorization_is_fresh_ = false;

    // Update factorization.
    if (num_dropped)
        *num_dropped = 0;
    Timer timer;
    Int err = lu_->Update(tableau_entry);
    time_update_ += timer.Elapsed();
    if (err != 0 || lu_->NeedFreshFactorization()) {
        control_.Debug(3) << " refactorization required in CrashExchange()\n";
        CrashFactorize(num_dropped, interrupt);
	if (interrupt) return;
    }
}

void Basis::PivotFreeVariablesIntoBasis(const double* colweights, Info* info) {
    const Int m = model_.rows();
    const Int n = model_.cols();
    IndexedVector ftran(m);
    const double dependency_tol = std::max(0.0, control_.dependency_tol());
    info->errflag = 0;
    info->dependent_cols = 0;
    Int stability_pivots = 0;

    // Maintain stack of free nonbasic variables.
    std::vector<Int> remaining;
    for (Int j = 0; j < n+m; j++) {
        if (std::isinf(colweights[j]) && map2basis_[j] < 0)
            remaining.push_back(j);
    }
    control_.Debug() << Textline("Number of free variables nonbasic:")
                  << remaining.size() << '\n';

    control_.ResetPrintInterval();
    while (!remaining.empty()) {
        Int jn = remaining.back();
        assert(std::isinf(colweights[jn]));
        assert(map2basis_[jn] < 0);
        if ((info->errflag = control_.InterruptCheck()) != 0)
            return;

        SolveForUpdate(jn, ftran);
        Int pmax = -1;
        Int pmax_nonfree = -1;
        double fmax = 0.0;
        double fmax_nonfree = 0.0;
        auto update_max = [&](Int p, double f) {
            f = std::abs(f);
            if (f > fmax) {
                fmax = f;
                pmax = p;
            }
            if (!std::isinf(colweights[basis_[p]])) {
                if (f > fmax_nonfree) {
                    fmax_nonfree = f;
                    pmax_nonfree = p;
                }
            }
        };
        for_each_nonzero(ftran, update_max);

        if (fmax > 4.0 && fmax_nonfree < 1.0) {
            Int jb = basis_[pmax];
            assert(std::isinf(colweights[jb]));
            bool exchanged;
            info->errflag = ExchangeIfStable(jb, jn, ftran[pmax], -1,
                                             &exchanged);
            if (info->errflag)
                return;
            if (!exchanged)     // factorization was unstable, try again
                continue;
            remaining.pop_back();
            remaining.push_back(jb);
            info->updates_start++;
            stability_pivots++;
        } else {
            if (fmax_nonfree <= dependency_tol) {
                // jn cannot be pivoted into the basis. If we do not have an
                // unbounded primal ray yet, then test if column jn yields one.
                // Compute the change in the primal objective that is caused by
                // a unit increase of x[jn] with corresponding adjustment of
                // free basic variables.
                if (!info->cols_inconsistent) {
                    const Vector& c = model_.c();
                    double delta_obj = c[jn];
                    auto update_delta_obj = [&](Int p, double f) {
                        Int j = basis_[p];
                        if (std::isinf(colweights[j]))
                            delta_obj -= c[j] * f;
                    };
                    for_each_nonzero(ftran, update_delta_obj);
                    if (std::abs(delta_obj) > dependency_tol) {
                        control_.Debug()
                            << Textline(
                                "Unbounded primal ray with objective change:")
                            << sci2(delta_obj) << '\n';
                        info->cols_inconsistent = true;
                    }
                }
                info->dependent_cols++;
                remaining.pop_back();
            } else {
                Int jb = basis_[pmax_nonfree];
                bool exchanged;
                info->errflag = ExchangeIfStable(jb, jn, ftran[pmax_nonfree],
                                                 -1, &exchanged);
                if (info->errflag)
                    return;
                if (!exchanged)     // factorization was unstable, try again
                    continue;
                remaining.pop_back();
                info->updates_start++;
            }
        }
	std::stringstream h_logging_stream;
	h_logging_stream.str(std::string());
	h_logging_stream << " " << remaining.size() << " free variables remaining\n";
	control_.hIntervalLog(h_logging_stream);
    }
    control_.Debug()
        << Textline("Number of free variables swapped for stability:")
        << stability_pivots << '\n';
}

void Basis::PivotFixedVariablesOutOfBasis(const double* colweights, Info* info){
    const Int m = model_.rows();
    const Int n = model_.cols();
    const SparseMatrix& AI = model_.AI();
    const Vector& lb = model_.lb();
    const Vector& ub = model_.ub();
    IndexedVector btran(m), row(n+m);
    const double dependency_tol = std::max(0.0, control_.dependency_tol());
    info->errflag = 0;
    info->dependent_rows = 0;
    Int stability_pivots = 0;

    // Build model right-hand side after subtracting fixed columns.
    // Needed for dual unboundedness test.
    Vector b_minus_fixed_columns(model_.b());
    for (Int j = 0; j < n+m; j++) {
        if (lb[j] == ub[j] && lb[j] != 0.0)
            ScatterColumn(AI, j, -lb[j], b_minus_fixed_columns);
    }

    // Maintain stack of fixed basic variables.
    std::vector<Int> remaining;
    for (Int j = 0; j < n; j++) {
        // Structural variables with zero weight must not be in the crash basis.
        if (colweights[j] == 0.0)
            assert(map2basis_[j] < 0);
    }
    for (Int j = n; j < n+m; j++) {
        if (colweights[j] == 0.0 && map2basis_[j] >= 0)
            remaining.push_back(j);
    }
    control_.Debug() << Textline("Number of fixed variables basic:")
                  << remaining.size() << '\n';

    const Int nthreads = highs::parallel::num_threads();
    control_.ResetPrintInterval();
    while (!remaining.empty()) {
        Int jb = remaining.back();
        assert(colweights[jb] == 0.0);
        assert(map2basis_[jb] >= 0);
        if ((info->errflag = control_.InterruptCheck()) != 0)
            return;

        TableauRow(jb, btran, row);
        // The row scans run in parallel blocks merged in index order, so the
        // pivot choices equal those of the serial scans.
        struct RowMax {
            double rmax = 0.0;
            double rmax_nonfixed = 0.0;
            Int jmax = -1;
            Int jmax_nonfixed = -1;
        };
        const RowMax rm = ScanNonzeros(
            row, nthreads, RowMax(),
            [&](Int j, double r, RowMax& a) {
                // Ignore structural variables with zero weight.
                if (j >= n || colweights[j] != 0.0) {
                    r = std::abs(r);
                    if (r > a.rmax) {
                        a.rmax = r;
                        a.jmax = j;
                    }
                    if (colweights[j] != 0.0) {
                        if (r > a.rmax_nonfixed) {
                            a.rmax_nonfixed = r;
                            a.jmax_nonfixed = j;
                        }
                    }
                }
            },
            [](RowMax& a, const RowMax& b) {
                if (b.rmax > a.rmax) {
                    a.rmax = b.rmax;
                    a.jmax = b.jmax;
                }
                if (b.rmax_nonfixed > a.rmax_nonfixed) {
                    a.rmax_nonfixed = b.rmax_nonfixed;
                    a.jmax_nonfixed = b.jmax_nonfixed;
                }
            });
        const Int jmax = rm.jmax;
        const double rmax = rm.rmax;
        const double rmax_nonfixed = rm.rmax_nonfixed;

        if (rmax > 4.0 && rmax_nonfixed < 1.0) {
            assert(colweights[jmax] == 0.0);
            bool exchanged;
            info->errflag = ExchangeIfStable(jb, jmax, row[jmax], 1,
                                             &exchanged);
            if (info->errflag)
                return;
            if (!exchanged)     // factorization was unstable, try again
                continue;
            remaining.pop_back();
            remaining.push_back(jmax);
            info->updates_start++;
            stability_pivots++;
        } else {
            if (rmax_nonfixed <= dependency_tol) {
                // jb cannot be pivoted out of the basis. If we do not have an
                // unbounded dual ray yet, then test if row jb-n yields one.
                // Compute the change in the dual objective that is caused by a
                // unit increase of y[jb-n] with corresponding adjustment of the
                // remaining y[i].
                if (!info->rows_inconsistent) {
		  // Fix for #280 replaces this line by next
		  // double delta_obj = Dot(btran, model_.b());
                    double delta_obj = Dot(btran, b_minus_fixed_columns);
                    if (std::abs(delta_obj) > dependency_tol) {
                        control_.Debug()
                            << Textline(
                                "Unbounded dual ray with objective change:")
                            << sci2(delta_obj) << '\n';
                        info->rows_inconsistent = true;
                    }
                }
                info->dependent_rows++;
                remaining.pop_back();
            } else {
                // jb can be exchanged by a non-fixed variable.
                // Among all numerically stable pivots, choose the one that
                // maximizes volume of the basis matrix.
                struct ScaledMax {
                    double rmax_scaled = 0.0;
                    Int jmax_scaled = -1;
                };
                const ScaledMax sm = ScanNonzeros(
                    row, nthreads, ScaledMax(),
                    [&](Int j, double r, ScaledMax& a) {
                        r = std::abs(r);
                        double rscaled = r * colweights[j];
                        if (r >= 0.1*rmax_nonfixed &&
                            rscaled > a.rmax_scaled) {
                            a.rmax_scaled = rscaled;
                            a.jmax_scaled = j;
                        }
                    },
                    [](ScaledMax& a, const ScaledMax& b) {
                        if (b.rmax_scaled > a.rmax_scaled) {
                            a.rmax_scaled = b.rmax_scaled;
                            a.jmax_scaled = b.jmax_scaled;
                        }
                    });
                const Int jmax_scaled = sm.jmax_scaled;
                assert(jmax_scaled >= 0);
                bool exchanged;
                double pivot = row[jmax_scaled];
                info->errflag = ExchangeIfStable(jb, jmax_scaled, pivot, 1,
                                                 &exchanged);
                if (info->errflag)
                    return;
                if (!exchanged)     // factorization was unstable, try again
                    continue;
                remaining.pop_back();
                info->updates_start++;
            }
        }
	std::stringstream h_logging_stream;
	h_logging_stream.str(std::string());
	h_logging_stream << Format(remaining.size(), 9) <<
	  " fixed variables remaining" << Format("", 38) <<
	  time(control_.Elapsed()) << "\n";
	control_.hIntervalLog(h_logging_stream);
    }
    control_.Debug()
        << Textline("Number of fixed variables swapped for stability:")
        << stability_pivots << '\n';
}

double luTime() { return basiclu_wallclock(); }

Vector CopyBasic(const Vector& x, const Basis& basis) {
    const Int m = basis.model().rows();
    Vector xbasic(m);
    for (Int p = 0; p < m; p++)
        xbasic[p] = x[basis[p]];
    return xbasic;
}

void Basis::reportBasisData() const {
  printf("\nBasis data\n");
  printf("    Num factorizations = %d\n", (int)this->factorizations());
  printf("    Num updates = %d\n", (int)updates_total());
  if (this->num_ftran_) 
    printf("    Average density of %7d FTRANs is %6.4f; sparse proportion = %6.4f\n",
	   (int)this->num_ftran_, this->sum_ftran_density_ / this->num_ftran_, frac_ftran_sparse());
  if (this->num_btran_) 
    printf("    Average density of %7d BTRANs is %6.4f; sparse proportion = %6.4f\n",
	   (int)this->num_btran_, this->sum_btran_density_ / this->num_btran_, frac_btran_sparse());
  printf("    Mean fill-in %11.4g\n", mean_fill());
  printf("    Max  fill-in %11.4g\n", max_fill());

}
}  // namespace ipx
