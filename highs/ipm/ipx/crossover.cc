#include "ipm/ipx/crossover.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <valarray>
#include "time.h"
#include "ipm/ipx/utils.h"

namespace ipx {

namespace {

// Safe screen for the dual push phase.
//
// A nonbasic column j can block a dual push of jb only if |step*row[j]| >=
// |z[j]|, where |step| <= |z[jb]| and |row[j]| <= sum_i |btran[i]*a_ij|. At a
// refresh, the columns with |z[j]| > cut (and the columns that can never block
// because sign_restrict[j] == 0) are left out of the watch set W. They get no
// tableau row entry, take no part in the ratio test and their z[j] is not
// updated; z[j] keeps its value at the refresh and is brought up to date as
// z[j] - a_j'(y-y0) when the column is promoted or at the next refresh. Since
// the refresh, an unwatched column has drifted by at most sum_i |a_ij|*acc[i],
// where acc[i] sums |step*btran[i]| over the pushes. Before a push, every row
// i of btran whose acc[i] + |z[jb]*btran[i]| reaches tau[i] (the least key
// |z[j]|/norm1(a_j) over its unwatched columns) promotes the unwatched
// columns with key below that bound. Hence an unwatched column satisfies
// |z[j]| > |step*row[j]| for every push and could not have blocked.
class DualPushScreen {
public:
    DualPushScreen(const Basis& basis, const int* sign_restrict, double cut)
        : basis_(basis), model_(basis.model()), sign_restrict_(sign_restrict),
          cut_(cut) {
        const Int m = model_.rows();
        const Int n = model_.cols();
        const SparseMatrix& AI = model_.AI();
        watched_.assign(n+m, 0);
        key_.resize(n+m);
        colnorm1_.resize(n+m);
        for (Int j = 0; j < n+m; j++) {
            double s = 0.0;
            for (Int p = AI.begin(j); p < AI.end(j); p++)
                s += std::abs(AI.value(p));
            colnorm1_[j] = s;
        }
        acc_.resize(m);
        tau_.resize(m);
        y0_.resize(m);
    }

    // Brings the unwatched z up to date, then chooses W from scratch.
    void Refresh(const Vector& y, Vector& z) {
        const Int m = model_.rows();
        const Int n = model_.cols();
        const double inf = INFINITY;
        if (refreshed_)
            Sync(y, z);
        y0_ = y;
        wlist_.clear();
        for (Int j = 0; j < n+m; j++) {
            watched_[j] = 0;
            key_[j] = inf;
            if (!basis_.IsNonbasic(j) || sign_restrict_[j] == 0)
                continue;
            if (std::abs(z[j]) <= cut_) {
                watched_[j] = 1;
                wlist_.push_back(j);
            } else if (colnorm1_[j] > 0.0) {
                key_[j] = std::abs(z[j]) / colnorm1_[j];
            }
        }
        // Columns with sign_restrict == 0 never block; they stay unwatched
        // with key = inf and are synced at every refresh.
        const SparseMatrix& AIt = model_.AIt();
        const Int* Ati = AIt.rowidx();
        for (Int i = 0; i < m; i++) {
            double t = inf;
            for (Int p = AIt.begin(i); p < AIt.end(i); p++)
                t = std::min(t, key_[Ati[p]]);
            tau_[i] = t;
            acc_[i] = 0.0;
        }
        refreshed_ = true;
    }

    // z[j] := z[j] - a_j'(y-y0) for every unwatched nonbasic column.
    void Sync(const Vector& y, Vector& z) {
        const Int m = model_.rows();
        const Int n = model_.cols();
        dy_.resize(m);
        bool any = false;
        for (Int i = 0; i < m; i++) {
            dy_[i] = y[i] - y0_[i];
            any = any || dy_[i] != 0.0;
        }
        if (!any)
            return;
        const SparseMatrix& AI = model_.AI();
        for (Int j = 0; j < n+m; j++) {
            if (watched_[j] || !basis_.IsNonbasic(j))
                continue;
            double d = 0.0;
            for (Int p = AI.begin(j); p < AI.end(j); p++)
                d += AI.value(p) * dy_[AI.index(p)];
            z[j] -= d;
        }
    }

    // Promotes the columns that could block a push of size |zjb| with btran.
    void Promote(const IndexedVector& btran, double zjb, const Vector& y,
                 Vector& z) {
        const double a = std::abs(zjb);
        auto check = [&](Int i, double bi) {
            const double t = (acc_[i] + a * std::abs(bi)) * kSafety;
            if (t >= tau_[i])
                PromoteRow(i, t, y, z);
        };
        for_each_nonzero(btran, check);
    }

    // Adds the push to acc and records a basis exchange (jb left, jn entered).
    void AfterPush(const IndexedVector& btran, double step, Int jb, Int jn) {
        const double a = std::abs(step);
        if (a != 0.0) {
            auto add = [&](Int i, double bi) {
                acc_[i] += a * std::abs(bi);
            };
            for_each_nonzero(btran, add);
        }
        if (jn >= 0) {
            watched_[jn] = 0;
            watched_[jb] = 1;
            wlist_.push_back(jb);
        }
    }

    const char* mask() const { return watched_.data(); }
    std::vector<Int>& wlist() { return wlist_; }

private:
    static constexpr double kSafety = 1.01;

    void PromoteRow(Int i, double t, const Vector& y, Vector& z) {
        const SparseMatrix& AIt = model_.AIt();
        const SparseMatrix& AI = model_.AI();
        const Int* Ati = AIt.rowidx();
        const double inf = INFINITY;
        double t_new = inf;
        for (Int p = AIt.begin(i); p < AIt.end(i); p++) {
            const Int j = Ati[p];
            const double kj = key_[j];
            if (kj > t) {
                t_new = std::min(t_new, kj);
                continue;
            }
            // kj is finite: j is unwatched, nonbasic and may block.
            double d = 0.0;
            for (Int q = AI.begin(j); q < AI.end(j); q++) {
                const Int k = AI.index(q);
                d += AI.value(q) * (y[k] - y0_[k]);
            }
            z[j] -= d;
            key_[j] = inf;
            watched_[j] = 1;
            wlist_.push_back(j);
        }
        tau_[i] = t_new;
    }

    const Basis& basis_;
    const Model& model_;
    const int* sign_restrict_;
    const double cut_;
    bool refreshed_{false};
    std::vector<char> watched_;
    std::vector<Int> wlist_;
    Vector key_, colnorm1_, acc_, tau_, y0_, dy_;
};

// The screen is refreshed once the push work since the last refresh (btran
// nonzeros plus tableau row entries walked) reaches kScreenRefreshWork times
// the work of one refresh (nnz(AI) + nnz(AIt) + n + m), and never before
// kScreenRefreshPushes pushes. The cut |z| <= kScreenCut * feastol chooses the
// watch set.
constexpr Int kScreenRefreshPushes = 2000;
constexpr double kScreenRefreshWork = 0.1;
constexpr double kScreenCut = 1e3;

}  // namespace

Crossover::Crossover(const Control& control) : control_(control) {}

void Crossover::PushAll(Basis* basis, Vector& x, Vector& y, Vector& z,
                        const double* weights, Info* info) {
    const Model& model = basis->model();
    const Int m = model.rows();
    const Int n = model.cols();
    const Vector& lb = model.lb();
    const Vector& ub = model.ub();
    std::vector<Int> perm = Sortperm(n+m, weights, false);

    std::stringstream h_logging_stream;
    h_logging_stream.str(std::string());
    h_logging_stream
      << Textline("Primal residual before push phase:")
      << sci2(PrimalResidual(model, x)) << '\n'
      << Textline("Dual residual before push phase:")
      << sci2(DualResidual(model, y, z)) << '\n';
    control_.hLog(h_logging_stream);

    // Run dual push phase.
    std::vector<Int> dual_superbasics;
    for (size_t p = 0; p < perm.size(); p++) {
        Int j = perm[p];
        if (basis->IsBasic(j) && z[j] != 0.0)
            dual_superbasics.push_back(j);
    }
    h_logging_stream
        << Textline("Number of dual pushes required:")
        << dual_superbasics.size() << '\n';
	control_.hLog(h_logging_stream);
    PushDual(basis, y, z, dual_superbasics, x, info);
    assert(DualInfeasibility(model, x, z) == 0.0);
    if (info->status_crossover != IPX_STATUS_optimal)
        return;

    // Run primal push phase. Because z[j]==0 for all basic variables, none of
    // the primal variables is fixed at its bound.
    std::vector<Int> primal_superbasics;
    for (size_t p = perm.size(); p > 0; p--) {
        Int j = perm[p - 1];
        if (basis->IsNonbasic(j) && x[j] != lb[j] && x[j] != ub[j] &&
            !(std::isinf(lb[j]) && std::isinf(ub[j]) && x[j] == 0.0))
            primal_superbasics.push_back(j);
    }
    h_logging_stream
        << Textline("Number of primal pushes required:")
        << primal_superbasics.size() << '\n';
	control_.hLog(h_logging_stream);
    PushPrimal(basis, x, primal_superbasics, nullptr, info);
    assert(PrimalInfeasibility(model, x) == 0.0);
    if (info->status_crossover != IPX_STATUS_optimal)
        return;

    control_.Debug()
        << Textline("Primal residual after push phase:")
        << sci2(PrimalResidual(model, x)) << '\n'
        << Textline("Dual residual after push phase:")
        << sci2(DualResidual(model, y, z)) << '\n';
    info->status_crossover = IPX_STATUS_optimal;
}

void Crossover::PushPrimal(Basis* basis, Vector& x,
                           const std::vector<Int>& variables,
                           const bool* fixed_at_bound, Info* info) {
    Timer timer;
    const Model& model = basis->model();
    const Int m = model.rows();
    const Int n = model.cols();
    const Vector& lb = model.lb();
    const Vector& ub = model.ub();
    IndexedVector ftran(m);
    const double feastol = model.dualized() ?
        control_.dfeasibility_tol() : control_.pfeasibility_tol();
    primal_pushes_ = 0;
    primal_pivots_ = 0;

    // Check that variables are nonbasic and that x satisfies bound condition.
    for (Int j : variables) {
        if (!basis->IsNonbasic(j))
            throw std::logic_error("invalid variable in Crossover::PushPrimal");
    }
    for (Int j = 0; j < n+m; j++) {
        if (x[j] < lb[j] || x[j] > ub[j])
            throw std::logic_error(
                "bound condition violated in Crossover::PushPrimal");
        if (fixed_at_bound && fixed_at_bound[j] &&
            x[j] != lb[j] && x[j] != ub[j])
            throw std::logic_error(
                "bound condition violated in Crossover::PushPrimal");
    }

    // Maintain a copy of primal basic variables and their bounds for faster
    // ratio test. Fixed-at-bound variables are handled by setting their bounds
    // equal.
    Vector xbasic  = CopyBasic(x,  *basis);
    Vector lbbasic = CopyBasic(lb, *basis);
    Vector ubbasic = CopyBasic(ub, *basis);
    if (fixed_at_bound) {
        for (Int p = 0; p < m; p++) {
            Int j = (*basis)[p];
            if (fixed_at_bound[j])
                lbbasic[p] = ubbasic[p] = x[j];
        }
    }

    control_.ResetPrintInterval();
    size_t next = 0;
    while (next < variables.size()) {
        if ((info->errflag = control_.InterruptCheck()) != 0)
            break;

        const Int jn = variables[next];
        if (x[jn] == lb[jn] || x[jn] == ub[jn] ||
            (x[jn] == 0.0 && std::isinf(lb[jn]) && std::isinf(ub[jn]))) {
            // nothing to do
            next++;
            continue;
        }
        // Choose bound to push to. If the variable has two finite bounds, move
        // to the nearer. If it has none, move to zero.
        double move_to = 0.0;
        if (std::isfinite(lb[jn]) && std::isfinite(ub[jn]))
            move_to = x[jn]-lb[jn] <= ub[jn]-x[jn] ? lb[jn] : ub[jn];
        else if (std::isfinite(lb[jn]))
            move_to = lb[jn];
        else if (std::isfinite(ub[jn]))
            move_to = ub[jn];

        // A full step is such that x[jn]-step is at its bound.
        double step = x[jn]-move_to;

        basis->SolveForUpdate(jn, ftran);
        bool block_at_lb;
        Int pblock = PrimalRatioTest(xbasic, ftran, lbbasic, ubbasic,
                                     step, feastol, &block_at_lb);
        Int jb = pblock >= 0 ? (*basis)[pblock] : -1;

        // If step was blocked, update basis and compute step size.
        if (pblock >= 0) {
            double pivot = ftran[pblock];
            assert(pivot != 0.0);
            if (std::abs(pivot) < 1e-4)
                control_.Debug(3)
                    << " |pivot| = " << sci2(std::abs(pivot)) << '\n';
            bool exchanged;
            info->errflag = basis->ExchangeIfStable(jb, jn, pivot, -1,
                                                    &exchanged);
	    if (info->errflag == IPX_ERROR_user_interrupt ||
		info->errflag == IPX_ERROR_time_interrupt) break;
            if (info->errflag) {
                control_.Debug()
                    << Textline("Minimum singular value of basis matrix:")
                    << sci2(basis->MinSingularValue()) << '\n';
                break;
            }
            if (!exchanged)     // factorization was unstable, try again
                continue;
            primal_pivots_++;
            // We must use lbbasic[pblock] and ubbasic[pblock] (and not lb[jb]
            // and ub[jb]) so that step is 0.0 if a fixed-at-bound variable
            // blocked.
            if (block_at_lb)
                step = (lbbasic[pblock]-xbasic[pblock]) / ftran[pblock];
            else
                step = (ubbasic[pblock]-xbasic[pblock]) / ftran[pblock];
        }
        // Update solution.
        if (step != 0.0) {
            auto update = [&](Int p, double pivot) {
                xbasic[p] += step * pivot;
                xbasic[p] = std::max(xbasic[p], lbbasic[p]);
                xbasic[p] = std::min(xbasic[p], ubbasic[p]);
            };
            for_each_nonzero(ftran, update);
            x[jn] -= step;
        }
        if (pblock >= 0) {
            // make clean
            x[jb] = block_at_lb ? lbbasic[pblock] : ubbasic[pblock];
            assert(std::isfinite(x[jb]));
            // Update copy of basic variables and bounds. Note: jn cannot be
            // a fixed-at-bound variable since it was pushed to a bound.
            xbasic[pblock] = x[jn];
            lbbasic[pblock] = lb[jn];
            ubbasic[pblock] = ub[jn];
        } else {
            x[jn] = move_to; // make clean
            assert(std::isfinite(x[jn]));
        }

        primal_pushes_++;
        next++;
	std::stringstream h_logging_stream;
	h_logging_stream.str(std::string());
	h_logging_stream
	  << " " << Format(static_cast<Int>(variables.size()-next), 8)
	  << " primal pushes remaining"
	  << " (" << Format(primal_pivots_, 7) << " pivots)\n";
	control_.hIntervalLog(h_logging_stream);
    }
    for (Int p = 0; p < m; p++)
        x[(*basis)[p]] = xbasic[p];

    // Set status flag.
    if (info->errflag == IPX_ERROR_user_interrupt) {
        info->errflag = 0;
	info->status_ipm = IPX_STATUS_user_interrupt;
    } else if (info->errflag == IPX_ERROR_time_interrupt) {
        info->errflag = 0;
        info->status_crossover = IPX_STATUS_time_limit;
    } else if (info->errflag != 0) {
        info->status_crossover = IPX_STATUS_failed;
    } else {
        info->status_crossover = IPX_STATUS_optimal;
    }
    time_primal_ = timer.Elapsed();
}

void Crossover::PushPrimal(Basis* basis, Vector& x,
                           const std::vector<Int>& variables,
                           const Vector& z, Info* info) {
    std::valarray<bool> bound_restrict = z != 0.0;
    PushPrimal(basis, x, variables, &bound_restrict[0], info);
}

void Crossover::PushDual(Basis* basis, Vector& y, Vector& z,
                         const std::vector<Int>& variables,
                         const int sign_restrict[], Info* info) {
    Timer timer;
    const Model& model = basis->model();
    const Int m = model.rows();
    const Int n = model.cols();
    IndexedVector btran(m), row(n+m);
    const double feastol = model.dualized() ?
        control_.pfeasibility_tol() : control_.dfeasibility_tol();
    dual_pushes_ = 0;
    dual_pivots_ = 0;

    // Check that variables are basic and that z satisfies sign condition.
    for (Int j : variables) {
        if (!basis->IsBasic(j))
            throw std::logic_error("invalid variable in Crossover::PushDual");
    }
    for (Int j = 0; j < n+m; j++) {
        if (((sign_restrict[j] & 1) && z[j] < 0.0) ||
            ((sign_restrict[j] & 2) && z[j] > 0.0))
            throw std::logic_error(
                "sign condition violated in Crossover::PushDual");
    }

    DualPushScreen screen(*basis, sign_restrict, kScreenCut * feastol);
    screen.Refresh(y, z);
    Int pushes_since_refresh = 0;
    double work_since_refresh = 0.0;
    const SparseMatrix& AIt = model.AIt();
    const double refresh_work = kScreenRefreshWork *
        (2.0 * model.AI().entries() + n + m);

    control_.ResetPrintInterval();
    size_t next = 0;
    while (next < variables.size()) {
        if ((info->errflag = control_.InterruptCheck()) != 0)
            break;
        if (pushes_since_refresh >= kScreenRefreshPushes &&
            work_since_refresh >= refresh_work) {
            screen.Refresh(y, z);
            pushes_since_refresh = 0;
            work_since_refresh = 0.0;
        }

        const Int jb = variables[next];
        if (z[jb] == 0.0) {
            // nothing to do
            next++;
            continue;
        }
        // The update operation applied below is
        // y := y + step*btran, z := z - step*row, z[jb] := z[jb] - step,
        // where row is the tableau row for variable jb. In exact arithmetic
        // this leaves A'y+z unchanged.
        // Only the watched columns can block (DualPushScreen), so the
        // tableau row is formed and z updated over them only.
        basis->SolveForUpdate(jb, btran);
        if (btran.sparse()) {
            Int walked = btran.nnz();
            const Int* bi = btran.pattern();
            for (Int k = 0; k < btran.nnz(); k++)
                walked += AIt.end(bi[k]) - AIt.begin(bi[k]);
            work_since_refresh += walked;
        } else {
            work_since_refresh += m + screen.wlist().size();
        }
        screen.Promote(btran, z[jb], y, z);
        basis->TableauRowMasked(btran, row, screen.mask(), screen.wlist());
        double step = z[jb];
        Int jn = DualRatioTest(z, row, sign_restrict, step, feastol);

        // If step was blocked, update basis and compute step size.
        if (jn >= 0) {
            assert(basis->IsNonbasic(jn));
            double pivot = row[jn];
            assert(pivot);
            if (std::abs(pivot) < 1e-4)
                control_.Debug(3)
                    << " |pivot| = " << sci2(std::abs(pivot)) << '\n';
            bool exchanged;
            info->errflag = basis->ExchangeIfStable(jb, jn, pivot, 1,
                                                    &exchanged);
	    if (info->errflag == IPX_ERROR_user_interrupt ||
		info->errflag == IPX_ERROR_time_interrupt) break;
            if (info->errflag) {
                control_.Debug()
                    << Textline("Minimum singular value of basis matrix:")
                    << sci2(basis->MinSingularValue()) << '\n';
                break;
            }
            if (!exchanged)     // factorization was unstable, try again
                continue;
            dual_pivots_++;
            step = z[jn]/row[jn];
            // Update must move z[jb] toward zero.
            if (sign_restrict[jb] & 1)
                assert(step >= 0.0);
            if (sign_restrict[jb] & 2)
                assert(step <= 0.0);
        }
        // Update solution.
        if (step != 0.0) {
            auto update_y = [&](Int i, double x) {
                y[i] += step*x;
            };
            for_each_nonzero(btran, update_y);
            auto update_z = [&](Int j, double pivot) {
                z[j] -= step * pivot;
                if (sign_restrict[j] & 1)
                    z[j] = std::max(z[j], 0.0);
                if (sign_restrict[j] & 2)
                    z[j] = std::min(z[j], 0.0);
            };
            for_each_nonzero(row, update_z);
            z[jb] -= step;
        }
        if (jn >= 0)
            z[jn] = 0.0; // make clean
        else
            assert(z[jb] == 0.0);
        screen.AfterPush(btran, step, jb, jn);

        dual_pushes_++;
        next++;
        pushes_since_refresh++;
	std::stringstream h_logging_stream;
	h_logging_stream.str(std::string());
	h_logging_stream
            << " " << Format(static_cast<Int>(variables.size()-next), 8)
            << " dual pushes remaining"
            << " (" << Format(dual_pivots_, 7) << " pivots)\n";
	control_.hIntervalLog(h_logging_stream);
    }

    screen.Sync(y, z);

    // Set status flag.
    if (info->errflag == IPX_ERROR_user_interrupt) {
        info->errflag = 0;
        info->status_ipm = IPX_STATUS_user_interrupt;
    } else if (info->errflag == IPX_ERROR_time_interrupt) {
        info->errflag = 0;
        info->status_crossover = IPX_STATUS_time_limit;
    } else if (info->errflag != 0) {
        info->status_crossover = IPX_STATUS_failed;
    } else {
        info->status_crossover = IPX_STATUS_optimal;
    }
    time_dual_ = timer.Elapsed();
}

void Crossover::PushDual(Basis* basis, Vector& y, Vector& z,
                         const std::vector<Int>& variables,
                         const Vector& x, Info* info) {
    const Model& model = basis->model();
    const Int m = model.rows();
    const Int n = model.cols();
    const Vector& lb = model.lb();
    const Vector& ub = model.ub();

    std::vector<int> sign_restrict(n+m);
    for (size_t j = 0; j < sign_restrict.size(); j++) {
        if (x[j] != ub[j]) sign_restrict[j] |= 1;
        if (x[j] != lb[j]) sign_restrict[j] |= 2;
    }
    PushDual(basis, y, z, variables, sign_restrict.data(), info);
}

Int Crossover::PrimalRatioTest(const Vector& xbasic, const IndexedVector& ftran,
                               const Vector& lbbasic, const Vector& ubbasic,
                               double step, double feastol, bool* block_at_lb) {
    Int pblock = -1;            // return value
    *block_at_lb = true;

    // First pass: determine maximum step size exploiting feasibility tol.
    auto update_step = [&](Int p, double pivot) {
        if (std::abs(pivot) > kPivotZeroTol) {
            // test block at lower bound
            if (xbasic[p] + step*pivot < lbbasic[p]-feastol) {
                step = (lbbasic[p]-xbasic[p]-feastol) / pivot;
                pblock = p;
                *block_at_lb = true;
            }
            // test block at upper bound
            if (xbasic[p] + step*pivot > ubbasic[p]+feastol) {
                step = (ubbasic[p]-xbasic[p]+feastol) / pivot;
                pblock = p;
                *block_at_lb = false;
            }
        }
    };
    for_each_nonzero(ftran, update_step);

    // If the step was not blocked, we are done.
    if (pblock < 0)
        return pblock;

    // Second pass: choose maximum pivot among all that block within step.
    pblock = -1;
    double max_pivot = kPivotZeroTol;
    auto update_max = [&](Int p, double pivot) {
        if (std::abs(pivot) > max_pivot) {
            // test block at lower bound
            if (step*pivot < 0.0) {
                double step_p = (lbbasic[p]-xbasic[p]) / pivot;
                if (std::abs(step_p) <= std::abs(step)) {
                    pblock = p;
                    *block_at_lb = true;
                    max_pivot = std::abs(pivot);
                }
            }
            // test block at upper bound
            if (step*pivot > 0.0) {
                double step_p = (ubbasic[p]-xbasic[p]) / pivot;
                if (std::abs(step_p) <= std::abs(step)) {
                    pblock = p;
                    *block_at_lb = false;
                    max_pivot = std::abs(pivot);
                }
            }
        }
    };
    for_each_nonzero(ftran, update_max);
    assert(pblock >= 0);
    return pblock;
}

Int Crossover::DualRatioTest(const Vector& z, const IndexedVector& row,
                             const int sign_restrict[], double step,
                             double feastol) {
    Int jblock = -1;            // return value

    // First pass: determine maximum step size exploiting feasibility tol.
    auto update_step = [&](Int j, double pivot) {
        if (std::abs(pivot) > kPivotZeroTol) {
            if ((sign_restrict[j] & 1) && z[j]-step*pivot < -feastol) {
                step = (z[j]+feastol) / pivot;
                jblock = j;
                assert(z[j] >= 0.0);
                assert(step*pivot > 0.0);
            }
            if ((sign_restrict[j] & 2) && z[j]-step*pivot > feastol) {
                step = (z[j]-feastol) / pivot;
                jblock = j;
                assert(z[j] <= 0.0);
                assert(step*pivot < 0.0);
            }
        }
    };
    for_each_nonzero(row, update_step);

    // If step was not block, we are done.
    if (jblock < 0)
        return jblock;

    // Second pass: choose maximum pivot among all that block within step.
    jblock = -1;
    double max_pivot = kPivotZeroTol;
    auto update_max = [&](Int j, double pivot) {
        if (std::abs(pivot) > max_pivot &&
            std::abs(z[j]/pivot) <= std::abs(step)) {
            if ((sign_restrict[j] & 1) && step*pivot > 0.0) {
                jblock = j;
                max_pivot = std::abs(pivot);
            }
            if ((sign_restrict[j] & 2) && step*pivot < 0.0) {
                jblock = j;
                max_pivot = std::abs(pivot);
            }
        }
    };
    for_each_nonzero(row, update_max);
    assert(jblock >= 0);
    return jblock;
}

}  // namespace ipx
