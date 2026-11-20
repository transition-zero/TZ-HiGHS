#include "Iterate.h"

#include <cmath>
#include <cstdlib>
#include <functional>

#include "Parameters.h"
#include "ipm/IpxWrapper.h"
#include "ipm/hipo/factorhighs/FactorHighsSettings.h"
#include "model/HighsHessianUtils.h"
#include "parallel/HighsParallel.h"

namespace hipo {

NewtonDir::NewtonDir(Int m, Int n)
    : x(n, 0.0), y(m, 0.0), xl(n, 0.0), xu(n, 0.0), zl(n, 0.0), zu(n, 0.0) {}

void NewtonDir::clear() {
  std::fill(x.begin(), x.end(), 0.0);
  std::fill(y.begin(), y.end(), 0.0);
  std::fill(xl.begin(), xl.end(), 0.0);
  std::fill(xu.begin(), xu.end(), 0.0);
  std::fill(zl.begin(), zl.end(), 0.0);
  std::fill(zu.begin(), zu.end(), 0.0);
}

void NewtonDir::add(const NewtonDir& d) {
  vectorAdd(x, 1.0, d.x, 1.0);
  vectorAdd(y, 1.0, d.y, 1.0);
  vectorAdd(xl, 1.0, d.xl, 1.0);
  vectorAdd(xu, 1.0, d.xu, 1.0);
  vectorAdd(zl, 1.0, d.zl, 1.0);
  vectorAdd(zu, 1.0, d.zu, 1.0);
}

static void sumInto(std::vector<double>& v, const std::vector<double>& a,
                    const std::vector<double>& b) {
  const Int size = static_cast<Int>(v.size());
  for (Int i = 0; i < size; ++i) v[i] = a[i] + b[i];
}

void NewtonDir::setSum(const NewtonDir& a, const NewtonDir& b) {
  sumInto(x, a.x, b.x);
  sumInto(y, a.y, b.y);
  sumInto(xl, a.xl, b.xl);
  sumInto(xu, a.xu, b.xu);
  sumInto(zl, a.zl, b.zl);
  sumInto(zu, a.zu, b.zu);
}

void NewtonDir::swap(NewtonDir& d) {
  x.swap(d.x);
  y.swap(d.y);
  xl.swap(d.xl);
  xu.swap(d.xu);
  zl.swap(d.zl);
  zu.swap(d.zu);
}

Iterate::Iterate(Model& model_input, Info& info_input, Regularisation& r)
    : model{model_input},
      info{info_input},
      delta(model.m(), model.n()),
      regul{r} {
  clearIter();
  clearRes();
  clearIres();
  best_mu = 0;
}

bool Iterate::isNan() const {
  return (isNanVector(x) || isNanVector(xl) || isNanVector(xu) ||
          isNanVector(y) || isNanVector(zl) || isNanVector(zu));
}
bool Iterate::isInf() const {
  return (isInfVector(x) || isInfVector(xl) || isInfVector(xu) ||
          isInfVector(y) || isInfVector(zl) || isInfVector(zu));
}
bool Iterate::isFinite() const {
  return (isFiniteVector(x) && isFiniteVector(xl) && isFiniteVector(xu) &&
          isFiniteVector(y) && isFiniteVector(zl) && isFiniteVector(zu));
}
bool Iterate::hasNegativeComponent() const {
  // same test as Solver::checkIterate, without branches
  const Int n = model.n();
  bool negative = false;
  for (Int i = 0; i < n; ++i) {
    const bool lb = model.hasLb(i);
    const bool ub = model.hasUb(i);
    negative |= (lb & ((xl[i] < 0) | (zl[i] < 0))) |
                (ub & ((xu[i] < 0) | (zu[i] < 0)));
  }
  return negative;
}
bool Iterate::isResNan() const {
  return (isNanVector(res.r1) || isNanVector(res.r2) || isNanVector(res.r3) ||
          isNanVector(res.r4) || isNanVector(res.r5) || isNanVector(res.r6));
}
bool Iterate::isResInf() const {
  return (isInfVector(res.r1) || isInfVector(res.r2) || isInfVector(res.r3) ||
          isInfVector(res.r4) || isInfVector(res.r5) || isInfVector(res.r6));
}
bool Iterate::isDirNan(const NewtonDir& d) const {
  return (isNanVector(d.x) || isNanVector(d.xl) || isNanVector(d.xu) ||
          isNanVector(d.y) || isNanVector(d.zl) || isNanVector(d.zu));
}
bool Iterate::isDirInf(const NewtonDir& d) const {
  return (isInfVector(d.x) || isInfVector(d.xl) || isInfVector(d.xu) ||
          isInfVector(d.y) || isInfVector(d.zl) || isInfVector(d.zu));
}
bool Iterate::isDirFinite(const NewtonDir& d) const {
  return (isFiniteVector(d.x) && isFiniteVector(d.xl) &&
          isFiniteVector(d.xu) && isFiniteVector(d.y) &&
          isFiniteVector(d.zl) && isFiniteVector(d.zu));
}

void Iterate::computeMu() {
  mu = 0.0;
  Int number_finite_bounds{};
  model.forUbSegments(0, model.n(), [&](Int s0, Int s1, bool has_ub) {
    for (Int i = s0; i < s1; ++i) {
      if (model.hasLb(i)) {
        mu += xl[i] * zl[i];
        ++number_finite_bounds;
      }
      if (has_ub) {
        mu += xu[i] * zu[i];
        ++number_finite_bounds;
      }
    }
  });
  mu /= number_finite_bounds;

  if (best_mu > 0.0)
    best_mu = std::min(best_mu, mu);
  else
    best_mu = mu;
}
void Iterate::computeScaling() {
  scaling.resize(model.n());

  forBlocks(model.n(), [&](Int begin, Int end) {
    model.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
      for (Int i = s0; i < s1; ++i) {
        double s = 0.0;
        if (model.hasLb(i)) s += zl[i] / xl[i];
        if (has_ub) s += zu[i] / xu[i];

        // slow down the growth of theta
        if (s < 1e-12) s = sqrt(1e-12 * s);
        scaling[i] = s;
      }
    });
  });

  scalingDiagnostics();
}
bool Iterate::scalingSerial() const {
  return model.n() < 2 * kParallelRefineBlock || !parallelRefine();
}
void Iterate::useScalingNext() {
  scaling.swap(scaling_next);
  scaling_next_valid = false;
  scalingDiagnostics();
}
void Iterate::scalingDiagnostics() {
  if (!diagnostics) return;

  // compute extremes of theta = 1 / scaling over the nonzero entries. The
  // entries are positive, +inf or NaN (a sum of quotients of positive values,
  // checked by checkIterate), and 1 / d is decreasing and correctly rounded,
  // so min theta = 1 / max d and max theta = 1 / min d, without a division
  // per entry. NaNs are skipped as by std::min / std::max.
  double max_d = 0.0;
  double min_d = kHighsInf;
  for (double d : scaling) {
    if (d > max_d) max_d = d;
    if (d < min_d && d != 0.0) min_d = d;
  }
  data.back().min_theta = 1.0 / max_d;
  data.back().max_theta = 1.0 / min_d;
}
void Iterate::products() {
  double& min_prod = data.back().min_prod;
  double& max_prod = data.back().max_prod;
  Int& num_small = data.back().num_small_prod;
  Int& num_large = data.back().num_large_prod;

  min_prod = kHighsInf;
  max_prod = 0.0;
  num_small = 0;
  num_large = 0;

  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) {
      double prod = xl[i] * zl[i] / mu;
      min_prod = std::min(min_prod, prod);
      max_prod = std::max(max_prod, prod);
      if (prod < kSmallProduct) ++num_small;
      if (prod > kLargeProduct) ++num_large;
    }
    if (model.hasUb(i)) {
      double prod = xu[i] * zu[i] / mu;
      min_prod = std::min(min_prod, prod);
      max_prod = std::max(max_prod, prod);
      if (prod < kSmallProduct) ++num_small;
      if (prod > kLargeProduct) ++num_large;
    }
  }
}

void Iterate::indicators() {
  primalObj();
  dualObj();
  primalInfeasUnscaled();
  dualInfeasUnscaled();
  pdGap();
  if (diagnostics) products();
}

void Iterate::primalObj() {
  pobj = model.offset() + dotProd(x, model.c());
  if (model.qp()) pobj += model.sense() * model.Q().objectiveValue(x);
  pobj /= model.objScale();
}
void Iterate::dualObj() {
  dobj = model.offset() + dotProd(y, model.b());
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) dobj += model.lb(i) * zl[i];
    if (model.hasUb(i)) dobj -= model.ub(i) * zu[i];
  }
  if (model.qp()) dobj -= model.sense() * model.Q().objectiveValue(x);
  dobj /= model.objScale();
}
void Iterate::pdGap() {
  // relative primal-dual gap
  // Uses the offset-free objectives.
  // Assume pobj = offset + p, dobj = offset + d.
  // If |offset| >> |p|,|d| then |pobj+dobj| ~ 2*offset and the gap gets small
  // much earlier than it should.
  // If offset ~ -p, -d, then |pobj+dobj| ~ 0, so the gap gets small much later
  // than it should.
  pdgap = std::abs(pobj - dobj) /
          (1.0 + 0.5 * std::abs(pobj + dobj - 2 * model.offset()));
}

void Iterate::primalInfeas() {
  // relative infinity norm of scaled primal residuals
  pinf = infNorm(res.r1);
  pinf = std::max(pinf, infNorm(res.r2));
  pinf = std::max(pinf, infNorm(res.r3));
  pinf /= (1.0 + model.normScaledRhs());
}
void Iterate::dualInfeas() {
  // relative infinity norm of scaled dual residual
  dinf = infNorm(res.r4) / (1.0 + model.normScaledObj());
}
void Iterate::primalInfeasUnscaled() {
  // relative infinity norm of unscaled primal residuals
  pinf = 0.0;
  for (Int i = 0; i < model.m(); ++i) {
    double val = std::abs(res.r1[i]);
    if (model.scaled()) val /= model.rowScale(i);
    pinf = std::max(pinf, val);
  }
  for (Int i = 0; i < model.n(); ++i) {
    double val = std::abs(res.r2[i]);
    if (model.scaled()) val *= model.colScale(i);
    pinf = std::max(pinf, val);

    val = std::abs(res.r3[i]);
    if (model.scaled()) val *= model.colScale(i);
    pinf = std::max(pinf, val);
  }
  pinf /= (1.0 + model.normUnscaledRhs());
}
void Iterate::dualInfeasUnscaled() {
  // relative infinity norm of unscaled dual residual
  dinf = 0.0;
  for (Int i = 0; i < model.n(); ++i) {
    double val = std::abs(res.r4[i]);
    if (model.scaled()) val /= model.colScale(i);
    dinf = std::max(dinf, val);
  }
  dinf /= model.objScale() * (1.0 + model.normUnscaledObj());
}

void Iterate::residual1234() {
  res7_pre_for = nullptr;
  Clock clock;

  // res1
  res.r1 = model.b();
  model.A().alphaProductPlusY(-1.0, x, res.r1);

  // res2
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i))
      res.r2[i] = model.lb(i) - x[i] + xl[i];
    else
      res.r2[i] = 0.0;
  }

  // res3
  model.forUbSegments(0, model.n(), [&](Int s0, Int s1, bool has_ub) {
    if (has_ub)
      for (Int i = s0; i < s1; ++i) res.r3[i] = model.ub(i) - x[i] - xu[i];
    else
      for (Int i = s0; i < s1; ++i) res.r3[i] = 0.0;
  });

  // res4
  res.r4 = model.c();
  model.A().alphaProductPlusY(-1.0, y, res.r4, true);
  model.forUbSegments(0, model.n(), [&](Int s0, Int s1, bool has_ub) {
    for (Int i = s0; i < s1; ++i) {
      if (model.hasLb(i)) res.r4[i] -= zl[i];
      if (has_ub) res.r4[i] += zu[i];
    }
  });
  if (model.qp()) model.Q().alphaProductPlusY(model.sense(), x, res.r4);

  info.times[kResidualsTime] += clock.stop();
}
void Iterate::residual56(double sigma) {
  Clock clock;

  // res7 of res is built in the same blocks, while r5 / r6 are in cache
  res7_pre.resize(model.n());
  double* res7 = res7_pre.data();
  forBlocks(model.n(), [&](Int begin, Int end) {
    // res5
    for (Int i = begin; i < end; ++i) {
      if (model.hasLb(i))
        res.r5[i] = sigma * mu - xl[i] * zl[i];
      else
        res.r5[i] = 0.0;
    }
    // res6
    model.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
      if (has_ub)
        for (Int i = s0; i < s1; ++i) res.r6[i] = sigma * mu - xu[i] * zu[i];
      else
        for (Int i = s0; i < s1; ++i) res.r6[i] = 0.0;
    });
    residual7Range(res, res7, begin, end);
  });
  res7_pre_for = &res;

  info.times[kResidualsTime] += clock.stop();
}

void Iterate::residual7Range(const Residuals& r, double* res7, Int begin,
                             Int end) const {
  model.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
    for (Int i = s0; i < s1; ++i) {
      double v = r.r4[i];
      if (model.hasLb(i)) v -= ((r.r5[i] + zl[i] * r.r2[i]) / xl[i]);
      if (has_ub) v += ((r.r6[i] - zu[i] * r.r3[i]) / xu[i]);
      res7[i] = v;
    }
  });
}

void Iterate::residual7(const Residuals& r, std::vector<double>& res7) const {
  res7.resize(model.n());
  double* p = res7.data();
  forBlocks(model.n(),
            [&](Int begin, Int end) { residual7Range(r, p, begin, end); });
}
void Iterate::residual8(const Residuals& r, const std::vector<double>& res7,
                        std::vector<double>& res8, std::vector<double>& temp) {
  // temp = (Theta^-1+Rp+Q)^-1 * res7
  temp.resize(model.n());
  forBlocks(model.n(), [&](Int begin, Int end) {
    for (Int i = begin; i < end; ++i) {
      double denom = scaling[i] + regul.primal;
      if (model.qp()) denom += model.sense() * model.Q().diag(i);
      temp[i] = res7[i] / denom;
    }
  });

  // res8 = res1 + A * temp
  if (parallelNE()) {
    productRowsParallel(1.0, temp, r.r1, res8);
  } else {
    res8 = r.r1;
    model.A().alphaProductPlusY(1.0, temp, res8);
  }
}

void Iterate::productRowsParallel(double alpha, const std::vector<double>& v,
                                  const std::vector<double>& y0,
                                  std::vector<double>& y) {
  buildRowCopy();
  const Int m = model.m();
  y.resize(m);
  const HighsInt* At_start = At_start_.data();
  const HighsInt* At_index = At_index_.data();
  const double* At_value = At_value_.data();
  const double* vp = v.data();
  const double* y0p = y0.data();
  double* yp = y.data();
  const Int blocks = (m + kParallelRefineBlock - 1) / kParallelRefineBlock;
  highs::parallel::for_each(
      0, blocks,
      [&](Int start, Int end) {
        for (Int block = start; block < end; ++block) {
          const Int begin = block * kParallelRefineBlock;
          const Int last = std::min(m, begin + kParallelRefineBlock);
          for (Int row = begin; row < last; ++row) {
            double y_row = y0p[row];
            for (HighsInt el = At_start[row]; el < At_start[row + 1]; ++el)
              y_row += alpha * At_value[el] * vp[At_index[el]];
            yp[row] = y_row;
          }
        }
      },
      parvecGrain(blocks));
}

void Iterate::buildRowCopy() {
  const Int m = model.m();
  const Int n = model.n();
  if (static_cast<Int>(At_start_.size()) == m + 1) return;
  const HighsSparseMatrix& A = model.A();
  At_start_.assign(m + 1, 0);
  At_index_.resize(A.numNz());
  At_value_.resize(A.numNz());
  for (HighsInt el = 0; el < A.start_[n]; ++el) ++At_start_[A.index_[el] + 1];
  for (Int i = 0; i < m; ++i) At_start_[i + 1] += At_start_[i];
  std::vector<HighsInt> next(At_start_.begin(), At_start_.end() - 1);
  for (Int col = 0; col < n; ++col) {
    for (HighsInt el = A.start_[col]; el < A.start_[col + 1]; ++el) {
      const HighsInt pos = next[A.index_[el]]++;
      At_index_[pos] = col;
      At_value_[pos] = A.value_[el];
    }
  }
}

void Iterate::clearIter() {
  x.assign(model.n(), 0.0);
  xl.assign(model.n(), 0.0);
  xu.assign(model.n(), 0.0);
  y.assign(model.m(), 0.0);
  zl.assign(model.n(), 0.0);
  zu.assign(model.n(), 0.0);
}
void Iterate::clearRes() {
  res.r1.assign(model.m(), 0.0);
  res.r2.assign(model.n(), 0.0);
  res.r3.assign(model.n(), 0.0);
  res.r4.assign(model.n(), 0.0);
  res.r5.assign(model.n(), 0.0);
  res.r6.assign(model.n(), 0.0);
}
void Iterate::clearDir() { delta.clear(); }
void Iterate::clearIres() {
  ires.r1.assign(model.m(), 0.0);
  ires.r2.assign(model.n(), 0.0);
  ires.r3.assign(model.n(), 0.0);
  ires.r4.assign(model.n(), 0.0);
  ires.r5.assign(model.n(), 0.0);
  ires.r6.assign(model.n(), 0.0);
}

void Iterate::dropToComplementarity(std::vector<double>& x_cmp,
                                    std::vector<double>& y_cmp,
                                    std::vector<double>& z_cmp) const {
  x_cmp.assign(model.n(), 0.0);
  z_cmp.assign(model.n(), 0.0);
  y_cmp = y;

  for (Int j = 0; j < model.n(); ++j) {
    // value of x_[j] within bounds
    double xj = std::max(x[j], model.lb(j));
    xj = std::min(xj, model.ub(j));

    // FIXED VARIABLE
    if (model.lb(j) == model.ub(j)) {
      x_cmp[j] = model.lb(j);
      z_cmp[j] = zl[j] - zu[j];
    }

    // BOTH BOUNDS FINITE
    else if (model.hasLb(j) && model.hasUb(j)) {
      if (zl[j] * xu[j] >= zu[j] * xl[j]) {
        // xlj/zlj <= xuj/zuj
        // Primal lower is smaller than primal upper, wrt respective duals
        if (zl[j] >= xl[j]) {
          // drop x to lower bound, set z positive
          x_cmp[j] = model.lb(j);
          z_cmp[j] = std::max(0.0, zl[j] - zu[j]);
        } else {
          // drop z to zero, set x within bounds
          x_cmp[j] = xj;
          z_cmp[j] = 0.0;
        }
      } else {
        // xuj/zuj < xlj/zlj
        // Primal upper is smaller than primal lower, wrt respective duals
        if (zu[j] >= xu[j]) {
          // drop x to upper bound, set z negative
          x_cmp[j] = model.ub(j);
          z_cmp[j] = std::min(0.0, zl[j] - zu[j]);
        } else {
          // drop z to zero, set x within bounds
          x_cmp[j] = xj;
          z_cmp[j] = 0.0;
        }
      }
    }

    // LOWER BOUND FINITE
    else if (model.hasLb(j)) {
      if (zl[j] >= xl[j]) {
        // drop x to lower bound, set z positive
        x_cmp[j] = model.lb(j);
        z_cmp[j] = std::max(0.0, zl[j] - zu[j]);
      } else {
        // drop z to zero, set x within bounds
        x_cmp[j] = xj;
        z_cmp[j] = 0.0;
      }
    }

    // UPPER BOUND FINITE
    else if (model.hasUb(j)) {
      if (zu[j] >= xu[j]) {
        // drop x to upper bound, set z negative
        x_cmp[j] = model.ub(j);
        z_cmp[j] = std::min(0.0, zl[j] - zu[j]);
      } else {
        // drop z to zero, set x within bounds
        x_cmp[j] = xj;
        z_cmp[j] = 0.0;
      }
    }

    // NO BOUNDS
    else {
      x_cmp[j] = xj;
      z_cmp[j] = 0.0;
    }
  }
}

double Iterate::infeasAfterDropping() const {
  // Compute estimate of residuals after dropping to complementarity (taken from
  // ipx).

  double pinf_max = 0.0;
  double dinf_max = 0.0;

  for (Int j = 0; j < model.n(); ++j) {
    double xdrop = 0.0;
    double zdrop = 0.0;

    if (model.hasLb(j) && model.hasUb(j)) {
      // BOTH BOUNDS FINITE
      if (zl[j] * xu[j] >= zu[j] * xl[j]) {
        if (zl[j] >= xl[j])
          xdrop = x[j] - model.lb(j);
        else
          zdrop = zl[j] - zu[j];
      } else {
        if (zu[j] >= xu[j])
          xdrop = x[j] - model.ub(j);
        else
          zdrop = zl[j] - zu[j];
      }
    }

    // LOWER BOUND FINITE
    else if (model.hasLb(j)) {
      if (zl[j] >= xl[j])
        xdrop = x[j] - model.lb(j);
      else {
        // zu[j] is zero
        zdrop = zl[j];
      }
    }

    // UPPER BOUND FINITE
    else if (model.hasUb(j)) {
      if (zu[j] >= xu[j])
        xdrop = x[j] - model.ub(j);
      else {
        // zl[j] is zero
        zdrop = -zu[j];
      }
    }

    // largest entry in column j of A
    double Amax = 0.0;
    for (Int el = model.A().start_[j]; el < model.A().start_[j + 1]; ++el)
      Amax = std::max(Amax, std::abs(model.A().value_[el]));

    pinf_max = std::max(pinf_max, std::abs(xdrop) * Amax);
    dinf_max = std::max(dinf_max, std::abs(zdrop));
  }

  pinf_max /= (1.0 + model.normScaledRhs());
  dinf_max /= (1.0 + model.normScaledObj());

  return std::max(pinf_max, dinf_max);
}

void Iterate::finalResiduals() const {
  // If ipx has been used, the information is already available, otherwise,
  // compute it.

  if (!info.ipx_used) {
    info.p_obj = pobj;
    info.d_obj = dobj;
    info.pd_gap = pdgap;

    double& pinf = info.p_res_abs;
    for (Int i = 0; i < model.m(); ++i) {
      double val = std::abs(res.r1[i]);
      if (model.scaled()) val /= model.rowScale(i);
      pinf = std::max(pinf, val);
    }
    for (Int i = 0; i < model.n(); ++i) {
      double val = std::abs(res.r2[i]);
      if (model.scaled()) val *= model.colScale(i);
      pinf = std::max(pinf, val);

      val = std::abs(res.r3[i]);
      if (model.scaled()) val *= model.colScale(i);
      pinf = std::max(pinf, val);
    }
    info.p_res_rel = pinf / (1.0 + model.normUnscaledRhs());

    double& dinf = info.d_res_abs;
    for (Int i = 0; i < model.n(); ++i) {
      double val = std::abs(res.r4[i]);
      if (model.scaled()) val /= model.colScale(i);
      dinf = std::max(dinf, val);
    }
    dinf /= model.objScale();
    info.d_res_rel = dinf / (1.0 + model.normUnscaledObj());

  } else {
    info.p_res_abs = info.ipx_info.abs_presidual;
    info.p_res_rel = info.ipx_info.rel_presidual;
    info.d_res_abs = info.ipx_info.abs_dresidual;
    info.d_res_rel = info.ipx_info.rel_dresidual;
    info.p_obj = info.ipx_info.pobjval;
    info.d_obj = info.ipx_info.dobjval;
    info.pd_gap = std::abs(info.ipx_info.rel_objgap);
  }
}

void Iterate::getReg(LinearSolver& LS, const std::string& nla) {
  if (nla == kHipoNormalEqString)
    total_reg.resize(model.m());
  else
    total_reg.resize(model.m() + model.n());

  // extract regularisation
  LS.getReg(total_reg);

  // easy access to primal/dual regularisation
  if (nla == kHipoNormalEqString) {
    Rp = nullptr;
    Rd = total_reg.data();
  } else {
    Rp = total_reg.data();
    Rd = model.m() > 0 ? &total_reg[model.n()] : nullptr;
  }
}

// Parallel vector passes on factor-light models with a large A as well
static bool parvecLight() { return true; }

// Task cap of the vector passes on factor-light models
static Int parvecLightTasks() { return kParallelVecLightTasks; }

Int Iterate::parvecGrain(Int blocks) const {
  if (refine_factor_heavy) return 1;
  const Int n = std::max<Int>(
      1, std::min<Int>(parvecLightTasks(), highs::parallel::num_threads()));
  return std::max<Int>(1, (blocks + n - 1) / n);
}

bool Iterate::parallelRefine() const {
  const Int nnz = model.A().numNz();
  const bool heavy =
      refine_factor_heavy || (parvecLight() && nnz >= kParallelNEMinNnz);
  return heavy && highs::parallel::num_threads() > 1 &&
         nnz >= kParallelRefineMinNnz;
}

bool Iterate::parallelLarge() const {
  return model.A().numNz() >= kParallelNEMinNnz &&
         model.n() >= 2 * kParallelRefineBlock &&
         model.m() >= 2 * kParallelRefineBlock && parallelRefine();
}

bool Iterate::parallelNE() const {
  return normal_eq && model.A().numNz() >= kParallelNEMinNnz &&
         model.m() >= 2 * kParallelRefineBlock && parallelRefine();
}

// Columns [begin, end) of residuals6x6Parallel: ires2-6 and |A^T|*|dy|,
// stored at abs_out[col - off]
void Iterate::residualCols(const NewtonDir& d, Int begin, Int end,
                           double* abs_out, Int off) {
  const HighsSparseMatrix& A = model.A();
  const double alpha = -1.0;
  const double* dx = d.x.data();
  const double* dy = d.y.data();
  const double* dxl = d.xl.data();
  const double* dxu = d.xu.data();
  const double* dzl = d.zl.data();
  const double* dzu = d.zu.data();
  for (Int i = begin; i < end; ++i)
    if (model.hasLb(i))
      ires.r2[i] = res.r2[i] - dx[i] + dxl[i];
    else
      ires.r2[i] = 0.0;
  model.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
    if (has_ub)
      for (Int i = s0; i < s1; ++i) ires.r3[i] = res.r3[i] - dx[i] - dxu[i];
    else
      for (Int i = s0; i < s1; ++i) ires.r3[i] = 0.0;
  });
  for (Int i = begin; i < end; ++i) ires.r4[i] = res.r4[i];
  model.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
    for (Int i = s0; i < s1; ++i) {
      if (model.hasLb(i)) ires.r4[i] -= dzl[i];
      if (has_ub) ires.r4[i] += dzu[i];
    }
  });
  const HighsInt* A_start = A.start_.data();
  const HighsInt* A_index = A.index_.data();
  const double* A_value = A.value_.data();
  double* r4 = ires.r4.data();
  double* abs_At = abs_out;
  for (Int col = begin; col < end; ++col) {
    double r4_col = r4[col];
    double abs_At_col = 0.0;
    for (HighsInt el = A_start[col]; el < A_start[col + 1]; ++el) {
      const double val = A_value[el];
      const double dy_row = dy[A_index[el]];
      r4_col += alpha * val * dy_row;
      abs_At_col += std::abs(val) * std::abs(dy_row);
    }
    r4[col] = r4_col;
    abs_At[col - off] = abs_At_col;
  }
  for (Int i = begin; i < end; ++i) {
    double reg_p = Rp ? Rp[i] : regul.primal;
    ires.r4[i] += reg_p * dx[i];
  }
  for (Int i = begin; i < end; ++i) {
    if (model.hasLb(i))
      ires.r5[i] = res.r5[i] - zl[i] * dxl[i] - xl[i] * dzl[i];
    else
      ires.r5[i] = 0.0;
  }
  model.forUbSegments(begin, end, [&](Int s0, Int s1, bool has_ub) {
    if (has_ub)
      for (Int i = s0; i < s1; ++i)
        ires.r6[i] = res.r6[i] - zu[i] * dxu[i] - xu[i] * dzu[i];
    else
      for (Int i = s0; i < s1; ++i) ires.r6[i] = 0.0;
  });
  if (res7_fuse) residual7Range(ires, res7_pre.data(), begin, end);
}

// Rows [begin, end) of residuals6x6Parallel: ires1 and |A|*|dx|, stored at
// abs_out[row - off]
void Iterate::residualRows(const NewtonDir& d, Int begin, Int end,
                           double* abs_out, Int off) {
  const double alpha = -1.0;
  const double* dx = d.x.data();
  const double* dy = d.y.data();
  const HighsInt* At_start = At_start_.data();
  const HighsInt* At_index = At_index_.data();
  const double* At_value = At_value_.data();
  double* r1 = ires.r1.data();
  double* abs_A = abs_out;
  for (Int row = begin; row < end; ++row) {
    double r1_row = res.r1[row];
    double abs_A_row = 0.0;
    for (HighsInt el = At_start[row]; el < At_start[row + 1]; ++el) {
      const double val = At_value[el];
      const double dx_col = dx[At_index[el]];
      r1_row += alpha * val * dx_col;
      abs_A_row += std::abs(val) * std::abs(dx_col);
    }
    r1[row] = r1_row;
    abs_A[row - off] = abs_A_row;
  }
  for (Int i = begin; i < end; ++i) ires.r1[i] -= Rd[i] * dy[i];
}

void Iterate::residuals6x6Parallel(const NewtonDir& d) {
  res7_pre_for = nullptr;
  // Same results as the serial code, bit for bit: each entry is computed with
  // the same expressions in the same order. ires1 and |A|*|dx| use a row-wise
  // copy of A, whose rows hold their entries in increasing column order, i.e.
  // the order of the column-wise scatter.
  const Int m = model.m();
  const Int n = model.n();
  assert(Rd || m == 0);

  buildRowCopy();

  abs_prod_A.resize(m);
  abs_prod_At.resize(n);

  const Int col_blocks = (n + kParallelRefineBlock - 1) / kParallelRefineBlock;
  const Int row_blocks = (m + kParallelRefineBlock - 1) / kParallelRefineBlock;

  auto column_block = [&](Int block) {
    const Int begin = block * kParallelRefineBlock;
    const Int end = std::min(n, begin + kParallelRefineBlock);
    residualCols(d, begin, end, abs_prod_At.data(), 0);
    const double* dx = d.x.data();
    const double* dxl = d.xl.data();
    const double* dxu = d.xu.data();
    const double* dzl = d.zl.data();
    const double* dzu = d.zu.data();
    // norm of the block (std::max(norm, nan) keeps norm, as in infNorm)
    double dn{};
    bool finite = true;
    const double* dv[5] = {dx, dxl, dxu, dzl, dzu};
    for (const double* v : dv)
      for (Int i = begin; i < end; ++i) {
        dn = std::max(dn, std::fabs(v[i]));
        finite &= std::isfinite(v[i]);
      }
    blk_norms_[block] = dn;
    blk_finite_[block] = finite;
  };

  auto row_block = [&](Int block) {
    const Int begin = block * kParallelRefineBlock;
    const Int end = std::min(m, begin + kParallelRefineBlock);
    const double* dy = d.y.data();
    residualRows(d, begin, end, abs_prod_A.data(), 0);
    double dn{};
    bool finite = true;
    for (Int i = begin; i < end; ++i) {
      dn = std::max(dn, std::fabs(dy[i]));
      finite &= std::isfinite(dy[i]);
    }
    const Int b = col_blocks + block;
    blk_norms_[b] = dn;
    blk_finite_[b] = finite;
  };

  blk_norms_.resize(col_blocks + row_blocks);
  blk_finite_.resize(col_blocks + row_blocks);

  highs::parallel::for_each(
      0, col_blocks + row_blocks,
      [&](Int start, Int end) {
        for (Int block = start; block < end; ++block) {
          if (block < col_blocks)
            column_block(block);
          else
            row_block(block - col_blocks);
        }
      },
      parvecGrain(col_blocks + row_blocks));

  if (model.qp()) model.Q().alphaProductPlusY(model.sense(), d.x, ires.r4);
  abs_prod_dir = &d;

  // the maxima over the blocks are the infinity norms (order does not matter
  // for a maximum); with Q, ires.r4 changes after the blocks
  dir_stats_valid = !model.qp();
  if (dir_stats_valid) {
    dir_norm = 0.0;
    dir_finite = true;
    for (Int b = 0; b < col_blocks + row_blocks; ++b) {
      dir_norm = std::max(dir_norm, blk_norms_[b]);
      dir_finite = dir_finite && blk_finite_[b];
    }
  }
}

void Iterate::residuals6x6(const NewtonDir& d) {
  res7_pre_for = nullptr;
  if (parallelRefine()) {
    residuals6x6Parallel(d);
    return;
  }
  dir_stats_valid = false;

  const std::vector<double>& dx = d.x;
  const std::vector<double>& dy = d.y;
  const std::vector<double>& dxl = d.xl;
  const std::vector<double>& dxu = d.xu;
  const std::vector<double>& dzl = d.zl;
  const std::vector<double>& dzu = d.zu;
  const Int m = model.m();
  const Int n = model.n();
  assert(Rd || m == 0);

  // res1,2,3,4,5,6 contain the rhs of the linear system

  // ires2 = res2 - dx + dxl
  for (Int i = 0; i < n; ++i)
    if (model.hasLb(i))
      ires.r2[i] = res.r2[i] - dx[i] + dxl[i];
    else
      ires.r2[i] = 0.0;

  // ires3 = res3 - dx - dxu
  model.forUbSegments(0, n, [&](Int s0, Int s1, bool has_ub) {
    if (has_ub)
      for (Int i = s0; i < s1; ++i) ires.r3[i] = res.r3[i] - dx[i] - dxu[i];
    else
      for (Int i = s0; i < s1; ++i) ires.r3[i] = 0.0;
  });

  // ires1 = res1 - A * dx - Rd * dy
  // ires4 = res4 - A^T * dy - dzl + dzu + Q * dx + Rp * dx
  ires.r1 = res.r1;
  ires.r4 = res.r4;
  model.forUbSegments(0, n, [&](Int s0, Int s1, bool has_ub) {
    for (Int i = s0; i < s1; ++i) {
      if (model.hasLb(i)) ires.r4[i] -= dzl[i];
      if (has_ub) ires.r4[i] += dzu[i];
    }
  });

  // One pass over the columns of A for A * dx, A^T * dy and, for
  // Solver::computeOmega, |A| * |dx| and |A^T| * |dy|. Each entry accumulates
  // in the same order and with the same expressions as separate column-wise
  // products (alphaProductPlusY with alpha = -1), so the results are bitwise
  // identical.
  {
    const double alpha = -1.0;
    const HighsSparseMatrix& A = model.A();
    const HighsInt* A_start = A.start_.data();
    const HighsInt* A_index = A.index_.data();
    const double* A_value = A.value_.data();
    const double* dx_p = dx.data();
    const double* dy_p = dy.data();
    double* r1 = ires.r1.data();
    double* r4 = ires.r4.data();
    abs_prod_A.assign(m, 0.0);
    abs_prod_At.resize(n);
    double* abs_A = abs_prod_A.data();
    double* abs_At = abs_prod_At.data();

    for (Int col = 0; col < n; ++col) {
      const double dx_col = dx_p[col];
      const double abs_dx_col = std::abs(dx_col);
      double r4_col = r4[col];
      double abs_At_col = 0.0;
      for (HighsInt el = A_start[col]; el < A_start[col + 1]; ++el) {
        const HighsInt row = A_index[el];
        const double val = A_value[el];
        const double dy_row = dy_p[row];
        r1[row] += alpha * val * dx_col;
        r4_col += alpha * val * dy_row;
        abs_A[row] += std::abs(val) * abs_dx_col;
        abs_At_col += std::abs(val) * std::abs(dy_row);
      }
      r4[col] = r4_col;
      abs_At[col] = abs_At_col;
    }
    abs_prod_dir = &d;
  }

  for (Int i = 0; i < m; ++i) {
    ires.r1[i] -= Rd[i] * dy[i];
  }

  for (Int i = 0; i < n; ++i) {
    double reg_p = Rp ? Rp[i] : regul.primal;
    ires.r4[i] += reg_p * dx[i];
  }
  if (model.qp()) model.Q().alphaProductPlusY(model.sense(), dx, ires.r4);

  // ires5 = res5 - zl * dxl - xl * dzl
  for (Int i = 0; i < n; ++i) {
    if (model.hasLb(i))
      ires.r5[i] = res.r5[i] - zl[i] * dxl[i] - xl[i] * dzl[i];
    else
      ires.r5[i] = 0.0;
  }

  // ires6 = res6 - zu * dxu - xu * dzu
  model.forUbSegments(0, n, [&](Int s0, Int s1, bool has_ub) {
    if (has_ub)
      for (Int i = s0; i < s1; ++i)
        ires.r6[i] = res.r6[i] - zu[i] * dxu[i] - xu[i] * dzu[i];
    else
      for (Int i = s0; i < s1; ++i) ires.r6[i] = 0.0;
  });
}

void Iterate::assertConsistency(Int n, Int m) const {
  assert(static_cast<Int>(x.size()) == n);
  assert(static_cast<Int>(xl.size()) == n);
  assert(static_cast<Int>(xu.size()) == n);
  assert(static_cast<Int>(y.size()) == m);
  assert(static_cast<Int>(zl.size()) == n);
  assert(static_cast<Int>(zu.size()) == n);
}

void Iterate::makeStep(double alpha_primal, double alpha_dual) {
  if (std::min(alpha_primal, alpha_dual) < 0.05)
    ++bad_iter_;
  else
    bad_iter_ = 0;

  vectorAdd(x, 1.0, delta.x, alpha_primal);
  vectorAdd(xl, 1.0, delta.xl, alpha_primal);
  vectorAdd(xu, 1.0, delta.xu, alpha_primal);
  vectorAdd(y, 1.0, delta.y, alpha_dual);
  vectorAdd(zl, 1.0, delta.zl, alpha_dual);
  vectorAdd(zu, 1.0, delta.zu, alpha_dual);
}

void Iterate::makeStepAndIndicators(double alpha_primal, double alpha_dual) {
  // the residuals and the point change
  res7_pre_for = nullptr;
  const HighsSparseMatrix& A = model.A();
  if (model.qp() || !A.isColwise()) {
    settleBest();
    makeStep(alpha_primal, alpha_dual);
    residual1234();
    computeMu();
    indicators();
    step_checks_valid = false;
    invalidateStepCache();
    return;
  }

  if (std::min(alpha_primal, alpha_dual) < 0.05)
    ++bad_iter_;
  else
    bad_iter_ = 0;

  // the current point is the best one: it moves to best_* and the step
  // reads it from there (same values, so the same results)
  step_from_best_ = best_pending_;
  if (step_from_best_) rotateBest();

  if (parallelLarge()) {
    makeStepAndIndicatorsParallel(alpha_primal, alpha_dual);
    return;
  }
  const double* x0 = step_from_best_ ? best_x.data() : x.data();
  const double* xl0 = step_from_best_ ? best_xl.data() : xl.data();
  const double* xu0 = step_from_best_ ? best_xu.data() : xu.data();
  const double* y0 = step_from_best_ ? best_y.data() : y.data();
  const double* zl0 = step_from_best_ ? best_zl.data() : zl.data();
  const double* zu0 = step_from_best_ ? best_zu.data() : zu.data();

  // Every expression below is the one of makeStep (vectorAdd), residual1234
  // (HighsSparseMatrix::alphaProductPlusY), computeMu, dotProd, dualObj,
  // primalInfeasUnscaled and dualInfeasUnscaled, and every sum is taken in the
  // same order, so the results are bitwise identical to calling them in turn.
  const Int n = model.n();
  const Int m = model.m();
  const std::vector<double>& b = model.b();
  const std::vector<double>& c = model.c();
  const bool scaled = model.scaled();
  res.r2.resize(n);
  res.r3.resize(n);
  std::vector<double>& r1 = res.r1;
  std::vector<double>& r2 = res.r2;
  std::vector<double>& r3 = res.r3;
  std::vector<double>& r4 = res.r4;

  // rows: y step, b' y and the largest finite |dy_i / y_i| (stagnation)
  bool finite = true;
  double yb{};
  double dy_y_max = 0.0;
  for (Int i = 0; i < m; ++i) {
    y[i] = 1.0 * y0[i] + alpha_dual * delta.y[i];
    finite &= std::isfinite(y[i]);
    yb += y[i] * b[i];
    const double r = std::abs(delta.y[i] / y[i]);
    if (std::isfinite(r)) dy_y_max = std::max(dy_y_max, r);
  }

  // next iteration's Theta^-1 in the column loop, where computeScaling would
  // run serially; with it, the diagonal of A Theta A^T for
  // Solver::checkAbsorbedRows if armed, in the same pass over A as res4
  const bool fold_scaling = scalingSerial();
  const bool fold_absorbed = fold_scaling && absorbed_armed;
  if (fold_scaling) scaling_next.resize(n);
  if (fold_absorbed) absorbed_diag.assign(m, 0.0);

  // res4 = c - A^T * y, before the bound terms; on the normal equations
  // path with a large A, over fixed blocks of columns in parallel with the
  // same expression and order per column
  const bool parallel_products = parallelNE();
  if (fold_absorbed) {
    // in the column loop
  } else if (parallel_products) {
    const HighsInt* A_start = A.start_.data();
    const HighsInt* A_index = A.index_.data();
    const double* A_value = A.value_.data();
    const double* yp = y.data();
    const double alpha = -1.0;
    r4.resize(n);
    forBlocks(n, [&](Int begin, Int end) {
      for (Int i = begin; i < end; ++i) {
        double r4i = c[i];
        for (HighsInt el = A_start[i]; el < A_start[i + 1]; ++el)
          r4i += alpha * A_value[el] * yp[A_index[el]];
        r4[i] = r4i;
      }
    });
  } else {
    r4 = c;
    A.alphaProductPlusY(-1.0, y, r4, true);
  }

  // columns: step, res2, res3, bound terms of res4, mu, objectives, column
  // part of the unscaled infeasibilities, finite / negative tests. All
  // accumulators are locals, so that they stay in registers.
  double dob = model.offset() + yb;
  double xc{};
  double mu_sum = 0.0;
  Int number_finite_bounds{};
  double pinf_col = 0.0;
  double dinf_col = 0.0;
  bool negative = false;
  double dx_x_max = 0.0;
  const HighsInt* A_start = A.start_.data();
  const HighsInt* A_index = A.index_.data();
  const double* A_value = A.value_.data();
  double* diag = absorbed_diag.data();
  if (fold_absorbed) r4.resize(n);

  for (Int i = 0; i < n; ++i) {
    const double xi = 1.0 * x0[i] + alpha_primal * delta.x[i];
    const double xli = 1.0 * xl0[i] + alpha_primal * delta.xl[i];
    const double xui = 1.0 * xu0[i] + alpha_primal * delta.xu[i];
    const double zli = 1.0 * zl0[i] + alpha_dual * delta.zl[i];
    const double zui = 1.0 * zu0[i] + alpha_dual * delta.zu[i];
    x[i] = xi;
    xl[i] = xli;
    xu[i] = xui;
    zl[i] = zli;
    zu[i] = zui;
    finite &= std::isfinite(xi) & std::isfinite(xli) & std::isfinite(xui) &
              std::isfinite(zli) & std::isfinite(zui);

    const bool has_lb = model.hasLb(i);
    const bool has_ub = model.hasUb(i);
    negative |= (has_lb & ((xli < 0) | (zli < 0))) |
                (has_ub & ((xui < 0) | (zui < 0)));

    // Branch-free: each term is computed whatever the bound and selected,
    // with the same expression (and so the same contraction) as the original
    // loops. A term with an infinite bound is never selected.
    const double lbi = model.lb(i);
    const double ubi = model.ub(i);

    // res2, res3
    const double r2v = lbi - xi + xli;
    const double r3v = ubi - xi - xui;
    const double r2i = has_lb ? r2v : 0.0;
    const double r3i = has_ub ? r3v : 0.0;
    r2[i] = r2i;
    r3[i] = r3i;

    // largest finite |dx_i / x_i| (stagnation)
    const double rx = std::abs(delta.x[i] / xi);
    if (std::isfinite(rx)) dx_x_max = std::max(dx_x_max, rx);

    // Theta^-1 (computeScaling)
    if (fold_scaling) {
      double s = 0.0;
      const double sl = s + zli / xli;
      s = has_lb ? sl : s;
      const double su = s + zui / xui;
      s = has_ub ? su : s;

      // slow down the growth of theta
      if (s < 1e-12) s = sqrt(1e-12 * s);
      scaling_next[i] = s;

      if (fold_absorbed) {
        // res4 = c - A^T y (alphaProductPlusY) and diag(A Theta A^T)
        // (Solver::checkAbsorbedRows), in the same pass over the column
        const double theta = 1.0 / (s + kRegAugmentedFactorHighsPrimal);
        const double alpha = -1.0;
        double r4c = c[i];
        for (HighsInt el = A_start[i]; el < A_start[i + 1]; ++el) {
          r4c += alpha * A_value[el] * y[A_index[el]];
          diag[A_index[el]] += A_value[el] * A_value[el] * theta;
        }
        r4[i] = r4c;
      }
    }

    // res4
    double r4i = r4[i];
    const double r4l = r4i - zli;
    r4i = has_lb ? r4l : r4i;
    const double r4u = r4i + zui;
    r4i = has_ub ? r4u : r4i;
    r4[i] = r4i;

    // mu, objectives
    const double mul = mu_sum + xli * zli;
    mu_sum = has_lb ? mul : mu_sum;
    const double muu = mu_sum + xui * zui;
    mu_sum = has_ub ? muu : mu_sum;
    number_finite_bounds += (Int)has_lb + (Int)has_ub;
    xc += xi * c[i];
    const double dl = dob + lbi * zli;
    dob = has_lb ? dl : dob;
    const double du = dob - ubi * zui;
    dob = has_ub ? du : dob;

    // unscaled infeasibilities, column part
    double val = std::abs(r2i);
    if (scaled) val *= model.colScale(i);
    pinf_col = std::max(pinf_col, val);
    val = std::abs(r3i);
    if (scaled) val *= model.colScale(i);
    pinf_col = std::max(pinf_col, val);

    val = std::abs(r4i);
    if (scaled) val /= model.colScale(i);
    dinf_col = std::max(dinf_col, val);
  }

  // res1 = b - A * x
  if (parallel_products) {
    productRowsParallel(-1.0, x, b, r1);
  } else {
    r1 = b;
    A.alphaProductPlusY(-1.0, x, r1);
  }

  mu = mu_sum / number_finite_bounds;
  if (best_mu > 0.0)
    best_mu = std::min(best_mu, mu);
  else
    best_mu = mu;

  pobj = (model.offset() + xc) / model.objScale();
  dobj = dob / model.objScale();

  // unscaled primal infeasibility, row part (max, so the order of the
  // entries does not matter; NaNs are skipped as by std::max)
  double pinf_row = 0.0;
  for (Int i = 0; i < m; ++i) {
    double val = std::abs(r1[i]);
    if (scaled) val /= model.rowScale(i);
    pinf_row = std::max(pinf_row, val);
  }
  pinf = std::max(pinf_row, pinf_col) / (1.0 + model.normUnscaledRhs());
  dinf = dinf_col / (model.objScale() * (1.0 + model.normUnscaledObj()));

  pdGap();
  if (diagnostics) products();

  step_finite = finite;
  step_negative = negative;
  step_checks_valid = true;

  step_dx_x_max = dx_x_max;
  step_dy_y_max = dy_y_max;
  step_ratios_valid = true;
  scaling_next_valid = fold_scaling;
  absorbed_diag_valid = fold_absorbed;
}

void Iterate::makeStepAndIndicatorsParallel(double alpha_primal,
                                            double alpha_dual) {
  // Bitwise identical to the serial makeStepAndIndicators (without the folded
  // Theta^-1, which parallelLarge() excludes): every entry is computed with
  // the same expressions in the same order; the order-free reductions (max
  // with NaNs skipped as by std::max, and / or of flags) are combined per
  // block; the ordered sums run in one serial pass in index order.
  const HighsSparseMatrix& A = model.A();
  const Int n = model.n();
  const Int m = model.m();
  const std::vector<double>& b = model.b();
  const std::vector<double>& c = model.c();
  const bool scaled = model.scaled();
  res.r2.resize(n);
  res.r3.resize(n);
  res.r4.resize(n);
  res.r1.resize(m);
  double* r1 = res.r1.data();
  double* r2 = res.r2.data();
  double* r3 = res.r3.data();
  double* r4 = res.r4.data();

  const Int row_blocks = (m + kParallelRefineBlock - 1) / kParallelRefineBlock;
  const Int col_blocks = (n + kParallelRefineBlock - 1) / kParallelRefineBlock;
  const Int max_blocks = std::max(row_blocks, col_blocks);
  std::vector<double> block_a(max_blocks, 0.0);
  std::vector<double> block_b(max_blocks, 0.0);
  std::vector<double> block_c(max_blocks, 0.0);
  std::vector<char> block_finite(max_blocks, 1);
  std::vector<char> block_negative(max_blocks, 0);

  auto run_blocks = [this](Int blocks, const std::function<void(Int)>& f) {
    highs::parallel::for_each(
        0, blocks,
        [&](Int start, Int end) {
          for (Int block = start; block < end; ++block) f(block);
        },
        parvecGrain(blocks));
  };

  // rows: y step, finite test, largest finite |dy_i / y_i|
  {
    double* yp = y.data();
    const double* y0 = step_from_best_ ? best_y.data() : y.data();
    const double* dy = delta.y.data();
    run_blocks(row_blocks, [&](Int block) {
      const Int begin = block * kParallelRefineBlock;
      const Int end = std::min(m, begin + kParallelRefineBlock);
      bool bfinite = true;
      double dy_y_max = 0.0;
      for (Int i = begin; i < end; ++i) {
        yp[i] = 1.0 * y0[i] + alpha_dual * dy[i];
        bfinite &= std::isfinite(yp[i]);
        const double r = std::abs(dy[i] / yp[i]);
        if (std::isfinite(r)) dy_y_max = std::max(dy_y_max, r);
      }
      block_finite[block] = bfinite;
      block_a[block] = dy_y_max;
    });
  }
  bool finite = true;
  double dy_y_max = 0.0;
  for (Int block = 0; block < row_blocks; ++block) {
    finite &= (bool)block_finite[block];
    dy_y_max = std::max(dy_y_max, block_a[block]);
  }

  // columns: res4 = c - A^T * y (same expression and order per column as
  // alphaProductPlusY), step, res2, res3, bound terms of res4, column part of
  // the unscaled infeasibilities, largest finite |dx_i / x_i|, finite /
  // negative tests
  {
    const HighsInt* A_start = A.start_.data();
    const HighsInt* A_index = A.index_.data();
    const double* A_value = A.value_.data();
    const double* yp = y.data();
    const double* x0 = step_from_best_ ? best_x.data() : x.data();
    const double* xl0 = step_from_best_ ? best_xl.data() : xl.data();
    const double* xu0 = step_from_best_ ? best_xu.data() : xu.data();
    const double* zl0 = step_from_best_ ? best_zl.data() : zl.data();
    const double* zu0 = step_from_best_ ? best_zu.data() : zu.data();
    std::fill(block_finite.begin(), block_finite.end(), 1);
    run_blocks(col_blocks, [&](Int block) {
      const Int begin = block * kParallelRefineBlock;
      const Int end = std::min(n, begin + kParallelRefineBlock);
      const double alpha = -1.0;
      double pinf_col = 0.0;
      double dinf_col = 0.0;
      double dx_x_max = 0.0;
      bool bfinite = true;
      bool negative = false;
      for (Int i = begin; i < end; ++i) {
        double r4i = c[i];
        for (HighsInt el = A_start[i]; el < A_start[i + 1]; ++el)
          r4i += alpha * A_value[el] * yp[A_index[el]];

        const double xi = 1.0 * x0[i] + alpha_primal * delta.x[i];
        const double xli = 1.0 * xl0[i] + alpha_primal * delta.xl[i];
        const double xui = 1.0 * xu0[i] + alpha_primal * delta.xu[i];
        const double zli = 1.0 * zl0[i] + alpha_dual * delta.zl[i];
        const double zui = 1.0 * zu0[i] + alpha_dual * delta.zu[i];
        x[i] = xi;
        xl[i] = xli;
        xu[i] = xui;
        zl[i] = zli;
        zu[i] = zui;
        bfinite &= std::isfinite(xi) & std::isfinite(xli) &
                   std::isfinite(xui) & std::isfinite(zli) &
                   std::isfinite(zui);

        const bool has_lb = model.hasLb(i);
        const bool has_ub = model.hasUb(i);
        negative |= (has_lb & ((xli < 0) | (zli < 0))) |
                    (has_ub & ((xui < 0) | (zui < 0)));

        const double lbi = model.lb(i);
        const double ubi = model.ub(i);

        // res2, res3
        const double r2v = lbi - xi + xli;
        const double r3v = ubi - xi - xui;
        const double r2i = has_lb ? r2v : 0.0;
        const double r3i = has_ub ? r3v : 0.0;
        r2[i] = r2i;
        r3[i] = r3i;

        // largest finite |dx_i / x_i| (stagnation)
        const double rx = std::abs(delta.x[i] / xi);
        if (std::isfinite(rx)) dx_x_max = std::max(dx_x_max, rx);

        // res4
        const double r4l = r4i - zli;
        r4i = has_lb ? r4l : r4i;
        const double r4u = r4i + zui;
        r4i = has_ub ? r4u : r4i;
        r4[i] = r4i;

        // unscaled infeasibilities, column part
        double val = std::abs(r2i);
        if (scaled) val *= model.colScale(i);
        pinf_col = std::max(pinf_col, val);
        val = std::abs(r3i);
        if (scaled) val *= model.colScale(i);
        pinf_col = std::max(pinf_col, val);

        val = std::abs(r4i);
        if (scaled) val /= model.colScale(i);
        dinf_col = std::max(dinf_col, val);
      }
      block_a[block] = pinf_col;
      block_b[block] = dinf_col;
      block_c[block] = dx_x_max;
      block_finite[block] = bfinite;
      block_negative[block] = negative;
    });
  }
  double pinf_col = 0.0;
  double dinf_col = 0.0;
  double dx_x_max = 0.0;
  bool negative = false;
  for (Int block = 0; block < col_blocks; ++block) {
    pinf_col = std::max(pinf_col, block_a[block]);
    dinf_col = std::max(dinf_col, block_b[block]);
    dx_x_max = std::max(dx_x_max, block_c[block]);
    finite &= (bool)block_finite[block];
    negative |= (bool)block_negative[block];
  }

  // b'y, mu and objectives (ordered sums, same expressions as the serial
  // loops) in a task, alongside res1 = b - A * x and the row part of the
  // unscaled primal infeasibility over fixed row blocks
  double dob{};
  double xc{};
  double mu_sum = 0.0;
  Int number_finite_bounds{};
  highs::parallel::TaskGroup tg;
  auto sums = [&]() {
    double yb{};
    for (Int i = 0; i < m; ++i) yb += y[i] * b[i];
    double dob_local = model.offset() + yb;
    double xc_local{};
    double mu_local = 0.0;
    Int finite_bounds{};
    for (Int i = 0; i < n; ++i) {
      const double xi = x[i];
      const double xli = xl[i];
      const double xui = xu[i];
      const double zli = zl[i];
      const double zui = zu[i];
      const bool has_lb = model.hasLb(i);
      const bool has_ub = model.hasUb(i);
      const double lbi = model.lb(i);
      const double ubi = model.ub(i);
      const double mul = mu_local + xli * zli;
      mu_local = has_lb ? mul : mu_local;
      const double muu = mu_local + xui * zui;
      mu_local = has_ub ? muu : mu_local;
      finite_bounds += (Int)has_lb + (Int)has_ub;
      xc_local += xi * c[i];
      const double dl = dob_local + lbi * zli;
      dob_local = has_lb ? dl : dob_local;
      const double du = dob_local - ubi * zui;
      dob_local = has_ub ? du : dob_local;
    }
    dob = dob_local;
    xc = xc_local;
    mu_sum = mu_local;
    number_finite_bounds = finite_bounds;
  };
  tg.spawn([&sums]() { sums(); });

  buildRowCopy();
  {
    const HighsInt* At_start = At_start_.data();
    const HighsInt* At_index = At_index_.data();
    const double* At_value = At_value_.data();
    const double* xp = x.data();
    run_blocks(row_blocks, [&](Int block) {
      const Int begin = block * kParallelRefineBlock;
      const Int end = std::min(m, begin + kParallelRefineBlock);
      const double alpha = -1.0;
      double pinf_row = 0.0;
      for (Int row = begin; row < end; ++row) {
        double r1i = b[row];
        for (HighsInt el = At_start[row]; el < At_start[row + 1]; ++el)
          r1i += alpha * At_value[el] * xp[At_index[el]];
        r1[row] = r1i;
        double val = std::abs(r1i);
        if (scaled) val /= model.rowScale(row);
        pinf_row = std::max(pinf_row, val);
      }
      block_a[block] = pinf_row;
    });
  }
  double pinf_row = 0.0;
  for (Int block = 0; block < row_blocks; ++block)
    pinf_row = std::max(pinf_row, block_a[block]);
  tg.taskWait();

  mu = mu_sum / number_finite_bounds;
  if (best_mu > 0.0)
    best_mu = std::min(best_mu, mu);
  else
    best_mu = mu;

  pobj = (model.offset() + xc) / model.objScale();
  dobj = dob / model.objScale();

  pinf = std::max(pinf_row, pinf_col) / (1.0 + model.normUnscaledRhs());
  dinf = dinf_col / (model.objScale() * (1.0 + model.normUnscaledObj()));

  pdGap();
  if (diagnostics) products();

  step_finite = finite;
  step_negative = negative;
  step_checks_valid = true;

  step_dx_x_max = dx_x_max;
  step_dy_y_max = dy_y_max;
  step_ratios_valid = true;
  scaling_next_valid = false;
  absorbed_diag_valid = false;
}

void Iterate::saveBest(double feas_tol, double opt_tol, Int iter) {
  const double primal_violation = pinf / feas_tol;
  const double dual_violation = dinf / feas_tol;
  const double gap_violation = pdgap / opt_tol;

  double violation = std::max(primal_violation, dual_violation);
  violation = std::max(violation, gap_violation);

  // Rank iterates by the total excess over the tolerances, in orders of
  // magnitude, summed over the three measures. Ranking by the largest
  // violation alone lets one measure stuck far above its tolerance (e.g. the
  // relative gap when pobj ~ -dobj) hide that the others have improved by many
  // orders of magnitude. Ties (all within tolerance) use the largest
  // violation.
  const double excess = std::log10(std::max(primal_violation, 1.0)) +
                        std::log10(std::max(dual_violation, 1.0)) +
                        std::log10(std::max(gap_violation, 1.0));

  if (excess < best_excess ||
      (excess == best_excess && violation < best_violation)) {
    // no copy: see best_pending_
    best_pending_ = true;
    best_violation = violation;
    best_excess = excess;
    best_iter = iter;
    model.saveBounds();
  }
}

void Iterate::settleBest() {
  if (!best_pending_) return;
  best_x = x;
  best_xl = xl;
  best_xu = xu;
  best_y = y;
  best_zl = zl;
  best_zu = zu;
  best_pending_ = false;
}

void Iterate::rotateBest() {
  assert(best_pending_);
  best_x.resize(x.size());
  best_xl.resize(xl.size());
  best_xu.resize(xu.size());
  best_y.resize(y.size());
  best_zl.resize(zl.size());
  best_zu.resize(zu.size());
  x.swap(best_x);
  xl.swap(best_xl);
  xu.swap(best_xu);
  y.swap(best_y);
  zl.swap(best_zl);
  zu.swap(best_zu);
  best_pending_ = false;
}

void Iterate::saveFallback() {
  settleBest();
  fallback_x = best_x;
  fallback_xl = best_xl;
  fallback_xu = best_xu;
  fallback_y = best_y;
  fallback_zl = best_zl;
  fallback_zu = best_zu;
  fallback_violation = best_violation;
  fallback_excess = best_excess;
  fallback_iter = best_iter;
  model.saveFallbackBounds();
}

void Iterate::restoreFallback() {
  if (fallback_iter < 0) return;
  best_pending_ = false;
  best_x = fallback_x;
  best_xl = fallback_xl;
  best_xu = fallback_xu;
  best_y = fallback_y;
  best_zl = fallback_zl;
  best_zu = fallback_zu;
  best_violation = fallback_violation;
  best_excess = fallback_excess;
  best_iter = fallback_iter;
  model.restoreFallbackBounds();
}

bool Iterate::resetBest(Int iter) {
  settleBest();
  if (iter == best_iter) return false;

  invalidateStepCache();
  x = best_x;
  xl = best_xl;
  xu = best_xu;
  y = best_y;
  zl = best_zl;
  zu = best_zu;
  model.resetBounds();

  computeMu();
  residual1234();
  indicators();

  return true;
}

bool Iterate::stagnation(std::stringstream& log_stream) {
  // too many iterations in a row with small stepsize
  bool stagnation = (bad_iter_ >= kMaxBadIter);
  const bool short_steps = stagnation;
  bool severe = false;

  // the next tests are aimed at problems where things are going
  // catastrophically bad, which may continue iterating forever otherwise.

  // dx / x or dy / y becoming way too small
  const double thresh_dxy_xy = 1e-30;

  // Largest finite |d_i / v_i|. An entry with v_i = 0 (or one that overflows)
  // gives inf: it would make the running largest inf, after which any finite
  // ratio passes the test below and stops the ipm spuriously. Skip such
  // entries (nan entries were already skipped by the maximum).
  auto finiteRatioMax = [](const std::vector<double>& d,
                           const std::vector<double>& v) {
    double m = 0.0;
    for (size_t i = 0; i < d.size(); ++i) {
      const double r = std::abs(d[i] / v[i]);
      if (std::isfinite(r)) m = std::max(m, r);
    }
    return m;
  };
  // makeStepAndIndicators computes both for the iterate it made
  const bool cached = step_ratios_valid;
  step_ratios_valid = false;
  const double dx_x_max =
      cached ? step_dx_x_max : finiteRatioMax(delta.x, x);
  const double dy_y_max =
      cached ? step_dy_y_max : finiteRatioMax(delta.y, y);

  largest_dx_x_ = std::max(largest_dx_x_, dx_x_max);
  largest_dy_y_ = std::max(largest_dy_y_, dy_y_max);

  if (dx_x_max < largest_dx_x_ * thresh_dxy_xy ||
      dy_y_max < largest_dy_y_ * thresh_dxy_xy) {
    stagnation = true;
    severe = true;
    log_stream << "Bad direction ratios, dx_x " << sci(dx_x_max, 0, 1)
               << " (max " << sci(largest_dx_x_, 0, 1) << "), dy_y "
               << sci(dy_y_max, 0, 1) << " (max " << sci(largest_dy_y_, 0, 1)
               << ")\n";
  }

  // infeasibilities jumping back up
  const double thresh_inf_to_best = 1e12;

  if (pinf > 0.0) best_pinf_ = std::min(best_pinf_, pinf);
  if (dinf > 0.0) best_dinf_ = std::min(best_dinf_, dinf);

  if (pinf > thresh_inf_to_best * best_pinf_ ||
      dinf > thresh_inf_to_best * best_dinf_) {
    stagnation = true;
    severe = true;
    log_stream << "Bad infeasibility, pinf " << sci(pinf, 0, 1) << " (best "
               << sci(best_pinf_, 0, 1) << "), dinf " << sci(dinf, 0, 1)
               << " (best " << sci(best_dinf_, 0, 1) << ")\n";
  }

  stagnation_short_steps_only_ = short_steps && !severe;

  return stagnation;
}

}  // namespace hipo