#include "VectorOperations.h"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace hipo {

void vectorAdd(std::vector<double>& v1, double alpha,
               const std::vector<double>& v2, double beta) {
  for (Int i = 0; i < static_cast<Int>(v1.size()); ++i) {
    v1[i] = alpha * v1[i] + beta * v2[i];
  }
}

void vectorAdd(std::vector<double>& v1, const double alpha) {
  for (Int i = 0; i < static_cast<Int>(v1.size()); ++i) {
    v1[i] += alpha;
  }
}

void vectorDivide(std::vector<double>& v1, const std::vector<double>& v2) {
  for (Int i = 0; i < static_cast<Int>(v1.size()); ++i) {
    v1[i] /= v2[i];
  }
}

void vectorScale(std::vector<double>& v1, double alpha) {
  for (Int i = 0; i < static_cast<Int>(v1.size()); ++i) {
    v1[i] *= alpha;
  }
}

double dotProd(const std::vector<double>& v1, const std::vector<double>& v2) {
  double result{};
  for (Int i = 0; i < static_cast<Int>(v1.size()); ++i) {
    result += v1[i] * v2[i];
  }
  return result;
}

double norm2(const std::vector<double>& x) {
  double norm{};
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i) {
    norm += (x[i] * x[i]);
  }
  return std::sqrt(norm);
}

double infNorm(const std::vector<double>& x) {
  // Four independent running maxima instead of one serial chain. The result
  // is the same: a maximum does not depend on the order of its arguments, and
  // std::max(norm, nan) keeps norm, so NaNs are skipped in both versions.
  const Int size = static_cast<Int>(x.size());
  const double* p = x.data();
  double n0{}, n1{}, n2{}, n3{};
  Int i = 0;
  for (; i + 4 <= size; i += 4) {
    n0 = std::max(n0, std::fabs(p[i]));
    n1 = std::max(n1, std::fabs(p[i + 1]));
    n2 = std::max(n2, std::fabs(p[i + 2]));
    n3 = std::max(n3, std::fabs(p[i + 3]));
  }
  for (; i < size; ++i) n0 = std::max(n0, std::fabs(p[i]));
  return std::max(std::max(n0, n1), std::max(n2, n3));
}

bool isNanVector(const std::vector<double>& x) {
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i) {
    if (std::isnan(x[i])) return true;
  }
  return false;
}

bool isInfVector(const std::vector<double>& x) {
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i) {
    if (std::isinf(x[i])) return true;
  }
  return false;
}

bool isFiniteVector(const std::vector<double>& x) {
  bool finite = true;
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i)
    finite &= std::isfinite(x[i]);
  return finite;
}

}  // namespace hipo
