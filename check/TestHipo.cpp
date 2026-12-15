#include <cmath>
#include <iostream>
#include <vector>

#include "HCheckConfig.h"
#include "HConfig.h"
#include "Highs.h"
#include "HighsExternalApi.h"
#include "catch.hpp"
#include "io/Filereader.h"
#include "ipm/hipo/factorhighs/DenseFact.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "ipm/hipo/factorhighs/FactorHighs_c_api.h"
#include "ipm/hipo/ipm/MemoryGuard.h"
#include "ipm/hipo/ipm/Solver.h"
#include "ipm/hipo/ipm/Status.h"
#include "lp_data/HighsCallback.h"
#include "parallel/HighsParallel.h"
#include "util/stringutil.h"

const bool dev_run = false;

void runHipoTest(
    Highs& highs, const std::string& model, const double expected_obj,
    const HighsModelStatus& expected_model_status = HighsModelStatus::kOptimal,
    const std::string& presolve = kHighsOnString) {
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("timeless_log", kHighsOnString);
  highs.setOptionValue("presolve", presolve);

  std::string filename = std::string(HIGHS_DIR) + "/check/instances/" + model;
  highs.readModel(filename);

  HighsStatus status = highs.run();
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == expected_model_status);

  if (expected_model_status == HighsModelStatus::kOptimal) {
    const double actual_obj = highs.getObjectiveValue();
    REQUIRE(std::abs(actual_obj - expected_obj) / std::abs(expected_obj) <
            1e-4);
  }
}

TEST_CASE("test-hipo-afiro", "[highs_hipo]") {
  Highs highs;
  runHipoTest(highs, "afiro.mps", -464.753);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-deterministic", "[highs_hipo]") {
  // Test that hipo finds the exact same solution if run twice

  std::string model = "80bau3b.mps";
  const double expected_obj = 9.8722e5;

  HighsInt iter_1, iter_2;
  HighsSolution solution_1, solution_2;

  Highs highs;
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);

  runHipoTest(highs, model, expected_obj);
  solution_1 = highs.getSolution();
  iter_1 = highs.getInfo().ipm_iteration_count;

  runHipoTest(highs, model, expected_obj);
  solution_2 = highs.getSolution();
  iter_2 = highs.getInfo().ipm_iteration_count;

  REQUIRE(iter_1 == iter_2);
  REQUIRE(solution_1.value_valid == solution_2.value_valid);
  REQUIRE(solution_1.dual_valid == solution_2.dual_valid);
  REQUIRE(solution_1.col_value == solution_2.col_value);
  REQUIRE(solution_1.row_value == solution_2.row_value);
  REQUIRE(solution_1.col_dual == solution_2.col_dual);
  REQUIRE(solution_1.row_dual == solution_2.row_dual);
}

TEST_CASE("test-hipo-options", "[highs_hipo]") {
  // test all combinations of options for hipo

  std::string model = "adlittle.mps";
  const double expected_obj = 2.2549e5;
  Highs highs;

  std::vector<std::string> orders = {kHighsChooseString, kHipoMetisString,
                                     kHipoAmdString, kHipoRcmString};
  std::vector<std::string> systems = {kHighsChooseString, kHipoNormalEqString,
                                      kHipoAugmentedString};
  std::vector<std::string> parallels = {kHighsOnString, kHighsOffString,
                                        kHighsChooseString};
  std::vector<std::string> partypes = {kHipoTreeString, kHipoNodeString,
                                       kHipoBothString};

  for (auto& order : orders) {
    highs.setOptionValue(kHipoOrderingString, order);
    for (auto& system : systems) {
      highs.setOptionValue(kHipoSystemString, system);
      for (auto& parallel : parallels) {
        highs.setOptionValue(kParallelString, parallel);
        for (auto& partype : partypes) {
          highs.setOptionValue(kHipoParallelString, partype);
          runHipoTest(highs, model, expected_obj);
        }
      }
    }
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-qp", "[highs_hipo]") {
  Highs highs;
  runHipoTest(highs, "qptestnw.lp", -6.4500);
  runHipoTest(highs, "qjh.lp", -5.2500);
  runHipoTest(highs, "primal1.mps", -3.501296e-2);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-infeas", "[highs_hipo]") {
  const HighsModelStatus expected_status = HighsModelStatus::kInfeasible;
  Highs highs;
  runHipoTest(highs, "bgetam.mps", 0, expected_status, "off");
  runHipoTest(highs, "forest6.mps", 0, expected_status, "off");
  runHipoTest(highs, "klein1.mps", 0, expected_status, "off");
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-freevar", "[highs_hipo]") {
  const HighsModelStatus expected_status = HighsModelStatus::kOptimal;
  Highs highs;
  runHipoTest(highs, "perold.mps", -9.381e3, expected_status, "on");
  runHipoTest(highs, "perold.mps", -9.381e3, expected_status, "off");
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3369", "[highs_hipo]") {
  // min   x
  // s.t.  x >= 1
  //       . <= 5 (empty row)

  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 2;
  lp.col_cost_ = {1};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {+kHighsInf};
  lp.row_lower_ = {1, -kHighsInf};
  lp.row_upper_ = {+kHighsInf, 5};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.setOptionValue("solver", "hipo");
  h.setOptionValue("run_crossover", "off");
  h.setOptionValue("presolve", "off");
  HighsStatus status = h.run();
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  // hipo used to fail after many iterations and restart with ipx because the
  // slack of the empty row was set incorrectly in the post-processing.
  REQUIRE(h.getInfo().ipm_iteration_count < 10);
}

TEST_CASE("issue-3749", "[highs_hipo]") {
  // max x0 + x1 - x0^2 - x1^2 - x0 x1
  // s.t. x0 + x1 <= 10, 0 <= x <= 10
  // optimum 1/3 at (1/3, 1/3)
  HighsModel model1;
  model1.lp_.num_col_ = 2;
  model1.lp_.num_row_ = 1;
  model1.lp_.col_cost_ = {1, 1};
  model1.lp_.col_lower_ = {0, 0};
  model1.lp_.col_upper_ = {10, 10};
  model1.lp_.row_lower_ = {-kHighsInf};
  model1.lp_.row_upper_ = {10};
  model1.lp_.a_matrix_.start_ = {0, 1, 2};
  model1.lp_.a_matrix_.index_ = {0, 0};
  model1.lp_.a_matrix_.value_ = {1, 1};
  model1.hessian_.dim_ = 2;
  model1.hessian_.format_ = HessianFormat::kTriangular;
  model1.hessian_.start_ = {0, 2, 3};
  model1.hessian_.index_ = {0, 1, 1};
  model1.hessian_.value_ = {-2, -1, -2};

  // max x0 + 2 x1 - 0.5 x2 + 0.5 x'Qx, Q = [-2 -1 0; -1 -3 1; 0 1 -2]
  // s.t. x0 + x1 + x2 <= 3, 0 <= x0, x1 <= 10, x2 = 2
  // optimum -2.5 at (0, 1, 2)
  HighsModel model2;
  model2.lp_.num_col_ = 3;
  model2.lp_.num_row_ = 1;
  model2.lp_.col_cost_ = {1, 2, -0.5};
  model2.lp_.col_lower_ = {0, 0, 2};
  model2.lp_.col_upper_ = {10, 10, 2};
  model2.lp_.row_lower_ = {-kHighsInf};
  model2.lp_.row_upper_ = {3};
  model2.lp_.a_matrix_.start_ = {0, 1, 2, 3};
  model2.lp_.a_matrix_.index_ = {0, 0, 0};
  model2.lp_.a_matrix_.value_ = {1, 1, 1};
  model2.hessian_.dim_ = 3;
  model2.hessian_.format_ = HessianFormat::kTriangular;
  model2.hessian_.start_ = {0, 2, 4, 5};
  model2.hessian_.index_ = {0, 1, 1, 2, 2};
  model2.hessian_.value_ = {-2, -1, -3, 1, -2};

  const std::vector<std::pair<HighsModel, double>> tests = {{model1, 1.0 / 3.0},
                                                            {model2, -2.5}};
  const double tol = 1e-6;

  auto solve = [](const HighsModel& model, HighsSolution& solution, double& obj,
                  HighsInt& iter) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", kHipoString);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("time_limit", 5);
    REQUIRE(h.passModel(model) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    solution = h.getSolution();
    obj = h.getObjectiveValue();
    iter = h.getInfo().ipm_iteration_count;
    h.resetThreadScheduler(true);
  };

  for (const auto& test : tests) {
    HighsModel max_model = test.first;
    max_model.lp_.sense_ = ObjSense::kMaximize;

    HighsModel min_model = test.first;
    min_model.lp_.sense_ = ObjSense::kMinimize;
    for (double& val : min_model.lp_.col_cost_) val = -val;
    for (double& val : min_model.hessian_.value_) val = -val;

    HighsSolution max_sol, min_sol;
    double max_obj, min_obj;
    HighsInt max_iter, min_iter;
    solve(max_model, max_sol, max_obj, max_iter);
    solve(min_model, min_sol, min_obj, min_iter);

    REQUIRE(std::abs(max_obj - test.second) < tol);
    REQUIRE(std::abs(max_obj + min_obj) < tol);
    REQUIRE(max_iter == min_iter);

    // primal values coincide, duals have opposite sign
    for (HighsInt i = 0; i < max_model.lp_.num_col_; ++i) {
      REQUIRE(std::abs(max_sol.col_value[i] - min_sol.col_value[i]) < tol);
      REQUIRE(std::abs(max_sol.col_dual[i] + min_sol.col_dual[i]) < tol);
    }
    for (HighsInt i = 0; i < max_model.lp_.num_row_; ++i) {
      REQUIRE(std::abs(max_sol.row_value[i] - min_sol.row_value[i]) < tol);
      REQUIRE(std::abs(max_sol.row_dual[i] + min_sol.row_dual[i]) < tol);
    }
  }
}

// A stop callback that returns nonzero stops the METIS and AMD orderings,
// which then fail. HiPO uses this for its time limit. The matrix is a grid
// Laplacian, large enough that both orderings check the callback
TEST_CASE("test-hipo-ordering-stop", "[highs_hipo]") {
  if (!HighsExternalApi::isAvailable<HighsExtras::metis>() ||
      !HighsExternalApi::isAvailable<HighsExtras::amd>())
    return;
  // Lower triangle, with the diagonal, in CSC format
  const hipo::Int m = 300;
  const hipo::Int n = m * m;
  std::vector<hipo::Int> ptr = {0};
  std::vector<hipo::Int> rows;
  for (hipo::Int k = 0; k < n; k++) {
    rows.push_back(k);
    if (k % m < m - 1) rows.push_back(k + 1);
    if (k + m < n) rows.push_back(k + m);
    ptr.push_back(static_cast<hipo::Int>(rows.size()));
  }
  const hipo::Int nz = static_cast<hipo::Int>(rows.size());
  std::vector<hipo::Int> perm(n);

  hipo::FHsolver FH;
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm.data(), false,
                          0) == 0);
  REQUIRE(FH.reorderAmd(n, nz, rows.data(), ptr.data(), perm.data(), false) ==
          0);

  FH.setStopCallback([](void*) { return 1; });
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm.data(), false,
                          0) != 0);
  REQUIRE(FH.reorderAmd(n, nz, rows.data(), ptr.data(), perm.data(), false) !=
          0);
}

TEST_CASE("test-hipo-linear-solver", "[highs_hipo]") {
  // problem size
  const HighsInt n = 5;
  const HighsInt nz = 10;

  // define the lower triangle in CSC format, with 0-based indexing
  HighsInt ptr[n + 1] = {0, 3, 5, 8, 9, 10};
  HighsInt rows[nz] = {0, 2, 3, 1, 2, 2, 3, 4, 3, 4};
  double vals[nz] = {5, 3, 4, 3, 2, 9, -1, 1, 8, 1};

  // matrix is spd, so expect all pivots to be positive
  HighsInt signs[n] = {1, 1, 1, 1, 1};

  // rhs and expected solution
  double rhs[n] = {1, 2, 3, 4, 5};
  const double lhs[n] = {0.457627118644068, 1.118644067796610,
                         -0.677966101694915, 0.186440677966102,
                         5.677966101694915};

  // initialise with default number of threads
  const int num_threads = 0;
  int initialise_status = FactorHighs_initialise(num_threads);
  if (initialise_status != 0) return;

  void* S = FactorHighs_symbolic_create();
  void* FH = FactorHighs_create();

  // set options
  const int logging_on = dev_run;
  FactorHighs_setLogging(FH, logging_on);

  const int block_size = 64;
  FactorHighs_setBlockSize(FH, block_size);

  const int pivoting_off = 0;
  FactorHighs_setPivoting(FH, pivoting_off);

  FactorHighs_setRegularisation(FH, 0.0, 0.0);

  const int parallel_tree = 1, parallel_node = 1;
  FactorHighs_setParallel(FH, parallel_tree, parallel_node);

  const int parallel_forward = 1, parallel_backward = 1, parallel_diag = 1;
  FactorHighs_setParallelSolve(FH, parallel_forward, parallel_backward,
                               parallel_diag);

  // compute ordering with metis
  HighsInt perm[n];
  HighsInt metis_status = FactorHighs_reorderMetis(FH, n, nz, rows, ptr, perm);
  REQUIRE(metis_status == 0);

  // perform analyse phase
  HighsInt analyse_status =
      FactorHighs_analyse(FH, S, n, nz, rows, ptr, signs, perm);
  REQUIRE(analyse_status == 0);

  // print extended statistics of symbolic factorisation
  int verbose = 1;
  FactorHighs_symbolic_print(FH, S, verbose);

  // factorise the matrix
  HighsInt factorise_status =
      FactorHighs_factorise(FH, S, n, nz, rows, ptr, vals);
  REQUIRE(factorise_status == 0);

  // compute the inertia of the factorisation
  HighsInt pos, neg, zero;
  double zero_tolerance = 1e-16;
  FactorHighs_inertia(FH, &pos, &neg, &zero, zero_tolerance);

  // triangular solve
  int solve_status = FactorHighs_solve(FH, rhs, 1);
  REQUIRE(solve_status == 0);

  // compute error
  double error = 0.0;
  for (int i = 0; i < n; ++i) error += fabs(rhs[i] - lhs[i]);
  REQUIRE(error < 1e-12);

  // terminate
  FactorHighs_symbolic_destroy(S);
  FactorHighs_destroy(FH);
  FactorHighs_terminate();
}

TEST_CASE("test-hipo-rowless", "[highs_hipo]") {
  // HiPO removes fixed columns and then empty rows, so its internal model can
  // have no rows (m = 0) or no rows and no columns (m = n = 0), although the
  // original LP has a nonzero matrix. Check every Newton system option.
  //
  // min   x0 + x1 (+ x2)
  // s.t.  x0      >= 1
  //       x0 + x1 <= 5
  //       x0 = 2, x1 = 1 fixed, 0 <= x2 <= 10 (first case only)

  for (HighsInt num_col : {3, 2}) {
    HighsLp lp;
    lp.num_col_ = num_col;
    lp.num_row_ = 2;
    lp.col_cost_ = {1, 1};
    lp.col_lower_ = {2, 1};
    lp.col_upper_ = {2, 1};
    if (num_col == 3) {
      lp.col_cost_.push_back(1);
      lp.col_lower_.push_back(0);
      lp.col_upper_.push_back(10);
    }
    lp.row_lower_ = {1, -kHighsInf};
    lp.row_upper_ = {+kHighsInf, 5};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = {0, 2, 3};
    lp.a_matrix_.index_ = {0, 1, 1};
    lp.a_matrix_.value_ = {1, 1, 1};
    if (num_col == 3) lp.a_matrix_.start_.push_back(3);

    for (const std::string& system :
         {kHighsChooseString, kHipoNormalEqString, kHipoAugmentedString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      h.setOptionValue("solver", "hipo");
      h.setOptionValue("presolve", "off");
      h.setOptionValue(kHipoSystemString, system);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::abs(h.getInfo().objective_function_value - 3) < 1e-6);
    }
  }
  Highs h;
  h.resetGlobalScheduler(true);
}

TEST_CASE("test-hipo-serial-blas", "[highs_hipo]") {
  // Test that HiPO forces OpenBLAS to run in serial, unless
  // hipo_serial_blas is false
  if (!HighsExternalApi::isAvailable<HighsExtras::blas>() ||
      !is_substring_case(HighsExtras::blas::getInfo()->provider, "openblas"))
    return;

  const int initial_threads = HighsExtras::blas::openblas_set_num_threads(0);

  Highs highs;
  bool hipo_serial_blas;
  highs.getOptionValue("hipo_serial_blas", hipo_serial_blas);
  REQUIRE(hipo_serial_blas);

  // By default, HiPO sets the number of OpenBLAS threads to 1
  const int multiple_threads = HighsExtras::blas::openblas_set_num_threads(2);
  runHipoTest(highs, "afiro.mps", -464.753);
  REQUIRE(HighsExtras::blas::openblas_set_num_threads(0) == 1);

  // OpenBLAS may be limited to a single thread, in which case the opt-out
  // cannot be observed
  if (multiple_threads > 1) {
    // With hipo_serial_blas false, HiPO leaves the number of threads
    // unchanged
    REQUIRE(HighsExtras::blas::openblas_set_num_threads(2) == multiple_threads);
    highs.setOptionValue("hipo_serial_blas", false);
    highs.clearSolver();
    runHipoTest(highs, "afiro.mps", -464.753);
    REQUIRE(HighsExtras::blas::openblas_set_num_threads(0) == multiple_threads);
  }

  HighsExtras::blas::openblas_set_num_threads(initial_threads);
  highs.resetThreadScheduler(true);
}

// Factorise the dense symmetric 3x3 matrix A (row-major, full) with the
// Bunch-Kaufman kernel denseFactK and return the factor reconstructed in the
// original ordering, M = P^T (U^T D U) P, with P given by the recorded swaps.
// Off-diagonal entries of M must equal those of A (regularisation only touches
// the diagonal); diagonal entries of M minus A are the regularisation applied.
static std::vector<double> bkFactorReconstruct(const std::vector<double>& A,
                                               const std::vector<hipo::Int>& sgn,
                                               const hipo::FHoptions& options) {
  const hipo::Int n = 3;
  std::vector<double> F(A);  // symmetric, so row/col major does not matter
  std::vector<hipo::Int> sign(sgn);
  std::vector<double> totalreg(n, 0.0);
  std::vector<hipo::Int> swaps(n, -1);
  const double kUnset = 12345.0;
  std::vector<double> pivot_2x2(n, kUnset);
  hipo::DataCollector data;
  hipo::Int status = hipo::denseFactK('U', n, F.data(), n, sign.data(), 0.0,
                                      totalreg.data(), swaps.data(),
                                      pivot_2x2.data(), data, options);
  REQUIRE(status == 0);

  // U unit upper triangular, D block diagonal, in pivoted order
  std::vector<double> U(n * n, 0.0), D(n * n, 0.0);
  for (hipo::Int j = 0; j < n;) {
    if (pivot_2x2[j] == kUnset) {
      D[j + n * j] = 1.0 / F[j + n * j];
      U[j + n * j] = 1.0;
      for (hipo::Int k = j + 1; k < n; ++k) U[j + n * k] = F[j + n * k];
      j += 1;
    } else {
      const double a = F[j + n * j], b = pivot_2x2[j],
                   c = F[j + 1 + n * (j + 1)];
      const double det = a * c - b * b;
      D[j + n * j] = c / det;
      D[j + 1 + n * (j + 1)] = a / det;
      D[j + n * (j + 1)] = D[j + 1 + n * j] = -b / det;
      U[j + n * j] = U[j + 1 + n * (j + 1)] = 1.0;
      for (hipo::Int k = j + 2; k < n; ++k) {
        U[j + n * k] = F[j + n * k];
        U[j + 1 + n * k] = F[j + 1 + n * k];
      }
      j += 2;
    }
  }
  // M_piv = U^T D U
  std::vector<double> Mpiv(n * n, 0.0);
  for (hipo::Int i = 0; i < n; ++i)
    for (hipo::Int k = 0; k < n; ++k) {
      double v = 0.0;
      for (hipo::Int p = 0; p < n; ++p)
        for (hipo::Int q = 0; q < n; ++q)
          v += U[p + n * i] * D[p + n * q] * U[q + n * k];
      Mpiv[i + n * k] = v;
    }
  // position i of the pivoted order holds original index perm[i]
  std::vector<hipo::Int> perm(n);
  for (hipo::Int i = 0; i < n; ++i) perm[i] = i;
  for (hipo::Int i = 0; i < n; ++i) std::swap(perm[i], perm[swaps[i]]);
  std::vector<double> M(n * n, 0.0);
  for (hipo::Int i = 0; i < n; ++i)
    for (hipo::Int k = 0; k < n; ++k)
      M[perm[i] + n * perm[k]] = Mpiv[i + n * k];
  return M;
}

TEST_CASE("test-hipo-bk-use-pivot-r", "[highs_hipo]") {
  // Bunch-Kaufman kernel, "use pivot r" case. The column with the largest
  // diagonal (index 1, sign +1) is moved to position 0, but its regularised
  // pivot is too small, while the regularised diagonal of the column holding
  // the largest off-diagonal entry (sign -1) is large enough: that column must
  // be used as a 1x1 pivot. The recorded swaps must describe the permutation
  // actually applied, and the pivot must get the regularisation of its own
  // sign.
  // loads the BLAS used by the kernel
  if (FactorHighs_initialise(0) != 0) return;

  hipo::FHoptions options;
  options.reg_p = 0.1;
  options.reg_d = 1.0;
  options.pivoting = true;
  const std::vector<hipo::Int> sign{-1, 1, -1};

  // regularisation applied to a 1x1 pivot of sign -1 on the ordinary path
  double ref_reg_neg;
  {
    std::vector<double> F{-5e-4};
    std::vector<hipo::Int> s{-1}, swaps(1);
    std::vector<double> totalreg(1), pivot_2x2(1);
    hipo::DataCollector data;
    REQUIRE(hipo::denseFactK('U', 1, F.data(), 1, s.data(), 0.0,
                             totalreg.data(), swaps.data(), pivot_2x2.data(),
                             data, options) == 0);
    ref_reg_neg = 1.0 / F[0] - (-5e-4);
  }
  REQUIRE(ref_reg_neg < 0);

  // pivot r = 2: after the max-diagonal swap (0,1) the chosen column is
  // the original column 2, so two interchanges are involved
  // pivot r = 1: the chosen column is the original column 0, so the
  // max-diagonal swap must be undone
  for (int test = 0; test < 2; ++test) {
    const double a01 = test == 0 ? 10.0 : 50.0;
    const double a12 = test == 0 ? 50.0 : 10.0;
    const double a02 = 25.0;
    const double d0 = test == 0 ? 0.0 : -5e-4;
    const double d2 = test == 0 ? -5e-4 : 0.0;
    const std::vector<double> A{d0, a01, a02, a01, 1e-3, a12, a02, a12, d2};
    const hipo::Int r_orig = test == 0 ? 2 : 0;

    std::vector<double> M = bkFactorReconstruct(A, sign, options);
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k)
        if (i != k) REQUIRE(std::abs(M[i + 3 * k] - A[i + 3 * k]) < 1e-9);
    const double applied = M[r_orig + 3 * r_orig] - A[r_orig + 3 * r_orig];
    REQUIRE(std::abs(applied - ref_reg_neg) < 1e-9);
  }

  FactorHighs_terminate();
}

TEST_CASE("test-hipo-bk-2x2-sign", "[highs_hipo]") {
  if (FactorHighs_initialise(0) != 0) return;

  // 2x2 pivot (0,2): the column that was at position 2 (sign -1) moves to
  // position 1 and must be regularised with its own sign, not with the sign
  // of the column it replaced (sign +1). 2x2 pivots are regularised once.
  {
    hipo::FHoptions opt2;
    opt2.reg_p = 1e-4;
    opt2.reg_d = 1e-3;
    opt2.pivoting = true;
    const std::vector<hipo::Int> sign2{1, 1, -1};
    const std::vector<double> A{1e-3, 1.0, 50.0, 1.0, 0.0, 0.0, 50.0, 0.0, 0.0};
    std::vector<double> M = bkFactorReconstruct(A, sign2, opt2);
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k)
        if (i != k) REQUIRE(std::abs(M[i + 3 * k] - A[i + 3 * k]) < 1e-9);
    REQUIRE(std::abs(M[0] - A[0] - opt2.reg_p) < 1e-12);
    REQUIRE(std::abs(M[2 + 3 * 2] - A[2 + 3 * 2] + opt2.reg_d) < 1e-12);
  }
  FactorHighs_terminate();
}

static HighsModelStatus hipoRayTestSolve(const HighsLp& lp, double& obj) {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.setOptionValue("solver", "hipo");
  h.setOptionValue("presolve", "off");
  h.run();
  obj = h.getInfo().objective_function_value;
  const HighsModelStatus status = h.getModelStatus();
  h.resetGlobalScheduler(true);
  return status;
}

TEST_CASE("test-hipo-dual-infeas-certificate", "[highs_hipo]") {
  // min -x0 - x2 + c1 x1
  // s.t. x0 - x1 = 1, x2 + x3 <= 5, 0 <= x0 <= ub0, x1, x2, x3 >= 0
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 0, -1, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {1, -kHighsInf};
  lp.row_upper_ = {1, 5};
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {1, -1, 1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  double obj;

  // unbounded: ray x0 = x1 -> inf
  HighsModelStatus status = hipoRayTestSolve(lp, obj);
  REQUIRE((status == HighsModelStatus::kUnbounded ||
           status == HighsModelStatus::kUnboundedOrInfeasible));

  // bounded, with a large upper bound on x0: the primal objective diverges
  // from the dual one along a direction that leaves the box, which is no ray
  lp.col_upper_[0] = 1e12;
  lp.col_cost_[1] = 0.999;
  status = hipoRayTestSolve(lp, obj);
  REQUIRE(status == HighsModelStatus::kOptimal);
  const double expected_obj = -0.001 * 1e12 - 0.999;
  REQUIRE(std::abs(obj - expected_obj) / std::abs(expected_obj) < 1e-6);

  // unbounded along free variables: x0 = x2 -> -inf
  HighsLp lp2;
  lp2.num_col_ = 3;
  lp2.num_row_ = 2;
  lp2.col_cost_ = {1, 1, 0};
  lp2.col_lower_ = {-kHighsInf, 0, -kHighsInf};
  lp2.col_upper_ = {kHighsInf, 10, kHighsInf};
  lp2.row_lower_ = {0, -kHighsInf};
  lp2.row_upper_ = {0, 4};
  lp2.a_matrix_.start_ = {0, 1, 2, 4};
  lp2.a_matrix_.index_ = {0, 1, 0, 1};
  lp2.a_matrix_.value_ = {1, 1, -1, 1};
  lp2.a_matrix_.format_ = MatrixFormat::kColwise;
  status = hipoRayTestSolve(lp2, obj);
  REQUIRE((status == HighsModelStatus::kUnbounded ||
           status == HighsModelStatus::kUnboundedOrInfeasible));
}

TEST_CASE("test-hipo-memory-guard", "[highs_hipo]") {
  using hipo::NlaMemoryGuard;
  const double gb = 1024.0 * 1024.0 * 1024.0;
  // faked memory readings
  const double ram_252 = 252 * gb;

  // fits everywhere: NE kept
  REQUIRE(hipo::nlaMemoryGuard(10 * gb, 5 * gb, ram_252) ==
          NlaMemoryGuard::kKeepNE);
  // soft limit: NE above half the memory, AS below it
  REQUIRE(hipo::nlaMemoryGuard(150 * gb, 100 * gb, ram_252) ==
          NlaMemoryGuard::kASFits);
  // NE above half but below the hard limit, AS above half: NE kept
  REQUIRE(hipo::nlaMemoryGuard(150 * gb, 140 * gb, ram_252) ==
          NlaMemoryGuard::kKeepNE);
  // as on Mittelmann L2CTA3D: NE 250 GB on 252 GB, AS above half but smaller than NE
  REQUIRE(hipo::nlaMemoryGuard(250 * gb, 180 * gb, ram_252) ==
          NlaMemoryGuard::kNEDoesNotFit);
  // NE does not fit, AS larger still: NE kept
  REQUIRE(hipo::nlaMemoryGuard(250 * gb, 300 * gb, ram_252) ==
          NlaMemoryGuard::kKeepNE);

  // container limit below the physical memory
  REQUIRE(hipo::parseCgroupMemoryLimit("max") == 0.0);
  REQUIRE(hipo::parseCgroupMemoryLimit("") == 0.0);
  REQUIRE(hipo::parseCgroupMemoryLimit("8589934592") == 8 * gb);
  const double cgroup = hipo::parseCgroupMemoryLimit("8589934592\n");
  REQUIRE(hipo::effectiveMemoryBytes(ram_252, cgroup) == 8 * gb);
  REQUIRE(hipo::effectiveMemoryBytes(ram_252, 0.0) == ram_252);
  // cgroup v1 "unlimited" value is above the physical memory
  REQUIRE(hipo::effectiveMemoryBytes(
              ram_252, hipo::parseCgroupMemoryLimit("9223372036854771712")) ==
          ram_252);
  // NE 7 GB under an 8 GB container limit, AS 5 GB: AS used
  REQUIRE(hipo::nlaMemoryGuard(7 * gb, 5 * gb, 8 * gb) ==
          NlaMemoryGuard::kNEDoesNotFit);
  REQUIRE(hipo::nlaMemoryGuard(7 * gb, 5 * gb, ram_252) ==
          NlaMemoryGuard::kKeepNE);
}
