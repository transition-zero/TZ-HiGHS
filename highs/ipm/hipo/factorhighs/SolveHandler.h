#ifndef FACTORHIGHS_SOLVE_HANDLER_H
#define FACTORHIGHS_SOLVE_HANDLER_H

#include <memory>
#include <vector>

#include "DataCollector.h"
#include "Symbolic.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "FactorHighsOptions.h"

namespace hipo {

// Columns of the factorisation, stored by supernode in one buffer: supernode
// sn occupies entries [start(sn), start(sn + 1)). One allocation instead of
// one per supernode; the buffer is reused by later factorisations and grows
// only when a factorisation needs more space.
class SnColumns {
  std::unique_ptr<double[]> data_{};
  Int64 capacity_ = 0;
  std::vector<Int64> start_{};

 public:
  // start must have one entry per supernode plus one (the total size); the
  // entries of the buffer are left uninitialised.
  void setLayout(std::vector<Int64>&& start, Int64 extra_space) {
    start_ = std::move(start);
    const Int64 total = start_.back() + extra_space;
    if (total > capacity_) {
      data_.reset();
      data_.reset(new double[total]);
      capacity_ = total;
    }
  }
  double* operator[](Int sn) { return data_.get() + start_[sn]; }
  const double* operator[](Int sn) const { return data_.get() + start_[sn]; }
  Int64 size(Int sn) const { return start_[sn + 1] - start_[sn]; }

  // Scratch space for the full frontal matrices of the factorisation (the
  // stored columns keep only the lower triangle of the diagonal blocks). One
  // stack per thread: a thread runs other tasks only while it waits inside a
  // task, and those finish first, so the scratch of a thread is used in LIFO
  // order. The memory is kept for later factorisations.
  void initScratch(Int num_threads) {
    if ((Int)scratch_.size() < num_threads) scratch_.resize(num_threads);
  }
  double* pushScratch(Int thread, Int64 size) {
    return scratch_[thread].push(size);
  }
  void popScratch(Int thread, Int64 size) { scratch_[thread].pop(size); }

 private:
  class ScratchStack {
    struct Chunk {
      std::unique_ptr<double[]> data{};
      Int64 cap = 0;
      Int64 used = 0;
    };
    std::vector<Chunk> chunks_{};
    Int top_ = 0;

   public:
    double* push(Int64 size) {
      if (chunks_.empty()) chunks_.resize(1);
      if (chunks_[top_].used > 0 &&
          chunks_[top_].cap - chunks_[top_].used < size) {
        ++top_;
        if ((Int)chunks_.size() <= top_) chunks_.resize(top_ + 1);
      }
      Chunk& c = chunks_[top_];
      if (c.cap - c.used < size) {
        // c is empty here: replace it with a larger chunk
        c.data.reset();
        c.data.reset(new double[size]);
        c.cap = size;
      }
      double* p = c.data.get() + c.used;
      c.used += size;
      return p;
    }
    void pop(Int64 size) {
      chunks_[top_].used -= size;
      if (chunks_[top_].used == 0 && top_ > 0) --top_;
    }
  };
  std::vector<ScratchStack> scratch_{};
};

// Interface class to handle different formats of dense matrices during the
// solve phase.
// Any implementation of a specific format needs to define:
// - forwardSolve  : to perform the solve with matrix L
// - backwardSolve : to perform the solve with matrix L^T
// - diagSolve     : to perform the solve with matrix D

class SolveHandler {
 protected:
  const Symbolic& S_;
  const SnColumns& sn_columns_;
  DataCollector& data_;

  const FHoptions& options_;

 public:
  SolveHandler(const Symbolic& S,
               const SnColumns& sn_columns,
               DataCollector& data, const FHoptions& options);

  // avoid copies
  SolveHandler(const SolveHandler&) = delete;
  SolveHandler& operator=(const SolveHandler&) = delete;

  // virtual destructor
  virtual ~SolveHandler() = default;

  // =================================================================
  // Pure virtual functions.
  // These need to be defined by any derived class.
  // =================================================================
  virtual void forwardSolve(double* x) const = 0;
  virtual void backwardSolve(double* x) const = 0;
  virtual void diagSolve(double* x) const = 0;

  // Forward solve followed by diagonal solve. Implementations may fuse the
  // two passes; the result must be identical to forwardSolve then diagSolve.
  virtual void forwardDiagSolve(double* x) const {
    forwardSolve(x);
    diagSolve(x);
  }

  virtual void inertia(Int& pos, Int& neg, Int& zero, double tol) const = 0;
};

}  // namespace hipo

#endif