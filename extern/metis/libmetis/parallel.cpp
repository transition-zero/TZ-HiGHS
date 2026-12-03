/*
 * TZ-HiGHS addition (TransitionZero, 2026), part of the modified METIS: a small dedicated thread pool for METIS's RNG-free
 * kernels (CreateCoarseGraph). The pool runs only kernels whose output does
 * not depend on the thread count or on which thread runs which task, so the
 * ordering is identical for any number of threads. It is independent of the
 * HiGHS task scheduler: workers sleep on a condition variable between
 * parallel regions and never steal or yield HiGHS tasks.
 *
 * Only one parallel region runs at a time; a caller that finds the pool busy
 * (another METIS call in a concurrent ordering task) runs all its tasks
 * serially on its own thread, which gives the same output.
 */
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "metis/metis.h"

namespace {

typedef void (*parfor_fn)(void* ctx, idx_t task, idx_t tid);

class MetisPool {
 public:
  void run(idx_t nthreads, idx_t ntasks, parfor_fn fn, void* ctx) {
    std::unique_lock<std::mutex> region(region_mutex_, std::try_to_lock);
    if (!region.owns_lock() || nthreads <= 1 || ntasks <= 1) {
      for (idx_t t = 0; t < ntasks; t++) fn(ctx, t, 0);
      return;
    }
    idx_t nworkers = std::min(nthreads, ntasks) - 1;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      while ((idx_t)threads_.size() < nworkers) {
        idx_t tid = (idx_t)threads_.size() + 1;
        threads_.emplace_back([this, tid]() { worker(tid); });
        threads_.back().detach();
      }
      fn_ = fn;
      ctx_ = ctx;
      ntasks_ = ntasks;
      next_.store(0, std::memory_order_relaxed);
      active_ = nworkers;
      pending_ = nworkers;
      generation_++;
    }
    wake_.notify_all();
    drain(fn, ctx, ntasks, 0);
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this]() { return pending_ == 0; });
  }

 private:
  void drain(parfor_fn fn, void* ctx, idx_t ntasks, idx_t tid) {
    for (;;) {
      idx_t t = next_.fetch_add(1, std::memory_order_relaxed);
      if (t >= ntasks) break;
      fn(ctx, t, tid);
    }
  }

  void worker(idx_t tid) {
    unsigned long seen = 0;
    for (;;) {
      parfor_fn fn;
      void* ctx;
      idx_t ntasks;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&]() { return generation_ != seen && tid <= active_; });
        seen = generation_;
        fn = fn_;
        ctx = ctx_;
        ntasks = ntasks_;
      }
      drain(fn, ctx, ntasks, tid);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (--pending_ == 0) done_.notify_one();
      }
    }
  }

  std::mutex region_mutex_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  std::vector<std::thread> threads_;
  parfor_fn fn_ = nullptr;
  void* ctx_ = nullptr;
  idx_t ntasks_ = 0;
  std::atomic<idx_t> next_{0};
  idx_t active_ = 0;
  idx_t pending_ = 0;
  unsigned long generation_ = 0;
};

// Never destroyed: workers are detached and may still be blocked on the
// condition variable at process exit.
MetisPool& pool() {
  static MetisPool* p = new MetisPool();
  return *p;
}

}  // namespace

extern "C" void Highs_metis_parfor(idx_t nthreads, idx_t ntasks,
                                   void (*fn)(void*, idx_t, idx_t),
                                   void* ctx) {
  pool().run(nthreads, ntasks, fn, ctx);
}
