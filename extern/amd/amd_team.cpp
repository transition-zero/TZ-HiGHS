/* Added by TransitionZero for TZ-HiGHS, 2026. See FORK.md. */
/* ========================================================================= */
/* === amd_team: helper threads for AMD's long inner scans (TZ-HiGHS) ====== */
/* ========================================================================= */

/* See amd_team.h. A run publishes nt chunks under a new generation; the
 * caller and the helpers claim chunks with a compare-and-swap on one word
 * (generation, next chunk), so the caller never waits for a helper that has
 * not started (it takes the chunk itself), only for chunks already claimed.
 * Idle helpers spin briefly, then yield the core between polls, so that they
 * give way to other runnable threads (METIS's pool, another ordering). */

#include "amd_team.h"

#include <atomic>
#include <cstdint>
#include <new>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {
inline void cpuRelax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
  __yield();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield");
#endif
}

// polls of an idle helper before it starts yielding the core between polls
const int kSpinsBeforeYield = 1 << 12;

inline uint64_t pack(uint32_t gen, uint32_t chunk) {
  return (static_cast<uint64_t>(gen) << 32) | chunk;
}
inline uint32_t genOf(uint64_t s) { return static_cast<uint32_t>(s >> 32); }
inline uint32_t chunkOf(uint64_t s) { return static_cast<uint32_t>(s); }
}  // namespace

struct Highs_amd_team {
  int nt = 1;
  std::vector<std::thread> threads;
  // (generation, next unclaimed chunk); chunk >= nt: nothing left to claim
  std::atomic<uint64_t> state{0};
  std::atomic<int> done{0};
  std::atomic<bool> stop{false};
  // job of the current generation: written by the caller before it publishes
  // the generation, read by a helper only after it has claimed a chunk
  void (*fn)(void*, int, int) = nullptr;
  void* ctx = nullptr;

  // claim and run chunks of the current generation; returns true if any ran
  bool claimAndRun() {
    bool ran = false;
    uint64_t s = state.load(std::memory_order_acquire);
    while (chunkOf(s) < static_cast<uint32_t>(nt)) {
      if (state.compare_exchange_weak(s, pack(genOf(s), chunkOf(s) + 1),
                                      std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
        fn(ctx, static_cast<int>(chunkOf(s)), nt);
        done.fetch_add(1, std::memory_order_acq_rel);
        ran = true;
        s = state.load(std::memory_order_acquire);
      }
    }
    return ran;
  }

  void work() {
    int idle = 0;
    while (!stop.load(std::memory_order_acquire)) {
      if (claimAndRun()) {
        idle = 0;
        continue;
      }
      if (++idle < kSpinsBeforeYield)
        cpuRelax();
      else
        std::this_thread::yield();
    }
  }
};

extern "C" {

Highs_amd_team* Highs_amd_team_create(int helpers) {
  if (helpers <= 0) return nullptr;
  Highs_amd_team* team = new (std::nothrow) Highs_amd_team;
  if (!team) return nullptr;
  team->nt = helpers + 1;
  // nothing to claim until the first run
  team->state.store(pack(0, static_cast<uint32_t>(team->nt)));
  try {
    team->threads.reserve(helpers);
    for (int k = 0; k < helpers; ++k)
      team->threads.emplace_back([team]() { team->work(); });
  } catch (...) {
    team->stop.store(true, std::memory_order_release);
    for (std::thread& t : team->threads) t.join();
    delete team;
    return nullptr;
  }
  return team;
}

int Highs_amd_team_size(const Highs_amd_team* team) {
  return team ? team->nt : 1;
}

void Highs_amd_team_run(Highs_amd_team* team, void (*fn)(void*, int, int),
                        void* ctx) {
  if (!team) {
    fn(ctx, 0, 1);
    return;
  }
  // every chunk of the previous run is done, so no helper reads fn / ctx now
  team->fn = fn;
  team->ctx = ctx;
  team->done.store(0, std::memory_order_relaxed);
  const uint32_t gen =
      genOf(team->state.load(std::memory_order_relaxed)) + 1;
  team->state.store(pack(gen, 0), std::memory_order_release);
  team->claimAndRun();
  int spins = 0;
  while (team->done.load(std::memory_order_acquire) < team->nt) {
    if (++spins < kSpinsBeforeYield)
      cpuRelax();
    else
      std::this_thread::yield();
  }
}

void Highs_amd_team_destroy(Highs_amd_team* team) {
  if (!team) return;
  team->stop.store(true, std::memory_order_release);
  for (std::thread& t : team->threads) t.join();
  delete team;
}

}  // extern "C"
