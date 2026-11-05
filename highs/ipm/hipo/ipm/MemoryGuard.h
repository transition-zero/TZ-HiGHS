#ifndef HIPO_MEMORY_GUARD_H
#define HIPO_MEMORY_GUARD_H

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <string>

#include "Parameters.h"

namespace hipo {

// Memory limit in bytes from the content of a cgroup memory limit file
// (cgroup v2 memory.max or v1 memory.limit_in_bytes), or 0 if there is no
// limit ("max", empty or not a number).
inline double parseCgroupMemoryLimit(const std::string& text) {
  const char* begin = text.c_str();
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(begin, &end, 10);
  if (end == begin || errno != 0 || value == 0) return 0.0;
  return static_cast<double>(value);
}

// Memory available to the process: the physical memory, or the cgroup limit
// (a container) if there is one and it is smaller. Zero means unknown.
inline double effectiveMemoryBytes(double physical, double cgroup_limit) {
  if (cgroup_limit > 0.0 && (physical <= 0.0 || cgroup_limit < physical))
    return cgroup_limit;
  return physical;
}

enum class NlaMemoryGuard {
  kKeepNE,         // NE kept
  kASFits,         // NE above the soft limit, AS below it
  kNEDoesNotFit,   // NE above the hard limit, AS smaller than NE
};

// Memory guard of the NE/AS choice, applied when the cost rule prefers NE.
// ne_storage and as_storage are the predicted serial factor storage of NE and
// AS, ram the memory available to the process.
// - AS if NE takes more than kSystemMemoryFraction of the memory and AS does
//   not.
// - AS if NE takes more than kSystemMemoryHardFraction of the memory, so that
//   NE would almost surely run out of memory, and AS needs less than NE: even
//   if AS does not fit under the soft limit, it is the only chance to finish.
inline NlaMemoryGuard nlaMemoryGuard(double ne_storage, double as_storage,
                                     double ram) {
  const double soft = kSystemMemoryFraction * ram;
  const double hard = kSystemMemoryHardFraction * ram;
  if (ne_storage > soft && as_storage <= soft) return NlaMemoryGuard::kASFits;
  if (ne_storage > hard && as_storage < ne_storage)
    return NlaMemoryGuard::kNEDoesNotFit;
  return NlaMemoryGuard::kKeepNE;
}

}  // namespace hipo

#endif
