// The memory a title gets from XamAlloc for an enumerator. On the console, the system app that a
// closed enumerator belongs to frees it. Xenia has no such app: Battlefield 3 lost 21 KiB with each of
// some 15 enumerators a second and had no memory left after a quarter of an hour.
//
// Ported from TrinityX360 v1.0.10, fix 82, include/xbox360ps5/xam_buffers.hpp (MIT,
// https://github.com/grzegorz2047/TrinityX360).
#ifndef UCL_TITLES_XAM_BLOCKS_H_
#define UCL_TITLES_XAM_BLOCKS_H_

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace ucl {
namespace titles {

class XamBlocks {
 public:
  void Allocated(uint32_t address) {
    std::lock_guard lock(mutex_);
    live_.insert(address);
    freed_with_enumerator_.erase(address);
  }

  // XamFree: whether there is anything to free.
  bool Free(uint32_t address) {
    std::lock_guard lock(mutex_);
    live_.erase(address);
    return !freed_with_enumerator_.erase(address);
  }

  // The blocks that the words of an enumerator point to and those of the `others` do not. The caller
  // frees them.
  std::vector<uint32_t> TakeHeld(const std::vector<uint32_t>& words,
                                 const std::vector<uint32_t>& others) {
    std::lock_guard lock(mutex_);
    std::vector<uint32_t> held;
    for (const uint32_t word : words) {
      if (live_.count(word) &&
          std::find(others.begin(), others.end(), word) == others.end()) {
        live_.erase(word);
        freed_with_enumerator_.insert(word);
        held.push_back(word);
      }
    }
    return held;
  }

 private:
  std::mutex mutex_;
  std::unordered_set<uint32_t> live_, freed_with_enumerator_;
};

inline XamBlocks g_xam_blocks;

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_XAM_BLOCKS_H_
