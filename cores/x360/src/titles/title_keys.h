// The key slots a title may fill with keys of its own (XeKeysSetKey) and then use by number
// (XeKeysAesCbc). No key is part of UCL.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), fix 147b, MIT.
#ifndef UCL_TITLES_TITLE_KEYS_H_
#define UCL_TITLES_TITLE_KEYS_H_

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>

namespace ucl {
namespace titles {

using TitleKey = std::array<uint8_t, 16>;

class TitleKeys {
 public:
  // False for a slot that is not the title's or a key of another size.
  bool Set(uint32_t slot, const void* key, uint32_t size) {
    if (!IsSlot(slot) || !key || size != sizeof(TitleKey)) {
      return false;
    }
    TitleKey copy;
    std::memcpy(copy.data(), key, sizeof(copy));
    std::lock_guard lock(mutex_);
    keys_[slot - kFirst] = copy;
    return true;
  }

  std::optional<TitleKey> Get(uint32_t slot) {
    std::lock_guard lock(mutex_);
    return IsSlot(slot) ? keys_[slot - kFirst] : std::nullopt;
  }

 private:
  static constexpr uint32_t kFirst = 0xE0;
  static constexpr uint32_t kCount = 8;

  static bool IsSlot(uint32_t slot) { return slot >= kFirst && slot - kFirst < kCount; }

  std::mutex mutex_;
  std::array<std::optional<TitleKey>, kCount> keys_;
};

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_TITLE_KEYS_H_
