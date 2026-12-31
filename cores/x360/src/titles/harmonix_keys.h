// The keys of the songs in Harmonix's titles. Such a title sets one of its keys (title_keys.h), for
// which the console uses another that only its hypervisor has. The player can put those into a file of
// their own; for each one that is known, what the title sets is replaced. No key is part of UCL: only
// the SHA-256 of each is here, to tell which is which.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), fix 147c, MIT.
#ifndef UCL_TITLES_HARMONIX_KEYS_H_
#define UCL_TITLES_HARMONIX_KEYS_H_

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "titles/title_keys.h"

namespace ucl {
namespace titles {

inline constexpr char kHarmonixFile[] = "harmonix-keys.txt";  // in the title's data folder

struct HarmonixKey {
  std::string_view set;   // SHA-256 of the key the title sets
  std::string_view used;  // and of the one the console uses for it
};
inline constexpr HarmonixKey kHarmonixKeys[] = {
    {"f01fb0b0d7a9c47b0d2d5e121ad214675c381c9133dd3ee672248fb5ecc61ad5",
     "844bafe33509c8af642b6dafa82aa85011d375783b17d2d9a9290418b5f4661b"},
    {"ce99ceeafd02e6352f07ef6a9168e9645419ede5e4376365bca6f845bc8b657a",
     "60d66b53445d6c7b3be30944fccf16f19ba66ce1498c59c86e006c029c0d1fae"},
    {"af397fefcf1486e32f90e0caca343dba4858f2ba4229a061caf635f85496b558",
     "57362aee3db9519689a7cd092ac3e39ca9ac3b5eae0ca69e466921d9db527401"},
    {"c967a13c7c87ab798b6f9781ddd74262e334bb66def8b39fafd9e21cf1f3254c",
     "7fdc3e9bda7d48002d7a24daadd2a9230787125dd9ba4bf4dc82e90c0e5e3471"},
};

// The bytes a text lists, as 0x12 each or as 32 hexadecimal digits for 16 of them; the rest is skipped.
inline std::vector<uint8_t> ListedBytes(std::string_view text) {
  std::vector<uint8_t> bytes;
  const auto letter = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
  const auto digit = [](char c) {
    return c >= '0' && c <= '9'   ? c - '0'
           : c >= 'a' && c <= 'f' ? c - 'a' + 10
           : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                  : -1;
  };
  for (size_t at = 0; at < text.size();) {
    size_t end = at;
    while (end < text.size() && letter(text[end])) {
      ++end;
    }
    std::string_view word = text.substr(at, end - at);
    at = end + 1;
    if (word.size() == 4 && word[0] == '0' && (word[1] == 'x' || word[1] == 'X')) {
      word.remove_prefix(2);
    } else if (word.size() != 2 * sizeof(TitleKey)) {
      continue;
    }
    std::vector<uint8_t> read;
    for (size_t n = 0; n < word.size(); n += 2) {
      const int high = digit(word[n]), low = digit(word[n + 1]);
      if (high < 0 || low < 0) {
        break;
      }
      read.push_back(uint8_t(high << 4 | low));
    }
    if (read.size() == word.size() / 2) {
      bytes.insert(bytes.end(), read.begin(), read.end());
    }
  }
  return bytes;
}

// The key with this SHA-256 among all 16 bytes in a row. `sha256(data, size)` gives lower-case digits.
template <typename Sha256>
std::optional<TitleKey> FindKey(const std::vector<uint8_t>& bytes, std::string_view wanted,
                                Sha256&& sha256) {
  TitleKey key;
  for (size_t at = 0; at + key.size() <= bytes.size(); ++at) {
    if (sha256(bytes.data() + at, key.size()) == wanted) {
      std::memcpy(key.data(), bytes.data() + at, key.size());
      return key;
    }
  }
  return std::nullopt;
}

// Which of the keys a title sets, if it is one of them.
template <typename Sha256>
const HarmonixKey* FindHarmonixKey(const void* set, uint32_t size, Sha256&& sha256) {
  if (set && size == sizeof(TitleKey)) {
    const std::string hash = sha256(set, size);
    for (const HarmonixKey& key : kHarmonixKeys) {
      if (hash == key.set) {
        return &key;
      }
    }
  }
  return nullptr;
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_HARMONIX_KEYS_H_
