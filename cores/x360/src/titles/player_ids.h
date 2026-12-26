// Who the players are to titles, to other consoles and to the Xenia server. The same in every title of
// this computer, and not the same as on any other: two consoles in a System Link game tell the players
// apart by these.
#ifndef UCL_TITLES_PLAYER_IDS_H_
#define UCL_TITLES_PLAYER_IDS_H_

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace ucl {
namespace titles {

constexpr uint32_t kPlayers = 4;

struct PlayerIds {
  std::array<uint64_t, kPlayers> offline{}, online{};

  bool operator==(const PlayerIds&) const = default;

  // The number of the player with this offline XUID, or kPlayers.
  uint32_t Find(uint64_t xuid) const {
    uint32_t player = 0;
    while (player < kPlayers && offline[player] != xuid) {
      ++player;
    }
    return player;
  }
};

inline bool IsOfflineId(uint64_t xuid) { return xuid >> 48 == 0xE000; }
inline bool IsOnlineId(uint64_t xuid) { return xuid >> 48 == 0x0009; }

// The file: a line for each player, the offline and the online XUID in hexadecimal digits. What is
// not one of these is 0.
inline PlayerIds ParsePlayerIds(std::string_view text) {
  PlayerIds ids;
  for (uint32_t player = 0; player < kPlayers && !text.empty(); ++player) {
    std::string_view line = text.substr(0, text.find('\n'));
    text.remove_prefix(line.size() < text.size() ? line.size() + 1 : text.size());
    uint64_t values[2] = {};
    for (uint64_t& value : values) {
      line.remove_prefix(line.find_first_not_of(' ') < line.size() ? line.find_first_not_of(' ')
                                                                   : line.size());
      const auto end = std::from_chars(line.data(), line.data() + line.size(), value, 16);
      line.remove_prefix(size_t(end.ptr - line.data()));
    }
    ids.offline[player] = IsOfflineId(values[0]) ? values[0] : 0;
    ids.online[player] = IsOnlineId(values[1]) ? values[1] : 0;
  }
  return ids;
}

inline std::string FormatPlayerIds(const PlayerIds& ids) {
  std::string text;
  for (uint32_t player = 0; player < kPlayers; ++player) {
    char line[48];
    std::snprintf(line, sizeof(line), "%016llX %016llX\n",
                  static_cast<unsigned long long>(ids.offline[player]),
                  static_cast<unsigned long long>(ids.online[player]));
    text += line;
  }
  return text;
}

// Makes those that are missing, or there twice, from random numbers.
template <typename Random>
PlayerIds CompletePlayerIds(PlayerIds ids, Random&& random) {
  const auto complete = [&](std::array<uint64_t, kPlayers>& xuids, uint64_t prefix, uint64_t mask) {
    for (uint32_t player = 0; player < kPlayers; ++player) {
      const auto taken = [&] {
        for (uint32_t other = 0; other < player; ++other) {
          if (xuids[other] == xuids[player]) {
            return true;
          }
        }
        return !xuids[player];
      };
      while (taken()) {
        xuids[player] = prefix << 48 | (uint64_t(random()) & mask);
      }
    }
  };
  complete(ids.offline, 0xE000, 0xFFFFFFFFFFFF);
  // As many digits as Xenia gives an online account.
  complete(ids.online, 0x0009, 0x7FFFFFFF);
  return ids;
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_PLAYER_IDS_H_
