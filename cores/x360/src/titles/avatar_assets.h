// The empty set of avatar assets a title gets while Xenia has no avatars: no components, and a
// skeleton without bones. Without room for it a title allocates 0 bytes and then reads the set from
// whatever lies behind them in its heap (Kinect Sports).
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360),
// include/xbox360ps5/avatar_assets.hpp, MIT, Copyright (c) 2026 Xbox360PS5 contributors.
#ifndef UCL_TITLES_AVATAR_ASSETS_H_
#define UCL_TITLES_AVATAR_ASSETS_H_

#include <cstdint>
#include <cstring>

namespace ucl {
namespace titles {

// Of the set: +0 the skeleton's address, +8 the number of components, +0x10 their address.
constexpr uint32_t kAvatarAssetsBytes = 0x100;
constexpr uint32_t kAvatarGpuBytes = 0x1000;
constexpr uint32_t kAvatarSkeletonAt = 0x80;

// `address` is where the title sees `assets`.
inline void WriteEmptyAvatarAssets(uint8_t* assets, uint32_t address) {
  std::memset(assets, 0, kAvatarAssetsBytes);
  const uint32_t skeleton = address + kAvatarSkeletonAt;
  for (int i = 0; i < 4; ++i) {
    assets[i] = uint8_t(skeleton >> (24 - 8 * i));
  }
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_AVATAR_ASSETS_H_
