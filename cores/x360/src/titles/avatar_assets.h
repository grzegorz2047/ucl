// The set of avatar assets a title gets while Xenia has no avatars: no components, so nothing to see,
// but a skeleton, from which titles take the player's figure (Kinect Sports). Without room for it a
// title allocates 0 bytes and then reads the set from whatever lies behind them in its heap.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360),
// include/xbox360ps5/avatar_assets.hpp and avatar_skeleton.hpp, MIT, Copyright (c) 2026 Xbox360PS5
// contributors. The names and parents of the bones are those of AvatarBone in XNA; the numbers were
// made up there, none are from an avatar.
#ifndef UCL_TITLES_AVATAR_ASSETS_H_
#define UCL_TITLES_AVATAR_ASSETS_H_

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace ucl {
namespace titles {

// Of the set: +0 the skeleton's address, +8 the number of components, +0x10 their address.
constexpr uint32_t kAvatarAssetsBytes = 0x2000;
constexpr uint32_t kAvatarGpuBytes = 0x1000;
constexpr uint32_t kAvatarSkeletonAt = 0x100;
constexpr uint32_t kAvatarBonesAt = 0x110;
constexpr uint32_t kAvatarBoneBytes = 0x60;

constexpr uint32_t kNoBone = 0xFF;

struct AvatarBone {
  const char* name;
  uint32_t parent;
  // From the parent, in metres, with the arms out to the sides: +x is the avatar's left, +y up.
  float at[3];
};

inline constexpr AvatarBone kAvatarBones[] = {
    {"BASE", kNoBone, {0, 0, 0}},
    {"BACKA", 0, {0, 0.58f, 0}},
    {"LF_H", 0, {0.09f, 0.55f, 0}},
    {"RT_H", 0, {-0.09f, 0.55f, 0}},
    {"SC_BASE", 0, {0, 0.55f, 0}},
    {"BACKB", 1, {0, 0.14f, 0}},
    {"LF_K", 2, {0, -0.25f, 0}},
    {"LF_SC_H", 2, {0, -0.12f, 0}},
    {"RT_K", 3, {0, -0.25f, 0}},
    {"RT_SC_H", 3, {0, -0.12f, 0}},
    {"SC_BACKA", 1, {0, 0.07f, 0}},
    {"LF_A", 6, {0, -0.25f, 0}},
    {"LF_C", 5, {0.03f, 0.14f, 0}},
    {"LF_SC_K", 6, {0, -0.12f, 0}},
    {"NECK", 5, {0, 0.18f, 0}},
    {"RT_A", 8, {0, -0.25f, 0}},
    {"RT_C", 5, {-0.03f, 0.14f, 0}},
    {"RT_SC_K", 8, {0, -0.12f, 0}},
    {"SC_BACKB", 5, {0, 0.08f, 0}},
    {"HEAD", 14, {0, 0.06f, 0}},
    {"LF_S", 12, {0.1f, 0, 0}},
    {"LF_T", 11, {0, -0.04f, 0.1f}},
    {"RT_S", 16, {-0.1f, 0, 0}},
    {"RT_T", 15, {0, -0.04f, 0.1f}},
    {"SC_NECK", 14, {0, 0.03f, 0}},
    {"LF_E", 20, {0.18f, 0, 0}},
    {"LF_SC_S", 20, {0.09f, 0, 0}},
    {"LF_SC_S_SK", 20, {0.09f, 0, 0}},
    {"RT_E", 22, {-0.18f, 0, 0}},
    {"RT_SC_S", 22, {-0.09f, 0, 0}},
    {"RT_SC_S_SK", 22, {-0.09f, 0, 0}},
    {"LF_E_SKIN", 25, {0, 0, 0}},
    {"LF_SC_E", 25, {0.08f, 0, 0}},
    {"LF_W", 25, {0.16f, 0, 0}},
    {"RT_E_SKIN", 28, {0, 0, 0}},
    {"RT_SC_E", 28, {-0.08f, 0, 0}},
    {"RT_W", 28, {-0.16f, 0, 0}},
    {"LF_FINGA", 33, {0.05f, 0, 0.02f}},
    {"LF_FINGB", 33, {0.05f, 0, 0.007f}},
    {"LF_FINGC", 33, {0.05f, 0, -0.007f}},
    {"LF_FINGD", 33, {0.045f, 0, -0.02f}},
    {"LF_PROP", 33, {0.04f, -0.02f, 0}},
    {"LF_SPECIAL", 33, {0, 0, 0}},
    {"LF_THUMB", 33, {0.02f, 0, 0.025f}},
    {"RT_FINGA", 36, {-0.05f, 0, 0.02f}},
    {"RT_FINGB", 36, {-0.05f, 0, 0.007f}},
    {"RT_FINGC", 36, {-0.05f, 0, -0.007f}},
    {"RT_FINGD", 36, {-0.045f, 0, -0.02f}},
    {"RT_PROP", 36, {-0.04f, -0.02f, 0}},
    {"RT_SPECIAL", 36, {0, 0, 0}},
    {"RT_THUMB", 36, {-0.02f, 0, 0.025f}},
    {"LF_FINGA1", 37, {0.025f, 0, 0}},
    {"LF_FINGB1", 38, {0.025f, 0, 0}},
    {"LF_FINGC1", 39, {0.025f, 0, 0}},
    {"LF_FINGD1", 40, {0.02f, 0, 0}},
    {"LF_THUMB1", 43, {0.02f, 0, 0.01f}},
    {"RT_FINGA1", 44, {-0.025f, 0, 0}},
    {"RT_FINGB1", 45, {-0.025f, 0, 0}},
    {"RT_FINGC1", 46, {-0.025f, 0, 0}},
    {"RT_FINGD1", 47, {-0.02f, 0, 0}},
    {"RT_THUMB1", 50, {-0.02f, 0, 0.01f}},
    {"LF_FINGA2", 51, {0.02f, 0, 0}},
    {"LF_FINGB2", 52, {0.02f, 0, 0}},
    {"LF_FINGC2", 53, {0.02f, 0, 0}},
    {"LF_FINGD2", 54, {0.016f, 0, 0}},
    {"LF_THUMB2", 55, {0.016f, 0, 0.008f}},
    {"RT_FINGA2", 56, {-0.02f, 0, 0}},
    {"RT_FINGB2", 57, {-0.02f, 0, 0}},
    {"RT_FINGC2", 58, {-0.02f, 0, 0}},
    {"RT_FINGD2", 59, {-0.016f, 0, 0}},
    {"RT_THUMB2", 60, {-0.016f, 0, 0.008f}},
};
constexpr uint32_t kAvatarBoneCount = sizeof(kAvatarBones) / sizeof(kAvatarBones[0]);
static_assert(kAvatarBonesAt + kAvatarBoneCount * kAvatarBoneBytes <= kAvatarAssetsBytes);

struct AvatarFigure {
  bool female = false;
  // In percent, from -100 (the shortest, the thinnest) to 100.
  int height = 0, weight = 0;
};

// Bones with SC in their name carry the figure. Along the bone is x in the arms, y elsewhere.
inline void AvatarBoneScale(uint32_t bone, const AvatarFigure& figure, float (&scale)[3]) {
  scale[0] = scale[1] = scale[2] = 1;
  const std::string_view name = kAvatarBones[bone].name;
  const bool side = name.starts_with("LF_SC_") || name.starts_with("RT_SC_");
  if (!side && !name.starts_with("SC_")) {
    return;
  }
  const bool arm = side && (name[6] == 'S' || name[6] == 'E');
  const float length = 1 + 0.12f * float(std::clamp(figure.height, -100, 100)) / 100;
  float width = 1 + 0.25f * float(std::clamp(figure.weight, -100, 100)) / 100;
  if (figure.female) {
    if (name == "SC_BASE" || (side && name[6] == 'H')) {
      width *= 1.06f;
    } else if (name == "SC_BACKB" || arm) {
      width *= 0.94f;
    }
  }
  scale[0] = arm ? length : width;
  scale[1] = arm ? width : length;
  scale[2] = width;
}

// `address` is where the title sees `assets`.
inline void WriteAvatarAssets(uint8_t* assets, uint32_t address, const AvatarFigure& figure) {
  std::memset(assets, 0, kAvatarAssetsBytes);
  const auto put = [assets](uint32_t at, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
      assets[at + i] = uint8_t(value >> (24 - 8 * i));
    }
  };
  const auto put_real = [&put](uint32_t at, float value) {
    put(at, std::bit_cast<uint32_t>(value));
  };
  put(0, address + kAvatarSkeletonAt);
  put(kAvatarSkeletonAt, kAvatarBoneCount);
  put(kAvatarSkeletonAt + 4, address + kAvatarBonesAt);
  for (uint32_t n = 0; n < kAvatarBoneCount; ++n) {
    const uint32_t at = kAvatarBonesAt + n * kAvatarBoneBytes;
    const uint32_t parent = kAvatarBones[n].parent;
    // The next one after n that hangs from `from`.
    const auto next = [n](uint32_t from) {
      for (uint32_t other = n + 1; other < kAvatarBoneCount; ++other) {
        if (kAvatarBones[other].parent == from) {
          return other;
        }
      }
      return kNoBone;
    };
    put(at, parent);
    put(at + 4, next(n));
    put(at + 8, next(parent));
    float scale[3];
    AvatarBoneScale(n, figure, scale);
    for (uint32_t i = 0; i < 3; ++i) {
      put_real(at + 0x10 + 4 * i, kAvatarBones[n].at[i]);  // at rest
      put_real(at + 0x30 + 4 * i, kAvatarBones[n].at[i]);  // now
      put_real(at + 0x50 + 4 * i, scale[i]);
    }
    // Turned by nothing, as quaternions, and the fourth of the scale.
    for (const uint32_t one : {0x2Cu, 0x4Cu, 0x5Cu}) {
      put_real(at + one, 1);
    }
  }
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_AVATAR_ASSETS_H_
