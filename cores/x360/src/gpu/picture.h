// What the player can do to the finished picture on its way to the window: colours, whole-number
// scaling and scanlines. The shader (ui/shaders/guest_output_picture.xesli) has the same colours.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its fixes 141, 141b and
// 213: include/xbox360ps5/picture_features.hpp, MIT, Copyright (c) 2026 Xbox360PS5 contributors, and
// xenia/gpu/vulkan/swap_effects.h, BSD-3-Clause.
#ifndef UCL_GPU_PICTURE_H_
#define UCL_GPU_PICTURE_H_

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ucl {
namespace gpu {

// The names in the settings file; the index is what the menu and the presenter keep.
inline constexpr std::string_view kColourNames[] = {"none", "deep_black", "vibrant", "neutral"};
inline constexpr std::string_view kScanlineNames[] = {"none", "subtle", "medium"};

template <size_t count>
constexpr uint32_t IndexOf(const std::string_view (&names)[count], std::string_view name) {
  for (uint32_t n = 0; n < count; ++n) {
    if (names[n] == name) {
      return n;
    }
  }
  return 0;
}

// 0 and 1 stay as they are, and so does the order of the levels between them.
struct Colours {
  float toe_end = 0;       // shadows below this get deeper,
  float toe_depth = 0;     // by this much
  float contrast = 0;
  float vibrance = 0;      // more colour, the less of it there is; grey stays grey
  float inverse_gamma = 1;
};

constexpr Colours ColoursOf(uint32_t index) {
  switch (index) {
    case 1:
      return {0.06f, 1.0f, 0, 0.10f, 1};
    case 2:
      return {0, 0, 0, 0.35f, 1};
    case 3:
      return {0, 0, 0.10f, 0, 1.0f / 1.05f};
    default:
      return {};
  }
}

struct Rectangle {
  int32_t x, y;
  uint32_t width, height;  // no width: there is none
};

// The largest picture in the window in which each pixel of the title's is as large as the others, in
// the shape aspect_x : aspect_y within 1%. 640x480 for a wide screen is 4 times as wide and 3 times
// as high.
constexpr Rectangle WholeNumberRectangle(uint32_t width, uint32_t height, uint32_t aspect_x,
                                         uint32_t aspect_y, uint32_t window_width,
                                         uint32_t window_height) {
  if (!width || !height) {
    return {};
  }
  if (!aspect_x || !aspect_y) {
    aspect_x = width;
    aspect_y = height;
  }
  const uint64_t one_down = uint64_t(height) * aspect_x;
  const uint64_t one_across = uint64_t(width) * aspect_y;
  for (uint32_t down = window_height / height; down; --down) {
    const uint64_t wanted = down * one_down;
    const uint64_t across = (wanted + one_across / 2) / one_across;
    if (!across || across * width > window_width) {
      continue;
    }
    const uint64_t got = across * one_across;
    if ((got > wanted ? got - wanted : wanted - got) * 100 > wanted) {
      continue;
    }
    const uint32_t w = uint32_t(across * width), h = down * height;
    return {int32_t(window_width - w) / 2, int32_t(window_height - h) / 2, w, h};
  }
  return {};
}

// Of each `period` rows of the window, those from `dark` on lose `strength` of their light.
struct Scanlines {
  uint32_t period = 1;
  uint32_t dark = 1;
  float strength = 0;
};

// `whole`: from WholeNumberRectangle, so that the lines can follow those of the title.
constexpr Scanlines ScanlinesOf(uint32_t index, uint32_t height, uint32_t title_height, bool whole) {
  if (!index || !height || !title_height) {
    return {};
  }
  const float strength = index == 1 ? 0.18f : 0.36f;
  const uint32_t scale = height / title_height;
  if (whole && scale >= 2 && scale <= 6) {
    return {scale, (scale + 1) / 2, strength};
  }
  return height >= 1440 ? Scanlines{4, 2, strength} : Scanlines{2, 1, strength};
}

}  // namespace gpu
}  // namespace ucl

#endif  // UCL_GPU_PICTURE_H_
