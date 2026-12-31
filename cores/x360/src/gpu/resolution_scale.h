// Drawing in more than the title's resolution (draw_resolution_scale_x and _y): what must stay as it
// is on the console.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its fixes 117k and
// 168: include/xbox360ps5/resolution_scale.hpp and half_pixel.hpp, MIT, Copyright (c) 2026 Xbox360PS5
// contributors.
#ifndef UCL_GPU_RESOLUTION_SCALE_H_
#define UCL_GPU_RESOLUTION_SCALE_H_

#include <cstdint>
#include <string_view>
#include <vector>

namespace ucl {
namespace gpu {

// Passes are known by the width of what they draw to and its samples per pixel.
struct PassSize {
  uint32_t width;
  uint32_t samples;
};

// Reads "800x1 40x4": widths and samples. Leaves out what it cannot read.
inline std::vector<PassSize> ParsePassSizes(std::string_view text) {
  std::vector<PassSize> sizes;
  while (!text.empty()) {
    const size_t end = text.find(' ');
    const std::string_view word = text.substr(0, end);
    text = end == text.npos ? std::string_view() : text.substr(end + 1);
    uint32_t numbers[2] = {};
    size_t which = 0;
    bool good = !word.empty();
    for (const char c : word) {
      if (c == 'x' && !which && numbers[0]) {
        which = 1;
      } else if (c >= '0' && c <= '9' && numbers[which] < 10000) {
        numbers[which] = numbers[which] * 10 + uint32_t(c - '0');
      } else {
        good = false;
      }
    }
    if (good && (numbers[1] == 1 || numbers[1] == 2 || numbers[1] == 4)) {
      sizes.push_back({numbers[0], numbers[1]});
    }
  }
  return sizes;
}

inline bool HasPassSize(const std::vector<PassSize>& sizes, uint32_t width, uint32_t samples) {
  for (const PassSize& size : sizes) {
    if (size.width == width && size.samples == samples) {
      return true;
    }
  }
  return false;
}

// Direct3D 9 has the centres of pixels at whole coordinates, so Xenia moves all by half a pixel of the
// title's. In a larger picture an edge at a whole coordinate then misses the first of its pixels. How
// much less to move, in pixels of the title, so that it is half a pixel of the larger picture.
constexpr float HalfPixelReduction(uint32_t scale) {
  return scale > 1 ? 0.5f - 0.5f / float(scale) : 0.0f;
}

}  // namespace gpu
}  // namespace ucl

#endif  // UCL_GPU_RESOLUTION_SCALE_H_
