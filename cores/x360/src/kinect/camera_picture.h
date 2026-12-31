// What the phone's camera sees, as the picture of the Kinect's colour camera.
//
// Ported from TrinityX360 v1.0.10, fixes 119 and 214, include/xbox360ps5/camera_picture.hpp (MIT,
// https://github.com/grzegorz2047/TrinityX360).
#ifndef UCL_KINECT_CAMERA_PICTURE_H_
#define UCL_KINECT_CAMERA_PICTURE_H_

#include <array>
#include <chrono>
#include <cstdint>
#include <vector>

#include "kinect/picture.h"

namespace ucl {
namespace kinect {

// The phone sends some 20 a second, with gaps. The last one stays this long, then the figure is back.
constexpr std::chrono::seconds kPictureLifetime{10};

// Which pixels of a picture `from` wide make up a pixel of one `to` wide, in 256ths.
struct ScaleStep {
  uint16_t first, second, share;
};
inline std::vector<ScaleStep> ScaleSteps(int from, int to) {
  std::vector<ScaleStep> steps(to);
  for (int n = 0; n < to; ++n) {
    const float at = std::clamp((n + 0.5f) * from / to - 0.5f, 0.0f, float(from - 1));
    const int first = int(at);
    steps[n] = {uint16_t(first), uint16_t(std::min(first + 1, from - 1)),
                uint16_t(std::lround((at - first) * 256))};
  }
  return steps;
}

// rgb: 3 bytes a pixel. out: the same with kWidth x kHeight pixels.
inline void ScalePicture(const uint8_t* rgb, int width, int height, std::vector<uint8_t>& out) {
  out.resize(kPixels * 3);
  const auto columns = ScaleSteps(width, kWidth), rows = ScaleSteps(height, kHeight);
  uint8_t* to = out.data();
  for (const ScaleStep& row : rows) {
    const uint8_t* upper = rgb + size_t(row.first) * width * 3;
    const uint8_t* lower = rgb + size_t(row.second) * width * 3;
    for (const ScaleStep& column : columns) {
      const uint32_t right = column.share, below = row.share;
      for (int channel = 0; channel < 3; ++channel) {
        const size_t a = size_t(column.first) * 3 + channel, b = size_t(column.second) * 3 + channel;
        const uint32_t top = upper[a] * (256 - right) + upper[b] * right;
        const uint32_t bottom = lower[a] * (256 - right) + lower[b] * right;
        *to++ = uint8_t((top * (256 - below) + bottom * below + 0x8000) >> 16);
      }
    }
  }
}

// From what ScalePicture gives. out: kMosaicBytes, rows of G R, then B G.
inline void MosaicPicture(const std::vector<uint8_t>& scaled, uint8_t* out) {
  const uint8_t* from = scaled.data();
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x, from += 3) {
      *out++ = from[(x & 1) == (y & 1) ? 1 : (y & 1 ? 2 : 0)];
    }
  }
}

// Likewise. out: kUyvyBytes, full-range BT.601
inline void UyvyPicture(const std::vector<uint8_t>& scaled, uint8_t* out) {
  const auto level = [](float value) { return uint8_t(std::clamp(value + 0.5f, 0.0f, 255.0f)); };
  const uint8_t* from = scaled.data();
  for (size_t n = 0; n < kPixels; n += 2, from += 6) {
    const float r = (from[0] + from[3]) / 2.0f, g = (from[1] + from[4]) / 2.0f,
                b = (from[2] + from[5]) / 2.0f;
    *out++ = level(128 - 0.168736f * r - 0.331264f * g + 0.5f * b);
    *out++ = level(0.299f * from[0] + 0.587f * from[1] + 0.114f * from[2]);
    *out++ = level(128 + 0.5f * r - 0.418688f * g - 0.081312f * b);
    *out++ = level(0.299f * from[3] + 0.587f * from[4] + 0.114f * from[5]);
  }
}

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_CAMERA_PICTURE_H_
