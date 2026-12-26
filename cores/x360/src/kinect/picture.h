// The pictures of the virtual sensor, drawn from the pose: 640x480 depth, and a figure of the player
// for the colour camera.
//
// See pose.h for the source and the licence.
#ifndef UCL_KINECT_PICTURE_H_
#define UCL_KINECT_PICTURE_H_

#include <vector>

#include "kinect/pose.h"

namespace ucl {
namespace kinect {

constexpr int kWidth = 640, kHeight = 480;
constexpr size_t kPixels = size_t(kWidth) * kHeight;
// Depth as 16-bit words, or packed as the sensor sends it: 11 bits each.
constexpr size_t kDepthBytes = kPixels * 2, kPackedDepthBytes = kPixels * 11 / 8;
// Colour as the sensor's 8-bit mosaic, or as 16-bit UYVY.
constexpr size_t kMosaicBytes = kPixels, kUyvyBytes = kPixels * 2;
// The sensor's value for a pixel without depth.
constexpr uint16_t kNoDepth = 2047;

struct PicturePoint {
  float x = 0, y = 0, z = 1;
  bool visible = false;
};

// Calls put(x, y, along, off) for the pixels within `radius` of the line from a to b: `along` is 0 at
// a and 1 at b, `off` the distance from the line, squared, as a share of the radius squared.
template <typename Put>
void DrawLimb(const PicturePoint& a, const PicturePoint& b, float radius,
              float centre, Put put) {
  if (!a.visible || !b.visible) {
    return;
  }
  const auto pixel = [](float value, int last) {
    return int(std::clamp(value, 0.0f, float(last)));
  };
  const int x0 = pixel(std::floor(std::min(a.x, b.x) - radius), kWidth - 1);
  const int x1 = pixel(std::ceil(std::max(a.x, b.x) + radius), kWidth - 1);
  const int y0 = pixel(std::floor(std::min(a.y, b.y) - radius), kHeight - 1);
  const int y1 = pixel(std::ceil(std::max(a.y, b.y) + radius), kHeight - 1);
  const float dx = b.x - a.x, dy = b.y - a.y, length = dx * dx + dy * dy;
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      const float px = x + centre - a.x, py = y + centre - a.y;
      const float along =
          length > 0 ? std::clamp((px * dx + py * dy) / length, 0.0f, 1.0f) : 0;
      const float ex = px - along * dx, ey = py - along * dy;
      const float off = (ex * ex + ey * ey) / (radius * radius);
      if (off <= 1) {
        put(x, y, along, off);
      }
    }
  }
}

inline uint16_t RawDepth(float metres) {
  return uint16_t(std::clamp(std::lround(metres * 250), 1l, 2046l));
}

inline void DrawDepth(const Frame& pose, std::vector<uint16_t>& depth) {
  constexpr float kFocal = 525;
  depth.assign(kPixels, kNoDepth);
  if (!pose.tracked) {
    return;
  }
  std::array<PicturePoint, 20> points;
  for (size_t n = 0; n < points.size(); ++n) {
    const Point at = SensorSpace(pose.joints[n]);
    points[n] = {kWidth / 2 - kFocal * at.x / at.z,
                 kHeight / 2 - kFocal * at.y / at.z, at.z,
                 pose.joints[n].confidence >= 0.4f};
  }
  const auto limb = [&](size_t from, size_t to, float radius) {
    const PicturePoint &a = points[from], &b = points[to];
    DrawLimb(a, b, kFocal * radius / ((a.z + b.z) / 2), 0,
             [&](int x, int y, float along, float off) {
               const float z =
                   std::lerp(a.z, b.z, along) - radius * std::sqrt(1 - off);
               uint16_t& at = depth[size_t(y) * kWidth + x];
               at = std::min(at, RawDepth(z));
             });
  };
  limb(kHipCentre, kShoulderCentre, 0.19f);
  limb(kArms[0][0], kArms[1][0], 0.12f);
  limb(kHipCentre, kLeftHip, 0.12f);
  limb(kHipCentre, kRightHip, 0.12f);
  limb(kShoulderCentre, kHead, 0.065f);
  limb(kHead, kHead, 0.105f);
  for (const auto& arm : kArms) {
    limb(kShoulderCentre, arm[0], 0.045f);
    for (int n = 0; n < 3; ++n) {
      limb(arm[n], arm[n + 1], 0.045f);
    }
  }
  for (size_t hip : {kLeftHip, kRightHip}) {
    for (size_t n = hip; n < hip + 3; ++n) {
      limb(n, n + 1, 0.075f);
    }
  }
}

// out: kPackedDepthBytes
inline void PackDepth(const std::vector<uint16_t>& depth, uint8_t* out) {
  uint32_t bits = 0;
  int count = 0;
  for (uint16_t value : depth) {
    bits = (bits << 11) | value;
    for (count += 11; count >= 8;) {
      count -= 8;
      *out++ = uint8_t(bits >> count);
    }
  }
}

// out: kDepthBytes, big-endian. A pixel without depth is 0 here.
inline void WordDepth(const std::vector<uint16_t>& depth, uint8_t* out) {
  for (uint16_t value : depth) {
    const uint16_t word = value == kNoDepth ? 0 : value;
    *out++ = uint8_t(word >> 8);
    *out++ = uint8_t(word);
  }
}

// The colour picture before its format: one of these for each pixel.
enum Shade : uint8_t { kBackground, kTorsoShade, kLeftShade, kRightShade };
constexpr uint8_t kShades[4][3] = {
    {38, 42, 50}, {205, 210, 216}, {96, 190, 232}, {238, 160, 82}};

inline void DrawFigure(const Frame& pose, std::vector<uint8_t>& figure) {
  // The library's own scale between the skeleton and the picture, so the figure is where the title
  // expects its player.
  constexpr float kFocal = 2 * 285.63f;
  figure.assign(kPixels, kBackground);
  if (!pose.tracked) {
    return;
  }
  std::array<PicturePoint, 20> points;
  for (size_t n = 0; n < points.size(); ++n) {
    const Point at = SensorSpace(pose.joints[n]);
    points[n] = {kWidth / 2 + kFocal * at.x / at.z,
                 kHeight / 2 - kFocal * at.y / at.z, at.z,
                 pose.joints[n].confidence >= 0.4f};
  }
  const auto limb = [&](size_t from, size_t to, float radius, Shade shade) {
    const PicturePoint &a = points[from], &b = points[to];
    DrawLimb(a, b, kFocal * radius / ((a.z + b.z) / 2), 0.5f,
             [&](int x, int y, float, float) {
               figure[size_t(y) * kWidth + x] = shade;
             });
  };
  // The side nearer the sensor last.
  const int nearer = points[kArms[0][0]].z < points[kArms[1][0]].z ? 0 : 1;
  for (int side : {1 - nearer, nearer}) {
    const Shade shade = side ? kRightShade : kLeftShade;
    const size_t hip = side ? kRightHip : kLeftHip;
    limb(hip, hip + 1, 0.085f, shade);
    limb(hip + 1, hip + 2, 0.075f, shade);
    limb(hip + 2, hip + 3, 0.06f, shade);
    limb(kHipCentre, hip, 0.09f, kTorsoShade);
  }
  limb(kHipCentre, kSpine, 0.15f, kTorsoShade);
  limb(kSpine, kShoulderCentre, 0.16f, kTorsoShade);
  limb(kArms[0][0], kArms[1][0], 0.08f, kTorsoShade);
  limb(kShoulderCentre, kHead, 0.06f, kTorsoShade);
  limb(kHead, kHead, 0.11f, kTorsoShade);
  for (int side : {1 - nearer, nearer}) {
    const Shade shade = side ? kRightShade : kLeftShade;
    limb(kArms[side][0], kArms[side][1], 0.065f, shade);
    limb(kArms[side][1], kArms[side][2], 0.055f, shade);
    limb(kArms[side][2], kArms[side][3], 0.06f, shade);
  }
}

// out: kMosaicBytes. Rows of G R, then B G.
inline void MosaicFigure(const std::vector<uint8_t>& figure, uint8_t* out) {
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      const int channel = (x & 1) == (y & 1) ? 1 : (y & 1 ? 2 : 0);
      *out++ = kShades[figure[size_t(y) * kWidth + x]][channel];
    }
  }
}

// out: kUyvyBytes, full-range BT.601
inline void UyvyFigure(const std::vector<uint8_t>& figure, uint8_t* out) {
  uint8_t yuv[4][3];
  for (int n = 0; n < 4; ++n) {
    const float r = kShades[n][0], g = kShades[n][1], b = kShades[n][2];
    yuv[n][0] = uint8_t(0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
    yuv[n][1] = uint8_t(128.5f - 0.168736f * r - 0.331264f * g + 0.5f * b);
    yuv[n][2] = uint8_t(128.5f + 0.5f * r - 0.418688f * g - 0.081312f * b);
  }
  for (size_t n = 0; n < kPixels; n += 2) {
    const uint8_t *left = yuv[figure[n]], *right = yuv[figure[n + 1]];
    *out++ = left[1];
    *out++ = left[0];
    *out++ = left[2];
    *out++ = right[0];
  }
}

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_PICTURE_H_
