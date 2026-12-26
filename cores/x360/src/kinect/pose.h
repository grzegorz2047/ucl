// The body the phone camera sees, as the virtual Kinect uses it.
//
// Everything in this folder but camera.cc is plain C++ without Xenia, tested by
// ../../test/kinect_test.cc. Ported from TrinityX360 v1.0.10, include/xbox360ps5
// (https://github.com/grzegorz2047/TrinityX360, MIT, (c) 2026 Xbox360PS5 contributors).
#ifndef UCL_KINECT_POSE_H_
#define UCL_KINECT_POSE_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ucl {
namespace kinect {

using Clock = std::chrono::steady_clock;

// Metres from the middle of the hips: +x to the right of the phone's picture, +y up, +z towards the
// camera.
struct Joint {
  float x = 0, y = 0, z = 0, confidence = 0;
};

// The order of the Xbox 360's skeleton.
enum JointIndex : size_t {
  kHipCentre = 0,
  kSpine = 1,
  kShoulderCentre = 2,
  kHead = 3,
  kLeftHip = 12,
  kRightHip = 16,
};
// Shoulder, elbow, wrist, hand; [left, right].
constexpr size_t kArms[2][4] = {{4, 5, 6, 7}, {8, 9, 10, 11}};

struct Frame {
  std::array<Joint, 20> joints{};
  uint32_t sequence = 0;
  // Another one each time the phone starts its camera.
  uint32_t session = 0;
  bool tracked = false;
  // Not what the phone sees now, see stand_in.h.
  bool stand_in = false;
  Clock::time_point received{};
};

// A body older than this is gone.
constexpr std::chrono::milliseconds kPoseLifetime{500};

inline bool Seen(const Joint& joint) { return joint.confidence >= 0.5f; }

inline float Distance(const Joint& a, const Joint& b) {
  return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

// Where the body stands in front of the virtual sensor. The pose is relative to the hips, so the
// body does not walk around.
constexpr float kSensorHeight = 0.8f, kHipHeight = 0.9f, kBodyDistance = 2.5f;

struct Point {
  float x = 0, y = 0, z = 0;
};

// The sensor's space: metres, +x to its left (the right side of a player who faces it), +y up, +z
// away from it.
inline Point SensorSpace(const Joint& joint) {
  return {-joint.x, joint.y + kHipHeight - kSensorHeight,
          std::clamp(kBodyDistance - joint.z, 0.8f, 4.0f)};
}

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_POSE_H_
