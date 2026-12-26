// The body as a title's Kinect library gives it: NUI_SKELETON_FRAME, big-endian.
//
// See pose.h for the source and the licence.
#ifndef UCL_KINECT_SKELETON_H_
#define UCL_KINECT_SKELETON_H_

#include <bit>
#include <cstring>

#include "kinect/pose.h"

namespace ucl {
namespace kinect {

constexpr size_t kSkeletonFrameBytes = 0xAB0;
constexpr uint32_t kNoEnrollment = 0xFFFFFFFF;
constexpr uint32_t kNoUser = 0xFE;

inline void Store32(uint8_t* at, uint32_t value) {
  at[0] = uint8_t(value >> 24);
  at[1] = uint8_t(value >> 16);
  at[2] = uint8_t(value >> 8);
  at[3] = uint8_t(value);
}
inline void StoreFloat(uint8_t* at, float value) {
  Store32(at, std::bit_cast<uint32_t>(value));
}
inline void StoreVector(uint8_t* at, float x, float y, float z, float w) {
  StoreFloat(at, x);
  StoreFloat(at + 4, y);
  StoreFloat(at + 8, z);
  StoreFloat(at + 12, w);
}

// Who the body in a frame is.
struct Identity {
  uint32_t enrollment = kNoEnrollment;
  uint32_t user = kNoUser;
};

// tracking_id names the body for as long as it is followed; 0: nobody is there.
inline void WriteSkeletonFrame(uint8_t* frame, const Frame& pose,
                               uint32_t frame_number, uint64_t milliseconds,
                               uint32_t tracking_id, Identity identity) {
  constexpr size_t kBodies = 0x30, kBodyBytes = 0x1C0;
  std::memset(frame, 0, kSkeletonFrameBytes);
  Store32(frame, uint32_t(milliseconds >> 32));
  Store32(frame + 4, uint32_t(milliseconds));
  Store32(frame + 8, frame_number);
  // The floor and gravity as a level sensor sees them.
  StoreVector(frame + 0x10, 0, 1, 0, kSensorHeight);
  StoreVector(frame + 0x20, 0, 1, 0, 0);
  for (size_t n = 0; n < 6; ++n) {
    uint8_t* body = frame + kBodies + n * kBodyBytes;
    Store32(body + 8, kNoEnrollment);
    Store32(body + 12, kNoUser);
  }
  if (!pose.tracked || !tracking_id) {
    return;
  }
  uint8_t* body = frame + kBodies;
  Store32(body, 2);  // tracked
  Store32(body + 4, tracking_id);
  if (identity.enrollment < 8 && identity.user < 4) {
    Store32(body + 8, identity.enrollment);
    Store32(body + 12, identity.user);
  }
  const Point centre = SensorSpace(pose.joints[kSpine]);
  StoreVector(body + 0x10, centre.x, centre.y, centre.z, 1);
  for (size_t n = 0; n < pose.joints.size(); ++n) {
    const Joint& joint = pose.joints[n];
    if (joint.confidence > 0) {
      const Point at = SensorSpace(joint);
      StoreVector(body + 0x20 + n * 16, at.x, at.y, at.z, 1);
      Store32(body + 0x160 + n * 4, Seen(joint) ? 2 : 1);  // tracked, inferred
    }
  }
}

// Names the body. One that is gone for up to two seconds comes back under its old name, or the title
// would ask again who it is.
class TrackingId {
 public:
  uint32_t Update(const Frame& pose, Clock::time_point now) {
    if (pose.tracked) {
      const bool same = id_ && pose.session == session_ &&
                        (tracked_ || pose.stand_in ||
                         now - lost_at_ <= std::chrono::seconds(2));
      if (!same && !++id_) {
        id_ = 1;
      }
      session_ = pose.session;
    } else if (tracked_) {
      lost_at_ = now;
    }
    tracked_ = pose.tracked;
    return tracked_ ? id_ : 0;
  }

 private:
  uint32_t id_ = 0, session_ = 0;
  bool tracked_ = false;
  Clock::time_point lost_at_{};
};

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_SKELETON_H_
