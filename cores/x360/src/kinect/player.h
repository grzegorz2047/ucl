// The one player of the virtual Kinect: which profile the body belongs to, and the answers to a
// title that recognizes its players itself.
//
// See pose.h for the source and the licence.
#ifndef UCL_KINECT_PLAYER_H_
#define UCL_KINECT_PLAYER_H_

#include <algorithm>
#include <mutex>
#include <vector>

#include "kinect/pose.h"
#include "kinect/skeleton.h"

namespace ucl {
namespace kinect {

// The player's place among the faces the console knows.
constexpr uint32_t kPlayerEnrollment = 0;

// What NuiIdentityIdentify answers.
constexpr uint32_t kPending = 0x8000000A;
constexpr uint32_t kInvalidArgument = 0x80070057;
constexpr uint32_t kBodyNotTracked = 0x83010008;

class Player {
 public:
  // For each frame the title gets. signed_in: a bit for each profile slot.
  Identity Deliver(const Frame& pose, uint32_t tracking_id, uint32_t signed_in,
                   Clock::time_point now) {
    std::lock_guard lock(mutex_);
    delivered_ = now;
    session_ = pose.session;
    tracking_id_ = tracking_id;
    if (!tracking_id) {
      return {};
    }
    return Known(signed_in);
  }

  // Who the player is while the title is getting frames with their body.
  Identity Now(const Frame& pose, uint32_t signed_in, Clock::time_point now) {
    std::lock_guard lock(mutex_);
    if (now - delivered_ > kPoseLifetime || !pose.tracked ||
        pose.session != session_ || !tracking_id_) {
      return {};
    }
    return Known(signed_in);
  }

  // Who they are, seen just now or not.
  Identity Profile(uint32_t signed_in) {
    std::lock_guard lock(mutex_);
    return Known(signed_in);
  }

  uint32_t tracking_id() {
    std::lock_guard lock(mutex_);
    return tracking_id_;
  }

  // A title that recognizes its players asks for each body it does not know. Its script expects the
  // answer some frames later, on the thread that reads the frames.
  struct Request {
    uint32_t tracking_id = 0, callback = 0, context = 0;
    int frames_left = 15;
  };

  uint32_t Identify(uint32_t tracking_id, bool valid_flags, uint32_t callback,
                    uint32_t context) {
    std::lock_guard lock(mutex_);
    if (!valid_flags) {
      return kInvalidArgument;
    }
    if (!tracking_id || tracking_id != tracking_id_) {
      return kBodyNotTracked;
    }
    if (!callback) {
      return kInvalidArgument;
    }
    asked_ = true;
    for (const Request& request : requests_) {
      if (request.tracking_id == tracking_id && request.callback == callback &&
          request.context == context) {
        return kPending;
      }
    }
    if (requests_.size() >= 4) {
      requests_.erase(requests_.begin());
    }
    requests_.push_back({tracking_id, callback, context});
    return kPending;
  }

  // For each frame the title gets: the requests to answer now.
  std::vector<Request> TakeDue() {
    std::lock_guard lock(mutex_);
    std::vector<Request> due, waiting;
    for (Request& request : requests_) {
      (--request.frames_left > 0 ? waiting : due).push_back(request);
    }
    requests_ = waiting;
    return due;
  }

  void SetIdentified(uint32_t tracking_id) {
    std::lock_guard lock(mutex_);
    identified_ = tracking_id;
    has_player_ = true;
  }

  // Whether such a title's frames should say "ask who this is" about a body: until it was answered.
  // Titles differ. One asks for every new body, one only at its start, one never. So a title that
  // never asked gets the player after 20 s, and a body that comes back after its player was known
  // gets them after 1.5 s unless the title is asking.
  bool Unidentified(uint32_t tracking_id, Clock::time_point now) {
    std::lock_guard lock(mutex_);
    if (!tracking_id || tracking_id == identified_) {
      return false;
    }
    if (tracking_id != watched_) {
      watched_ = tracking_id;
      watched_since_ = now;
    }
    const auto waited = now - watched_since_;
    const bool asking =
        std::any_of(requests_.begin(), requests_.end(),
                    [tracking_id](const Request& request) {
                      return request.tracking_id == tracking_id;
                    });
    if (has_player_ ? asking || waited < std::chrono::milliseconds(1500)
                    : asked_ || waited < std::chrono::seconds(20)) {
      return true;
    }
    identified_ = tracking_id;
    has_player_ = true;
    return false;
  }

 private:
  // The slot they had, while its profile is signed in; else the first one.
  Identity Known(uint32_t signed_in) {
    if (user_ >= 4 || !(signed_in & (1u << user_))) {
      for (user_ = 0; user_ < 4 && !(signed_in & (1u << user_));) {
        ++user_;
      }
    }
    return user_ < 4 ? Identity{kPlayerEnrollment, user_} : Identity{};
  }

  std::mutex mutex_;
  Clock::time_point delivered_{};
  uint32_t session_ = 0, tracking_id_ = 0;
  uint32_t user_ = kNoUser;

  std::vector<Request> requests_;
  bool asked_ = false, has_player_ = false;
  uint32_t identified_ = 0, watched_ = 0;
  Clock::time_point watched_since_{};
};

// The messages to the callback of NuiIdentityIdentify: a picture was looked at, then the result.
// newer: IdentityFunctions::newer
constexpr size_t kIdentityMessageBytes = 0x1C;
inline void WriteIdentityMessage(uint8_t* message, bool complete, bool newer,
                                 uint32_t tracking_id, Identity identity) {
  std::memset(message, 0, kIdentityMessageBytes);
  Store32(message, complete);
  Store32(message + (newer ? 8 : 4), tracking_id);
  if (complete) {
    uint8_t* result = message + (newer ? 0x10 : 8);
    Store32(result + 4, identity.enrollment);
    Store32(result + 8, identity.user < 4);
  }
}

// How far a hand reaches from its shoulder, in the sensor's space, and where that points on the
// screen.
struct Hand {
  Point direction;
  float reach = 0;
  float cursor_x = 0, cursor_y = 1.125f;  // off the screen
};
// side: 0 left, 1 right
inline Hand ReachOf(const Frame& pose, int side) {
  const Joint& shoulder = pose.joints[kArms[side][0]];
  const Joint& wrist = pose.joints[kArms[side][2]];
  const Joint& hand = pose.joints[kArms[side][3]];
  const Joint& hip = pose.joints[kHipCentre];
  if (!pose.tracked || !Seen(shoulder) || !Seen(wrist) || !Seen(hand) ||
      !Seen(hip) || hand.y <= hip.y + 0.10f) {
    return {};
  }
  const Point reach{shoulder.x - hand.x, hand.y - shoulder.y,
                    shoulder.z - hand.z};
  const float length = std::hypot(reach.x, reach.y, reach.z);
  if (!(length > 0) || length > 1.5f) {
    return {};
  }
  return {{reach.x / length, reach.y / length, reach.z / length},
          length,
          std::clamp((hip.x - hand.x) / 0.8f, -1.5f, 1.5f),
          std::clamp((shoulder.y - hand.y) / 0.6f, -1.5f, 1.5f)};
}

// An arm that hangs by the body: Dragon Ball Z takes it for a reach down.
inline bool Resting(const Frame& pose, int side) {
  const Joint& shoulder = pose.joints[kArms[side][0]];
  const Joint& hand = pose.joints[kArms[side][3]];
  const Joint& hip = pose.joints[side ? kRightHip : kLeftHip];
  const float height = shoulder.y - hip.y;
  return pose.tracked && height > 0.05f &&
         hand.y - hip.y <= 0.10f * height &&
         std::fabs(hand.x - shoulder.x) <= 0.30f * height &&
         hand.z - shoulder.z <= 0.35f * height;
}

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_PLAYER_H_
