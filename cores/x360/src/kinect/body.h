// The phone's pose made into a body a Kinect title can use.
//
// The phone estimates the pose from one picture. It gets directions right and sizes and depths
// wrong: arms come out at about 60 % of their length, and an arm that points at the camera can come
// out pointing away from it. Titles measure in metres (Dragon Ball Z wants a hand 0.4 m from its
// shoulder), so each new pose is scaled to an adult's size, its arms are rebuilt, and it is eased
// in over the time since the one before: the phone sends 15 to 20 a second, titles read 30.
//
// The numbers were measured on motion recordings and real titles in TrinityX360; see pose.h for the
// source and the licence.
#ifndef UCL_KINECT_BODY_H_
#define UCL_KINECT_BODY_H_

#include "kinect/pose.h"

namespace ucl {
namespace kinect {

// An adult of about 1.75 m: hips to shoulders; upper arm, forearm, hand.
constexpr float kTorso = 0.52f;
constexpr float kAdultArm[3] = {0.30f, 0.26f, 0.08f};
// A bone may be this much shorter than an adult's.
constexpr float kShortestBone = 0.9f;
constexpr float kSmallestScale = 0.8f, kLargestScale = 2.0f;

// The angle at the elbow in degrees, 180 for a straight arm.
inline float ElbowAngle(const Joint& shoulder, const Joint& elbow,
                        const Joint& wrist) {
  const float ax = shoulder.x - elbow.x, ay = shoulder.y - elbow.y,
              az = shoulder.z - elbow.z;
  const float bx = wrist.x - elbow.x, by = wrist.y - elbow.y,
              bz = wrist.z - elbow.z;
  const float lengths = std::hypot(ax, ay, az) * std::hypot(bx, by, bz);
  if (lengths < 1e-8f) {
    return 180;
  }
  return std::acos(std::clamp((ax * bx + ay * by + az * bz) / lengths, -1.0f,
                              1.0f)) *
         57.29578f;
}

// The body's sizes and its distance, averaged over a phone session.
class BodySize {
 public:
  void Observe(const Frame& pose) {
    if (pose.session != session_) {
      *this = {};
      session_ = pose.session;
    }
    if (Seen(pose.joints[kHipCentre]) && Seen(pose.joints[kShoulderCentre])) {
      Average(torso_, Distance(pose.joints[kHipCentre],
                               pose.joints[kShoulderCentre]));
    }
    for (int side = 0; side < 2; ++side) {
      for (int bone = 0; bone < 3; ++bone) {
        const Joint& from = pose.joints[kArms[side][bone]];
        const Joint& to = pose.joints[kArms[side][bone + 1]];
        if (Seen(from) && Seen(to)) {
          Average(bones_[side][bone], Distance(from, to));
        }
      }
    }
    ObserveDepth(pose.joints[kHipCentre].z);
  }

  // How often the hips' depth jumped so far.
  uint32_t jumps() const { return jumps_; }

  Frame Apply(const Frame& pose) const {
    Frame out = pose;
    if (!pose.tracked || !(torso_ > 0)) {
      return out;
    }
    const float scale =
        std::clamp(kTorso / torso_, kSmallestScale, kLargestScale);
    const Joint hip = pose.joints[kHipCentre];
    for (Joint& joint : out.joints) {
      joint.x = hip.x + (joint.x - hip.x) * scale;
      joint.y = hip.y + (joint.y - hip.y) * scale;
      joint.z = hip.z + (joint.z - hip.z) * scale - hip_z_;
    }
    // 1 unless the scale met a limit.
    const float size = torso_ * scale / kTorso;
    for (int side = 0; side < 2; ++side) {
      RebuildArm(out, side, scale, size);
      TakeHandToShoulder(out, kArms[side], size);
    }
    return out;
  }

 private:
  // About a second at 30 poses a second.
  static void Average(float& value, float sample) {
    if (sample > 0.05f && sample < 2.0f) {
      value = value > 0 ? value + 0.08f * (sample - value) : sample;
    }
  }

  // The phone guesses the distance in its first second and can be off by a metre. The average over
  // five seconds becomes the body's place in front of the sensor, so a lasting offset goes and
  // steps still show. A step that comes back is a move, so the average waits two seconds for it.
  // A jump no body can make is the phone's "Recenter", taken at once.
  void ObserveDepth(float z) {
    const bool jump = has_hip_z_ && std::fabs(z - last_hip_z_) > 0.4f;
    const bool away = has_hip_z_ && std::fabs(z - hip_z_) > 0.15f;
    jumps_ += jump;
    away_poses_ = away && !jump ? away_poses_ + 1 : 0;
    if (!has_hip_z_ || jump) {
      hip_z_ = z;
    } else if (!away || away_poses_ > 60) {
      hip_z_ += (z - hip_z_) / 150.0f;
    }
    has_hip_z_ = true;
    last_hip_z_ = z;
  }

  // From the shoulder outwards: each bone keeps its direction and gets its averaged length, at
  // least that of a small adult.
  void RebuildArm(Frame& out, int side, float scale, float size) const {
    const size_t* arm = kArms[side];
    Joint from_in = out.joints[arm[0]];
    for (int bone = 0; bone < 3; ++bone) {
      const Joint& from = out.joints[arm[bone]];
      Joint& to = out.joints[arm[bone + 1]];
      const Joint to_in = to;
      const float dx = to_in.x - from_in.x, dy = to_in.y - from_in.y;
      float dz = to_in.z - from_in.z;
      const float flat = std::hypot(dx, dy);
      const float measured = bones_[side][bone] > 0
                                 ? bones_[side][bone] * scale
                                 : std::hypot(flat, dz);
      // A bone seen at nearly its full length has no room to point at the camera.
      const float room =
          flat < measured ? std::sqrt(measured * measured - flat * flat) : 0.0f;
      dz = std::clamp(dz, -room, room);
      const float length = std::hypot(flat, dz);
      if (length > 1e-4f) {
        const float wanted =
            std::max(measured, kShortestBone * kAdultArm[bone] * size);
        to.x = from.x + dx / length * wanted;
        to.y = from.y + dy / length * wanted;
        to.z = from.z + dz / length * wanted;
      }
      from_in = to_in;
    }
  }

  // The phone sees how far a forearm points at it, not whether towards or away. With the hand by its
  // shoulder in the picture, the elbow bent and raised ("hands on the shoulders"), the hand is on
  // the shoulder rather than in front of it. With the elbow down it is a hand held at the screen.
  static void TakeHandToShoulder(Frame& out, const size_t (&arm)[4],
                                 float size) {
    const Joint& shoulder = out.joints[arm[0]];
    const Joint& elbow = out.joints[arm[1]];
    Joint& wrist = out.joints[arm[2]];
    Joint& hand = out.joints[arm[3]];
    if (std::hypot(hand.x - shoulder.x, hand.y - shoulder.y) >= 0.12f * size ||
        ElbowAngle(shoulder, elbow, wrist) >= 125.0f ||
        shoulder.y - elbow.y > 0.08f * size) {
      return;
    }
    Joint wrist_back = wrist, hand_back = hand;
    wrist_back.z = 2 * elbow.z - wrist.z;
    hand_back.z = wrist_back.z - (hand.z - wrist.z);
    if (Distance(hand_back, shoulder) < Distance(hand, shoulder)) {
      wrist = wrist_back;
      hand = hand_back;
    }
  }

  uint32_t session_ = 0;
  float torso_ = 0;
  float bones_[2][3] = {};
  float hip_z_ = 0, last_hip_z_ = 0;
  bool has_hip_z_ = false;
  int away_poses_ = 0;
  uint32_t jumps_ = 0;
};

// A forearm cannot turn from pointing at the camera to pointing away from it without passing the
// plane of the picture. A jump through it keeps the old side for six poses, then turns over four.
class ForearmSides {
 public:
  void Apply(Frame& pose) {
    for (int side = 0; side < 2; ++side) {
      Side& state = sides_[side];
      const Joint& elbow = pose.joints[kArms[side][1]];
      Joint& wrist = pose.joints[kArms[side][2]];
      Joint& hand = pose.joints[kArms[side][3]];
      const float length = Distance(elbow, wrist);
      if (!Seen(elbow) || !Seen(wrist) || length < 1e-4f) {
        state = {};
        continue;
      }
      const float share = (wrist.z - elbow.z) / length;
      if (state.set && share * state.last < 0 && std::fabs(share) > 0.3f &&
          std::fabs(state.last) > 0.3f) {
        state.turn = 1 - state.turn;  // what the title sees stays where it was
        state.hold = state.turn > 0.5f ? 6 : 0;
      }
      state.set = true;
      state.last = share;
      if (state.hold > 0) {
        --state.hold;
      } else {
        state.turn = std::max(0.0f, state.turn - 0.25f);
      }
      if (state.turn > 0) {
        const float mirror = 1 - 2 * state.turn;
        const float wrist_z = wrist.z;
        wrist.z = elbow.z + mirror * (wrist_z - elbow.z);
        hand.z = wrist.z + mirror * (hand.z - wrist_z);
      }
    }
  }

 private:
  struct Side {
    bool set = false;
    float last = 0;
    // 0: as given, 1: mirrored to its old side
    float turn = 0;
    int hold = 0;
  };
  Side sides_[2];
};

// An arm cannot point backwards at the height of its shoulder: it is put in front.
class ArmsInFront {
 public:
  void Apply(Frame& pose) {
    for (int side = 0; side < 2; ++side) {
      const Joint& shoulder = pose.joints[kArms[side][0]];
      const Joint& hand = pose.joints[kArms[side][3]];
      const float behind = shoulder.z - hand.z;
      const float flat = std::hypot(hand.x - shoulder.x, hand.y - shoulder.y);
      // Once turned it stays so for longer, or it would jump back on its way out.
      const bool turn = shoulder.confidence > 0 && hand.confidence > 0 &&
                        (turned_[side] ? behind > 0.05f && flat < 0.30f
                                       : behind > 0.15f && flat < 0.20f);
      turned_[side] = turn;
      for (int n = 1; turn && n < 4; ++n) {
        Joint& joint = pose.joints[kArms[side][n]];
        joint.z = 2 * shoulder.z - joint.z;
      }
    }
  }

 private:
  bool turned_[2] = {};
};

// Moves from pose to pose over the time the last one took to come, about 60 ms.
class Easing {
 public:
  void Arrive(const Frame& pose, Clock::time_point at, bool at_once) {
    using std::chrono::duration_cast;
    using std::chrono::milliseconds;
    const auto gap = duration_cast<milliseconds>(at - arrived_);
    if (at_once || !active_ || pose.session != target_.session ||
        gap.count() < 0 || gap > kPoseLifetime ||
        Distance(pose.joints[kHipCentre], target_.joints[kHipCentre]) > 0.6f) {
      start_ = target_ = pose;
      ramp_ = milliseconds(0);
    } else {
      const Frame before = target_;
      start_ = At(at);
      ramp_ = std::clamp(gap, milliseconds(33), milliseconds(250));
      target_ = pose;
      LimitSpeed(before);
    }
    active_ = true;
    arrived_ = at;
  }

  Frame At(Clock::time_point now) const {
    Frame out = target_;
    if (!ramp_.count()) {
      return out;
    }
    const float done = std::clamp(
        std::chrono::duration<float, std::milli>(now - arrived_).count() /
            float(ramp_.count()),
        0.0f, 1.0f);
    for (size_t n = 0; n < out.joints.size(); ++n) {
      const Joint& from = start_.joints[n];
      Joint& to = out.joints[n];
      if (from.confidence > 0 && to.confidence > 0) {
        to = {std::lerp(from.x, to.x, done), std::lerp(from.y, to.y, done),
              std::lerp(from.z, to.z, done),
              std::lerp(from.confidence, to.confidence, done)};
      }
    }
    return out;
  }

 private:
  // The position of an arm the phone does not see is a guess, and guesses jump.
  void LimitSpeed(const Frame& before) {
    for (size_t n = 0; n < target_.joints.size(); ++n) {
      const Joint& from = before.joints[n];
      Joint& to = target_.joints[n];
      if (!(from.confidence > 0) || !(to.confidence > 0)) {
        continue;
      }
      const bool arm = (n >= 5 && n <= 7) || (n >= 9 && n <= 11);
      const float reach =
          (arm && !Seen(to) ? 3.0f : 7.0f) * float(ramp_.count()) / 1000.0f;
      const float distance = Distance(from, to);
      if (distance > reach) {
        const float share = reach / distance;
        to.x = from.x + (to.x - from.x) * share;
        to.y = from.y + (to.y - from.y) * share;
        to.z = from.z + (to.z - from.z) * share;
      }
    }
  }

  bool active_ = false;
  Clock::time_point arrived_{};
  std::chrono::milliseconds ramp_{0};
  Frame start_, target_;
};

// All of it. Update takes the phone's latest pose, new or not, and gives the body at `now`.
class Body {
 public:
  Frame Update(const Frame& pose, Clock::time_point now) {
    if (!pose.tracked) {
      return pose;
    }
    if (pose.session != session_ || pose.sequence != sequence_) {
      const uint32_t jumps = size_.jumps();
      const bool new_session = pose.session != session_;
      if (new_session) {
        sides_ = {};
        front_ = {};
      }
      session_ = pose.session;
      sequence_ = pose.sequence;
      size_.Observe(pose);
      Frame body = size_.Apply(pose);
      sides_.Apply(body);
      front_.Apply(body);
      easing_.Arrive(body, pose.received, new_session || size_.jumps() != jumps);
    }
    return easing_.At(now);
  }

 private:
  uint32_t session_ = 0, sequence_ = 0;
  BodySize size_;
  ForearmSides sides_;
  ArmsInFront front_;
  Easing easing_;
};

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_BODY_H_
