// A way out of the pause of a title that has lost its player, when the phone does not find them again:
// with both sticks pressed the last body comes back, or a standing one.
//
// See pose.h for the source and the licence.
#ifndef UCL_KINECT_STAND_IN_H_
#define UCL_KINECT_STAND_IN_H_

#include "kinect/pose.h"

namespace ucl {
namespace kinect {

inline Frame StandingBody() {
  static constexpr float kJoints[20][3] = {
      {0, 0, 0},        {0, .24f, 0},     {0, .48f, 0},     {0, .66f, .04f},    // the middle
      {.19f, .48f, 0},  {.22f, .2f, 0},   {.23f, -.06f, 0}, {.23f, -.145f, 0},  // the arms
      {-.19f, .48f, 0}, {-.22f, .2f, 0},  {-.23f, -.06f, 0}, {-.23f, -.145f, 0},
      {.1f, 0, 0},      {.11f, -.45f, 0}, {.11f, -.88f, 0}, {.11f, -.93f, .1f},  // the legs
      {-.1f, 0, 0},     {-.11f, -.45f, 0}, {-.11f, -.88f, 0}, {-.11f, -.93f, .1f},
  };
  Frame frame;
  for (size_t n = 0; n < frame.joints.size(); ++n) {
    frame.joints[n] = {kJoints[n][0], kJoints[n][1], kJoints[n][2], 1};
  }
  frame.session = 1;
  return frame;
}

class StandIn {
 public:
  // `body` is what the phone sees, `pressed` whether both sticks are. Gives the body for the title.
  Frame Apply(Frame body, bool pressed, Clock::time_point now) {
    if (!pressed) {
      pressed_ = used_ = false;
    } else if (!pressed_) {
      pressed_ = true;
      pressed_since_ = now;
    }
    if (body.tracked) {
      // It goes on as the one the title knows, also when the phone has started its camera again.
      if (active_) {
        from_session_ = body.session;
        to_session_ = last_.session;
      }
      if (body.session == from_session_) {
        body.session = to_session_;
      }
      active_ = false;
      seen_ = now;
      return last_ = body;
    }
    if (active_ && (!pressed || now - active_since_ >= std::chrono::seconds(10))) {
      active_ = false;
      used_ = pressed;
    }
    if (!active_ && pressed && !used_ && Lost(now) &&
        now - pressed_since_ >= std::chrono::milliseconds(500)) {
      active_ = true;
      active_since_ = now;
    }
    if (!active_) {
      return body;
    }
    body = last_;
    body.tracked = body.stand_in = true;
    body.received = now;
    return body;
  }

  // For three seconds or never seen.
  bool Lost(Clock::time_point now) const {
    return !active_ && now - seen_ > std::chrono::seconds(3);
  }

 private:
  Frame last_ = StandingBody();
  // used_: they have to be let go first.
  bool pressed_ = false, active_ = false, used_ = false;
  uint32_t from_session_ = 0, to_session_ = 0;
  Clock::time_point pressed_since_{}, active_since_{}, seen_{};
};

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_STAND_IN_H_
