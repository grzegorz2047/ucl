// How the player wants the sticks and triggers of a title to answer.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its fix 208:
// include/xbox360ps5/stick_tuning.hpp, MIT, Copyright (c) 2026 Xbox360PS5 contributors.
#ifndef UCL_INPUT_TUNING_H_
#define UCL_INPUT_TUNING_H_

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ucl {
namespace input {

struct Stick {
  double dead_zone = 0;       // of the way out, from which on it counts, starting at 0
  double curve = 1;           // above 1: finer in the middle, as fast at the edge
  double anti_dead_zone = 0;  // where it starts instead, past the dead zone of the title itself
};

struct Tuning {
  Stick left, right;
  bool hair_triggers = false;   // a fifth of the way is all of it
  bool swap_shoulders = false;  // the upper with the lower
};

inline int16_t Axis(double value) {
  return int16_t(std::lround(std::clamp(value, -1.0, 1.0) * (value < 0 ? 32768 : 32767)));
}

inline void Tune(const Stick& stick, int16_t* x, int16_t* y) {
  // At least this with an anti dead zone, or a stick at rest a step off its middle would turn.
  constexpr double kRest = 0.04;
  const double anti = std::clamp(stick.anti_dead_zone, 0.0, 0.5);
  const double dead = std::max(std::clamp(stick.dead_zone, 0.0, 0.9), anti > 0 ? kRest : 0.0);
  const double curve = std::clamp(stick.curve, 0.25, 4.0);
  if (dead == 0 && curve == 1) {
    return;
  }
  const double across = *x / (*x < 0 ? 32768.0 : 32767.0), up = *y / (*y < 0 ? 32768.0 : 32767.0);
  const double out = std::sqrt(across * across + up * up);
  if (out <= dead || out < 1e-6) {
    *x = *y = 0;
    return;
  }
  // Beyond 1 in the corners, where each axis stops on its own.
  double length = (out - dead) / (1 - dead);
  if (length < 1) {
    length = std::pow(length, curve);
  }
  length = anti + length * (1 - anti);
  *x = Axis(across / out * length);
  *y = Axis(up / out * length);
}

inline uint8_t HairTrigger(uint8_t value) {
  constexpr int kRest = 12, kAll = 51;
  return uint8_t(std::clamp((value - kRest) * 255 / (kAll - kRest), 0, 255));
}

// `Pad` is UclPad.
template <typename Pad>
void Tune(const Tuning& tuning, Pad* pad) {
  constexpr uint16_t kLeft = 0x100, kRight = 0x200;
  constexpr uint8_t kPressed = 30;
  Tune(tuning.left, &pad->lx, &pad->ly);
  Tune(tuning.right, &pad->rx, &pad->ry);
  if (tuning.hair_triggers) {
    pad->left_trigger = HairTrigger(pad->left_trigger);
    pad->right_trigger = HairTrigger(pad->right_trigger);
  }
  if (tuning.swap_shoulders) {
    const uint16_t buttons = pad->buttons;
    pad->buttons = uint16_t((buttons & ~(kLeft | kRight)) | (pad->left_trigger > kPressed ? kLeft : 0) |
                            (pad->right_trigger > kPressed ? kRight : 0));
    pad->left_trigger = buttons & kLeft ? 255 : 0;
    pad->right_trigger = buttons & kRight ? 255 : 0;
  }
}

}  // namespace input
}  // namespace ucl

#endif  // UCL_INPUT_TUNING_H_
