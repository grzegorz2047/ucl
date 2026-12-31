// The controllers UCL reads, given to Xenia as an input driver.
//
// The translation of buttons to keystrokes follows Xenia's src/xenia/hid/sdl/sdl_input_driver.cc
// (BSD-3-Clause, <https://github.com/xenia-canary/xenia-canary>).

#include <array>
#include <cstdint>
#include <memory>

#include "input/tuning.h"
#include "ucl_embed.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/hid/input_driver.h"
#include "xenia/ui/virtual_key.h"

// Where Xenia has them.
namespace xe {
namespace hid {
DECLARE_double(left_stick_deadzone_percentage);
DECLARE_double(right_stick_deadzone_percentage);
}  // namespace hid
}  // namespace xe

DEFINE_double(right_stick_anti_deadzone_percentage, 0.0,
              "Where the right stick starts for the title, to skip the title's own dead zone. "
              "Allowed range [0.0-0.5]. UCL's controllers only, as are the next three.",
              "HID");
DEFINE_double(right_stick_curve, 1.0,
              "Above 1.0, small movements of the right stick are finer, such as 1.3 or 1.6.", "HID");
DEFINE_bool(hair_triggers, false, "A fifth of the way presses a trigger fully.", "HID");
DEFINE_bool(swap_shoulders_and_triggers, false, "Swap LB with LT and RB with RT.", "HID");

namespace ucl {
namespace embed {
namespace {

using namespace xe;
using namespace xe::hid;
using ui::VirtualKey;

constexpr uint32_t kUsers = 4;
constexpr uint32_t kAnyUser = 0xFF;
constexpr uint64_t kRepeatDelayMs = 400;
constexpr uint64_t kRepeatRateMs = 100;

// The bit in Keys() is the index. The order is that in which simultaneous changes are reported.
constexpr std::array<VirtualKey, 34> kKeys = {
    VirtualKey::kXInputPadDpadUp,          VirtualKey::kXInputPadDpadDown,
    VirtualKey::kXInputPadDpadLeft,        VirtualKey::kXInputPadDpadRight,
    VirtualKey::kXInputPadStart,           VirtualKey::kXInputPadBack,
    VirtualKey::kXInputPadLThumbPress,     VirtualKey::kXInputPadRThumbPress,
    VirtualKey::kXInputPadLShoulder,       VirtualKey::kXInputPadRShoulder,
    VirtualKey::kXInputPadGuide,           VirtualKey::kNone,
    VirtualKey::kXInputPadA,               VirtualKey::kXInputPadB,
    VirtualKey::kXInputPadX,               VirtualKey::kXInputPadY,
    // the analog controls as keys
    VirtualKey::kXInputPadLTrigger,        VirtualKey::kXInputPadRTrigger,
    VirtualKey::kXInputPadLThumbUp,        VirtualKey::kXInputPadLThumbDown,
    VirtualKey::kXInputPadLThumbRight,     VirtualKey::kXInputPadLThumbLeft,
    VirtualKey::kXInputPadLThumbUpLeft,    VirtualKey::kXInputPadLThumbUpRight,
    VirtualKey::kXInputPadLThumbDownRight, VirtualKey::kXInputPadLThumbDownLeft,
    VirtualKey::kXInputPadRThumbUp,        VirtualKey::kXInputPadRThumbDown,
    VirtualKey::kXInputPadRThumbRight,     VirtualKey::kXInputPadRThumbLeft,
    VirtualKey::kXInputPadRThumbUpLeft,    VirtualKey::kXInputPadRThumbUpRight,
    VirtualKey::kXInputPadRThumbDownRight, VirtualKey::kXInputPadRThumbDownLeft,
};
constexpr uint32_t kTriggerKeys = 16;
constexpr uint32_t kLeftStickKeys = 18;
constexpr uint32_t kRightStickKeys = 26;

// One of the eight directions of a stick, from the bit of its "up".
uint64_t StickKey(int16_t x, int16_t y, int32_t dead_zone, uint32_t first) {
  const bool up = y > dead_zone, down = y < -dead_zone;
  const bool right = x > dead_zone, left = x < -dead_zone;
  uint32_t key;
  if (up) {
    key = left ? 4 : right ? 5 : 0;
  } else if (down) {
    key = right ? 6 : left ? 7 : 1;
  } else if (right) {
    key = 2;
  } else if (left) {
    key = 3;
  } else {
    return 0;
  }
  return uint64_t(1) << (first + key);
}

uint64_t Keys(const UclPad& pad) {
  uint64_t keys = pad.buttons;
  if (pad.left_trigger > X_INPUT_GAMEPAD_TRIGGER_THRESHOLD) {
    keys |= uint64_t(1) << kTriggerKeys;
  }
  if (pad.right_trigger > X_INPUT_GAMEPAD_TRIGGER_THRESHOLD) {
    keys |= uint64_t(1) << (kTriggerKeys + 1);
  }
  return keys |
         StickKey(pad.lx, pad.ly, X_INPUT_GAMEPAD_LEFT_THUMB_DEADZONE, kLeftStickKeys) |
         StickKey(pad.rx, pad.ry, X_INPUT_GAMEPAD_RIGHT_THUMB_DEADZONE, kRightStickKeys);
}

void Fill(const UclPad& pad, X_INPUT_GAMEPAD* out) {
  out->buttons = pad.buttons;
  out->left_trigger = pad.left_trigger;
  out->right_trigger = pad.right_trigger;
  out->thumb_lx = pad.lx;
  out->thumb_ly = pad.ly;
  out->thumb_rx = pad.rx;
  out->thumb_ry = pad.ry;
}

bool Same(const UclPad& a, const UclPad& b) {
  return a.connected == b.connected && a.buttons == b.buttons &&
         a.left_trigger == b.left_trigger && a.right_trigger == b.right_trigger &&
         a.lx == b.lx && a.ly == b.ly && a.rx == b.rx && a.ry == b.ry;
}

class UclInputDriver final : public InputDriver {
 public:
  UclInputDriver(ui::Window* window, size_t window_z_order)
      : InputDriver(window, window_z_order) {}

  X_STATUS Setup() override {
    return host ? X_STATUS_SUCCESS : X_STATUS_UNSUCCESSFUL;
  }

  X_RESULT GetCapabilities(uint32_t user, uint32_t flags,
                           X_INPUT_CAPABILITIES* out) override {
    UclPad pad;
    if (!Read(user, &pad)) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    // Every control is there, at its full range.
    UclPad all = {1, 0xF3FF, 0xFF, 0xFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF};
    out->type = XINPUT_DEVTYPE_GAMEPAD;
    out->sub_type = XINPUT_DEVSUBTYPE_GAMEPAD;
    out->flags = 0;
    Fill(all, &out->gamepad);
    out->vibration.left_motor_speed = 0xFFFF;
    out->vibration.right_motor_speed = 0xFFFF;
    return X_ERROR_SUCCESS;
  }

  X_RESULT GetState(uint32_t user, X_INPUT_STATE* out) override {
    UclPad pad;
    if (!Read(user, &pad)) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    User& state = users_[user];
    if (!Same(pad, state.last)) {
      state.last = pad;
      ++state.packet;
    }
    out->packet_number = state.packet;
    Fill(pad, &out->gamepad);
    return X_ERROR_SUCCESS;
  }

  X_RESULT SetState(uint32_t user, X_INPUT_VIBRATION* vibration) override {
    UclPad pad;
    if (!Read(user, &pad)) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    host->rumble(host->user, user, vibration->left_motor_speed,
                 vibration->right_motor_speed);
    return X_ERROR_SUCCESS;
  }

  X_RESULT GetKeystroke(uint32_t user, uint32_t flags,
                        X_INPUT_KEYSTROKE* out) override {
    if (user != kAnyUser) {
      return KeystrokeOf(user, out);
    }
    for (uint32_t i = 0; i < kUsers; ++i) {
      if (KeystrokeOf(i, out) == X_ERROR_SUCCESS) {
        return X_ERROR_SUCCESS;
      }
    }
    return X_ERROR_EMPTY;
  }

  InputType GetInputType() const override { return InputType::Controller; }

 private:
  struct User {
    UclPad last = {};
    uint32_t packet = 0;
    // what keystrokes have told of
    uint64_t keys = 0;
    // the last key that went down, until it or another goes up
    int32_t held = -1;
    uint64_t next_repeat_ms = 0;
  };

  static bool Read(uint32_t user, UclPad* out) {
    if (user >= kUsers) {
      return false;
    }
    *out = {};
    host->pad(host->user, user, out);
    input::Tuning tuning;
    tuning.left.dead_zone = xe::hid::cvars::left_stick_deadzone_percentage;
    tuning.right = {xe::hid::cvars::right_stick_deadzone_percentage, ::cvars::right_stick_curve,
                    ::cvars::right_stick_anti_deadzone_percentage};
    tuning.hair_triggers = ::cvars::hair_triggers;
    tuning.swap_shoulders = ::cvars::swap_shoulders_and_triggers;
    input::Tune(tuning, out);
    return out->connected != 0;
  }

  X_RESULT KeystrokeOf(uint32_t user, X_INPUT_KEYSTROKE* out) {
    UclPad pad;
    if (!Read(user, &pad)) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    User& state = users_[user];
    auto report = [&](uint32_t key, uint16_t key_flags) {
      out->virtual_key = uint16_t(kKeys[key]);
      out->unicode = 0;
      out->flags = key_flags;
      out->user_index = uint8_t(user);
      out->hid_code = 0;
      return X_ERROR_SUCCESS;
    };
    const uint64_t now = Clock::QueryGuestUptimeMillis();
    const uint64_t keys = Keys(pad);
    // Releases first: a stick leaves one direction before it enters the next.
    for (uint32_t key = 0; key < kKeys.size(); ++key) {
      const uint64_t bit = uint64_t(1) << key;
      if (kKeys[key] != VirtualKey::kNone && (state.keys & ~keys & bit)) {
        state.keys &= ~bit;
        state.held = -1;
        return report(key, X_INPUT_KEYSTROKE_KEYUP);
      }
    }
    for (uint32_t key = 0; key < kKeys.size(); ++key) {
      const uint64_t bit = uint64_t(1) << key;
      if (kKeys[key] != VirtualKey::kNone && (keys & ~state.keys & bit)) {
        state.keys |= bit;
        state.held = int32_t(key);
        state.next_repeat_ms = now + kRepeatDelayMs;
        return report(key, X_INPUT_KEYSTROKE_KEYDOWN);
      }
    }
    if (state.held >= 0 && now >= state.next_repeat_ms) {
      state.next_repeat_ms = now + kRepeatRateMs;
      return report(uint32_t(state.held),
                    X_INPUT_KEYSTROKE_KEYDOWN | X_INPUT_KEYSTROKE_REPEAT);
    }
    return X_ERROR_EMPTY;
  }

  std::array<User, kUsers> users_;
};

}  // namespace

std::unique_ptr<InputDriver> CreateInputDriver(ui::Window* window,
                                               size_t window_z_order) {
  return std::make_unique<UclInputDriver>(window, window_z_order);
}

}  // namespace embed
}  // namespace ucl
