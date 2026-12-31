// What may be typed for a title: with some of the flags it gives to XamShowKeyboardUI it takes only
// certain characters, and often has no others in its font (The Sims 3).
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its fix 114b:
// xenia/ui/controller_keyboard.h, BSD-3-Clause like Xenia.
#ifndef UCL_TITLES_KEYBOARD_H_
#define UCL_TITLES_KEYBOARD_H_

#include <cstdint>
#include <string_view>

namespace ucl {
namespace titles {

enum : uint32_t {
  kKeyboardEmail = 0x2,
  kKeyboardGamertag = 0x4,
  kKeyboardPhone = 0x8,
  kKeyboardIpAddress = 0x10,
  kKeyboardNumeric = 0x20,
  kKeyboardAlphabet = 0x40,
  kKeyboardPassword = 0x80,
  kKeyboardSubscription = 0x100,
};

// With several flags, what any of them allows.
inline bool KeyboardAllows(uint32_t flags, uint32_t character) {
  if (!(flags & (kKeyboardEmail | kKeyboardGamertag | kKeyboardPhone | kKeyboardIpAddress |
                 kKeyboardNumeric | kKeyboardAlphabet | kKeyboardSubscription))) {
    return true;
  }
  if (character < ' ' || character > '~') {
    return false;
  }
  const char c = char(character);
  const bool digit = c >= '0' && c <= '9';
  const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  const auto in = [c](std::string_view set) { return set.find(c) != set.npos; };
  return ((flags & kKeyboardEmail) && (letter || digit || in("@.-_+"))) ||
         ((flags & kKeyboardGamertag) && (letter || digit || c == ' ')) ||
         ((flags & kKeyboardPhone) && (digit || in("+-()*# "))) ||
         ((flags & kKeyboardIpAddress) && (digit || c == '.')) ||
         ((flags & kKeyboardNumeric) && digit) ||
         ((flags & kKeyboardAlphabet) && (letter || c == ' ')) ||
         ((flags & kKeyboardSubscription) && (letter || digit || c == '-'));
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_KEYBOARD_H_
