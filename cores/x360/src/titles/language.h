// The console language for what Windows speaks. A title without that language takes another by itself.
//
// After TrinityX360 v1.0.10 (MIT, https://github.com/grzegorz2047/TrinityX360), its fix 132.
#ifndef UCL_TITLES_LANGUAGE_H_
#define UCL_TITLES_LANGUAGE_H_

#include <cstdint>

namespace ucl {
namespace titles {

// language: a Windows LANGID. Returns the number of Xenia's XLanguage.
constexpr uint32_t ConsoleLanguage(uint16_t language) {
  switch (language & 0x3FF) {
    case 0x04:  // Chinese: traditional in Taiwan, Hong Kong and Macao, else simplified
      return language == 0x0404 || language == 0x0C04 || language == 0x1404 || language == 0x7C04 ? 8
                                                                                                  : 17;
    case 0x07:
      return 3;  // German
    case 0x0A:
      return 5;  // Spanish
    case 0x0C:
      return 4;  // French
    case 0x10:
      return 6;  // Italian
    case 0x11:
      return 2;  // Japanese
    case 0x12:
      return 7;  // Korean
    case 0x13:
      return 16;  // Dutch
    case 0x14:
      return 15;  // Norwegian
    case 0x15:
      return 11;  // Polish
    case 0x16:
      return 9;  // Portuguese
    case 0x19:
      return 12;  // Russian
    case 0x1D:
      return 13;  // Swedish
    case 0x1F:
      return 14;  // Turkish
    default:
      return 1;  // English
  }
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_LANGUAGE_H_
