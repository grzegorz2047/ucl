// What XexLoadImageHeaders hands back. The console copies the headers of an image into the title's
// buffer and turns security_offset, an offset in the file, into the address of the security info in
// that buffer. The library that mounts a title's cache drive reads the media ID through it, and
// crashed on the offset (Tekken Tag Tournament 2).
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its patch 230 to
// Xenia (xex_load_headers.h), BSD-3-Clause.
#ifndef UCL_TITLES_IMAGE_HEADERS_H_
#define UCL_TITLES_IMAGE_HEADERS_H_

#include <cstdint>

namespace ucl {
namespace titles {

// `headers` is the title's buffer at `address`, of which `bytes` hold headers. Without the whole
// security info up to the media ID in them the field stays as it is, and the answer is false.
inline bool RelocateSecurityInfo(uint8_t* headers, uint32_t address,
                                 uint64_t bytes) {
  constexpr uint32_t kFixedHeader = 0x18;
  constexpr uint32_t kThroughMediaId = 0x150;
  if (bytes < kFixedHeader) {
    return false;
  }
  uint8_t* field = headers + 0x10;
  const uint32_t offset = uint32_t(field[0]) << 24 | uint32_t(field[1]) << 16 |
                          uint32_t(field[2]) << 8 | field[3];
  const uint64_t info = uint64_t(address) + offset;
  if (offset < kFixedHeader || uint64_t(offset) + kThroughMediaId > bytes ||
      info + kThroughMediaId > 0x100000000ull) {
    return false;
  }
  field[0] = uint8_t(info >> 24);
  field[1] = uint8_t(info >> 16);
  field[2] = uint8_t(info >> 8);
  field[3] = uint8_t(info);
  return true;
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_IMAGE_HEADERS_H_
