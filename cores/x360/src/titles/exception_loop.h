// Finds a game loop that runs inside the title's exception filter: the start-up code installs the
// filter and stores to address 0 on purpose,
//
//   lis  r9,hi ; addi r3,r9,lo      ; the filter
//   bl   SetUnhandledExceptionFilter
//   li   r10,1
//   stw  r10,0(0)
//
// and the filter the system then calls is the game (Dance Central 3). Xenia hands no access violation
// to a title, so the store has to become a call of the filter. The code is found by its shape. What
// only looks like it is left alone: the filter must be a constant and must not read its argument,
// which would be the exception.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360),
// include/xbox360ps5/exception_loop_entry.hpp, MIT, Copyright (c) 2026 Xbox360PS5 contributors.
#ifndef UCL_TITLES_EXCEPTION_LOOP_H_
#define UCL_TITLES_EXCEPTION_LOOP_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ucl {
namespace titles {

// An executable as it is loaded, big endian.
struct GuestCode {
  const uint8_t* bytes = nullptr;
  size_t size = 0;
  uint32_t base = 0;

  bool Has(uint32_t address) const {
    return address >= base && uint64_t(address - base) + 4 <= size;
  }
  uint32_t Word(uint32_t address) const {
    const uint8_t* p = bytes + (address - base);
    return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 |
           p[3];
  }
};

struct ExceptionLoop {
  uint32_t store = 0;   // the store to address 0
  uint32_t filter = 0;  // what the exception would have run
  uint32_t call = 0;    // the instruction that calls it: bl filter
};

namespace ppc {

enum : uint32_t {
  kAddi = 14,
  kLis = 15,
  kLwz = 32,
  kStw = 36,
  kStwu = 37,
  kStd = 62,
  kBlr = 0x4E800020,
  kMflrR12 = 0x7D8802A6,
};

inline uint32_t Op(uint32_t word) { return word >> 26; }
inline uint32_t D(uint32_t word) { return word >> 21 & 31; }
inline uint32_t A(uint32_t word) { return word >> 16 & 31; }
inline uint32_t B(uint32_t word) { return word >> 11 & 31; }
inline uint32_t Low(uint32_t word) { return word & 0xFFFF; }

inline bool IsBranch(uint32_t word) {
  const uint32_t op = Op(word), extended = word >> 1 & 0x3FF;
  return op == 16 || op == 17 || op == 18 ||
         (op == 19 && (extended == 16 || extended == 528 || extended == 50));
}
// or rA,rS,rS
inline bool IsMove(uint32_t word) {
  return Op(word) == 31 && (word >> 1 & 0x3FF) == 444 && !(word & 1) &&
         D(word) == B(word);
}
// The D field names a register that is read: stw, stwu, stb, stbu, sth, sthu, the float stores, std.
inline bool IsStore(uint32_t word) {
  const uint32_t op = Op(word);
  return (op >= 36 && op <= 39) || op == 44 || op == 45 ||
         (op >= 52 && op <= 55) || op == kStd;
}
inline bool IsLis(uint32_t word) { return Op(word) == kLis && A(word) == 0; }

}  // namespace ppc

// lis rA,hi ; mr rX,r3 ; lwz r3,lo(rA) ; stw rX,lo(rA) ; blr
inline bool IsSetUnhandledExceptionFilter(const GuestCode& code, uint32_t at) {
  using namespace ppc;
  if (!code.Has(at) || !code.Has(at + 16)) {
    return false;
  }
  const uint32_t lis = code.Word(at), move = code.Word(at + 4),
                 load = code.Word(at + 8), store = code.Word(at + 12);
  const uint32_t a = D(lis), x = A(move);
  return IsLis(lis) && a != 0 && a != 3 && IsMove(move) && D(move) == 3 &&
         x != 0 && x != 3 && x != a && Op(load) == kLwz && D(load) == 3 &&
         A(load) == a && Op(store) == kStw && D(store) == x && A(store) == a &&
         Low(store) == Low(load) && code.Word(at + 16) == kBlr;
}

// r3 at the call, when "lis rB,hi" and "addi r3,rB,lo" set it shortly before. 0: it is something else.
inline uint32_t ConstantArgument(const GuestCode& code, uint32_t call) {
  using namespace ppc;
  uint32_t low = 0, b = 0;
  for (uint32_t back = 1; back <= 16; ++back) {
    const uint32_t at = call - back * 4;
    if (!code.Has(at)) {
      return 0;
    }
    const uint32_t word = code.Word(at);
    if (IsBranch(word)) {
      return 0;
    }
    if (!b) {
      if (Op(word) == kAddi && D(word) == 3 && A(word) != 0 && A(word) != 3) {
        low = uint32_t(int32_t(int16_t(Low(word))));
        b = A(word);
      } else if ((Op(word) == 31 && A(word) == 3) ||
                 (!IsStore(word) && D(word) == 3)) {
        return 0;
      }
    } else if (IsLis(word) && D(word) == b) {
      return (Low(word) << 16) + low;
    } else if ((Op(word) == 31 && A(word) == b) ||
               (!IsStore(word) && D(word) == b)) {
      return 0;
    }
  }
  return 0;
}

// Whether the function sets r3 before anything could read it. Only a prologue may come before that.
inline bool IgnoresArgument(const GuestCode& code, uint32_t function) {
  using namespace ppc;
  for (uint32_t n = 0; n < 12; ++n) {
    const uint32_t at = function + n * 4;
    if (!code.Has(at)) {
      return false;
    }
    const uint32_t word = code.Word(at), op = Op(word);
    if (D(word) == 3 && ((op == kLwz && A(word) != 3) || IsLis(word) ||
                         (op == kAddi && A(word) != 3))) {
      return true;
    }
    const bool saves = (op == kStw || op == kStwu || op == kStd) &&
                       A(word) == 1 && D(word) != 3;
    const bool frame = op == kAddi && A(word) == 1 && D(word) != 3;
    if (word != kMflrR12 && !saves && !frame &&
        !(IsLis(word) && D(word) != 3)) {
      return false;
    }
  }
  return false;
}

inline std::vector<ExceptionLoop> FindExceptionLoops(const GuestCode& code) {
  using namespace ppc;
  std::vector<ExceptionLoop> loops;
  std::vector<uint32_t> set_filter;
  const size_t words = code.size / 4;
  for (size_t n = 0; n < words; ++n) {
    const uint32_t at = code.base + uint32_t(n * 4);
    if (IsSetUnhandledExceptionFilter(code, at)) {
      set_filter.push_back(at);
    }
  }
  if (set_filter.empty()) {
    return loops;
  }
  const auto branch_to = [](uint32_t at, uint32_t word) {
    return at + uint32_t(int32_t(word << 6) >> 6 & ~3);
  };
  for (size_t n = 0; n < words; ++n) {
    const uint32_t at = code.base + uint32_t(n * 4);
    const uint32_t word = code.Word(at);
    if (Op(word) != 18 || (word & 3) != 1 ||
        std::find(set_filter.begin(), set_filter.end(), branch_to(at, word)) ==
            set_filter.end()) {
      continue;
    }
    ExceptionLoop loop;
    uint32_t one = 0;  // li rN,1 as an instruction
    for (uint32_t k = 1; k <= 6 && code.Has(at + k * 4); ++k) {
      const uint32_t next = code.Word(at + k * 4);
      if (IsBranch(next)) {
        break;
      }
      if (Op(next) == kAddi && A(next) == 0 && Low(next) == 1) {
        one = next;
      } else if (one && next == (kStw << 26 | D(one) << 21)) {
        loop.store = at + k * 4;
        break;
      }
    }
    if (!loop.store) {
      continue;
    }
    loop.filter = ConstantArgument(code, at);
    const int64_t distance = int64_t(loop.filter) - int64_t(loop.store);
    if (!loop.filter || (loop.filter & 3) || distance < -0x2000000 ||
        distance >= 0x2000000 || !IgnoresArgument(code, loop.filter)) {
      continue;
    }
    loop.call = 0x48000001u | (uint32_t(distance) & 0x03FFFFFCu);
    loops.push_back(loop);
  }
  return loops;
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_EXCEPTION_LOOP_H_
