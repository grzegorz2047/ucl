// Finds what the virtual Kinect needs in a title's executable by the shape of its code.
//
// A title carries its Kinect library with it, so the functions are at other addresses in each one.
// Registers differ between builds as well: only instructions and constants are compared, and
// anything found more than once counts as not found.
//
// See pose.h for the source and the licence.
#ifndef UCL_KINECT_CODE_H_
#define UCL_KINECT_CODE_H_

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ucl {
namespace kinect {

// The executable as it is in memory.
struct Code {
  const uint8_t* data = nullptr;
  size_t size = 0;
  uint32_t base = 0;

  bool Has(uint32_t address, size_t bytes = 4) const {
    return data && address >= base && uint64_t(address - base) + bytes <= size;
  }
  uint32_t Word(uint32_t address) const {
    const uint8_t* p = data + (address - base);
    return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 |
           p[3];
  }
  uint8_t Byte(uint32_t address) const { return data[address - base]; }
};

// PowerPC instructions, by field.
constexpr uint32_t kMflrR12 = 0x7D8802A6;  // starts every function that calls
constexpr uint32_t kBlr = 0x4E800020;
struct Instruction {
  uint32_t word;
  unsigned op() const { return word >> 26; }
  unsigned d() const { return (word >> 21) & 31; }
  unsigned a() const { return (word >> 16) & 31; }
  unsigned b() const { return (word >> 11) & 31; }
  unsigned extended() const { return (word >> 1) & 0x3FF; }
  uint32_t low() const { return word & 0xFFFF; }
  int32_t immediate() const { return int16_t(word & 0xFFFF); }
};

// The target of a relative "b" (link: "bl") at `at`, or 0.
inline uint32_t BranchTarget(uint32_t at, uint32_t word, bool link) {
  if (word >> 26 != 18 || (word & 3) != (link ? 1u : 0u)) {
    return 0;
  }
  const int32_t offset = int32_t(word << 6) >> 6;
  return at + uint32_t(offset & ~3);
}

// Whether an instruction reads a general register. One that is not known counts as reading it.
inline bool Reads(uint32_t word, unsigned reg) {
  const Instruction i{word};
  switch (i.op()) {
    case 14: case 15:  // addi, addis: register 0 is the constant 0
      return i.a() && i.a() == reg;
    case 7: case 8: case 10: case 11: case 12: case 13:
      return i.a() == reg;
    case 24: case 25: case 26: case 27: case 28: case 29:  // ori to andis.
    case 21:                                               // rlwinm
      return i.d() == reg;
    case 20:  // rlwimi
      return i.d() == reg || i.a() == reg;
    case 23:  // rlwnm
      return i.d() == reg || i.b() == reg;
    case 30:  // 64-bit rotates
      return i.d() == reg || (((word >> 4) & 1) && i.b() == reg);
    case 32: case 33: case 34: case 35: case 40: case 41: case 42: case 43:
    case 48: case 49: case 50: case 51: case 58:  // loads
      return i.a() == reg;
    case 36: case 37: case 38: case 39: case 44: case 45: case 52: case 53:
    case 54: case 55: case 62:  // stores
      return i.d() == reg || i.a() == reg;
    case 16: case 17: case 18: case 19:  // branches, sc
      return false;
    case 31:
      switch (i.extended()) {
        case 28: case 60: case 124: case 284: case 316: case 412: case 444:
        case 476: case 24: case 536: case 792: case 27: case 539: case 794:
          return i.d() == reg || i.b() == reg;  // logic and shifts
        case 824: case 26: case 58: case 922: case 954: case 986:
        case 467: case 144:
          return i.d() == reg;
        case 339: case 371: case 19: case 83:  // from special registers
          return false;
        case 151: case 183: case 215: case 247: case 407: case 439: case 149:
        case 181: case 662: case 918: case 150: case 214: case 663: case 695:
        case 727: case 759:  // stores
          return i.d() == reg || i.a() == reg || i.b() == reg;
        default:
          return i.a() == reg || i.b() == reg;
      }
    default:
      return true;
  }
}

// Whether an instruction sets a general register.
inline bool Writes(uint32_t word, unsigned reg) {
  const Instruction i{word};
  switch (i.op()) {
    case 7: case 8: case 12: case 13: case 14: case 15: case 32: case 34:
    case 40: case 42: case 58:
      return i.d() == reg;
    case 33: case 35: case 41: case 43:  // loads that also move the pointer
      return i.d() == reg || i.a() == reg;
    case 20: case 21: case 23: case 24: case 25: case 26: case 27: case 28:
    case 29: case 30:
      return i.a() == reg;
    case 31:
      switch (i.extended()) {
        case 28: case 60: case 124: case 284: case 316: case 412: case 444:
        case 476: case 24: case 536: case 792: case 27: case 539: case 794:
        case 824: case 26: case 58: case 922: case 954: case 986:
          return i.a() == reg;
        case 0: case 32: case 151: case 183: case 215: case 247: case 407:
        case 439: case 149: case 181: case 467: case 144:
          return false;
        default:
          return i.d() == reg;
      }
    default:
      return false;
  }
}

// Calls visit(address, instruction) for the function at `start`, to the start of the next one or for
// `bytes`.
template <typename Visit>
void VisitFunction(const Code& code, uint32_t start, uint32_t bytes,
                   Visit visit) {
  for (uint32_t at = start; at - start < bytes && code.Has(at); at += 4) {
    if (at != start && code.Word(at) == kMflrR12) {
      return;
    }
    visit(at, Instruction{code.Word(at)});
  }
}

// NuiSkeletonGetNextFrame(wait, frame): limits the wait to 8000 ms, turns it into 100 ns units,
// copies one frame of 0xAB0 bytes and can answer "device not connected".
inline std::vector<uint32_t> FindSkeletonGetNextFrame(const Code& code) {
  constexpr uint32_t kSpan = 0x280;
  std::vector<uint32_t> found;
  for (uint32_t start = code.base; code.Has(start); start += 4) {
    if (code.Word(start) != kMflrR12) {
      continue;
    }
    bool copy = false, limit = false, ticks = false, not_connected = false;
    VisitFunction(code, start, kSpan, [&](uint32_t, Instruction i) {
      copy |= i.word == 0x38A00AB0;  // li r5,0xAB0
      limit |= i.op() == 10 && i.a() == 3 && i.low() == 8000;
      ticks |= i.op() == 7 && i.immediate() == -10000;
      not_connected |= i.op() == 24 && i.low() == 0x048F;
    });
    if (copy && limit && ticks && not_connected) {
      found.push_back(start);
    }
  }
  return found;
}

// The identity callback a title gives the system when its Kinect library starts:
// callback(message, buffer). `ok`: its case for "the players changed" calls one function that
// ignores the buffer, so it can be called with none.
struct IdentityCallback {
  static constexpr uint32_t kPlayersChanged = 0x0002C00F;
  bool ok = false;
  const char* why = "";
};

namespace detail {

// The compiler's helper that saves registers: only stores to the stack.
inline bool SavesRegisters(const Code& code, uint32_t at) {
  for (int n = 0; n < 40 && code.Has(at); ++n, at += 4) {
    const Instruction i{code.Word(at)};
    if (i.word == kBlr) {
      return n > 0;
    }
    if ((i.op() != 62 && i.op() != 36 && i.op() != 54) || i.a() != 1) {
      return false;
    }
  }
  return false;
}

// Whether a function may read its second argument.
inline bool ReadsBuffer(const Code& code, uint32_t at) {
  for (int n = 0; n < 96 && code.Has(at); ++n, at += 4) {
    const uint32_t word = code.Word(at);
    if (const uint32_t target = BranchTarget(at, word, true)) {
      if (SavesRegisters(code, target)) {
        continue;
      }
      return false;  // the call replaces the register
    }
    if (word == kBlr || BranchTarget(at, word, false)) {
      return false;
    }
    if (Reads(word, 4)) {
      return true;
    }
    if (Writes(word, 4)) {
      return false;
    }
  }
  return true;
}

}  // namespace detail

inline IdentityCallback CheckIdentityCallback(const Code& code,
                                              uint32_t callback) {
  IdentityCallback result;
  const auto refuse = [&result](const char* why) {
    result.why = why;
    return result;
  };
  if ((callback & 3) || !code.Has(callback) ||
      code.Word(callback) != kMflrR12) {
    return refuse("not a function");
  }
  // Its switch: index = message + offset; if (index > max) skip;
  // jump to base + table[index] * 4.
  int step = 0;
  unsigned index_reg = 0, table_reg = 0, byte_reg = 0;
  uint32_t offset = 0, max = 0, table = 0, base = 0;
  uint32_t high[32] = {};
  bool has_high[32] = {};
  for (uint32_t at = callback + 4;
       at < callback + 48 * 4 && step < 7 && code.Has(at); at += 4) {
    const Instruction i{code.Word(at)};
    if (i.word == kBlr) {
      break;
    }
    if (i.op() == 15 && i.a() == 0) {  // lis
      high[i.d()] = i.word << 16;
      has_high[i.d()] = true;
      continue;
    }
    // lis and addi: an address
    const bool address =
        i.op() == 14 && i.d() && i.a() == i.d() && has_high[i.d()];
    if (step == 0 && i.op() == 15 && i.a() == 3) {
      index_reg = i.d();
      offset = i.word << 16;
      step = 1;
    } else if (step == 1 && i.op() == 14 && i.d() == index_reg &&
               i.a() == index_reg) {
      offset += uint32_t(i.immediate());
      step = 2;
    } else if (step == 2 && i.op() == 10 && i.a() == index_reg) {
      max = i.low();
      step = 3;
    } else if (step == 3 && address) {
      table_reg = i.d();
      table = high[i.d()] + uint32_t(i.immediate());
      step = 4;
    } else if (step == 4 && i.op() == 31 && i.extended() == 87 &&
               i.a() == table_reg && i.b() == index_reg) {  // lbzx
      byte_reg = i.d();
      step = 5;
    } else if (step == 5 && (i.word & 0xFC00FFFE) == 0x5400103A &&
               i.d() == byte_reg && i.a() == byte_reg) {  // slwi 2
      step = 6;
    } else if (step == 6 && address) {
      base = high[i.d()] + uint32_t(i.immediate());
      step = 7;
    }
    if (i.op() != 15) {
      for (unsigned reg = 0; reg < 32; ++reg) {
        has_high[reg] &= !Writes(i.word, reg);
      }
    }
  }
  const uint32_t index = IdentityCallback::kPlayersChanged + offset;
  if (step < 7 || index > max || !code.Has(table + index, 1)) {
    return refuse("no case for changed players");
  }
  // "bl refresh; b out"
  const uint32_t at = base + uint32_t(code.Byte(table + index)) * 4;
  if (!code.Has(at, 8) || !BranchTarget(at + 4, code.Word(at + 4), false)) {
    return refuse("its case is not a single call");
  }
  const uint32_t refresh = BranchTarget(at, code.Word(at), true);
  if (!code.Has(refresh) || code.Word(refresh) != kMflrR12) {
    return refuse("its case is not a single call");
  }
  if (detail::ReadsBuffer(code, refresh + 4)) {
    return refuse("its case reads the buffer");
  }
  result.ok = true;
  return result;
}

// Where Dragon Ball Z for Kinect reads how far its player's hands reach: "lis r11,X" before
// "lfs fN,0x2710(r30)". Its thresholds follow: "addi rB,r11,b", then "lfs fN,d(rB)" for the reach
// and for the direction, negative and positive.
struct HandReach {
  uint32_t site = 0;
  uint64_t r11 = 0;
  float reach = 0.4f, direction = 0.7071f;
};
inline HandReach FindHandReach(const Code& code) {
  HandReach found;
  for (uint32_t at = code.base; code.Has(at, 8); at += 4) {
    if ((code.Word(at) & 0xFFFF0000) == 0x3D600000 &&
        (code.Word(at + 4) & 0xFC1FFFFF) == 0xC01E2710) {
      if (found.site) {
        return {};
      }
      found.site = at;
      found.r11 = uint64_t(int64_t(int32_t(code.Word(at) << 16)));
    }
  }
  if (!found.site) {
    return found;
  }
  unsigned base_reg = 0;
  uint32_t base = 0;
  std::vector<float> values;
  for (uint32_t at = found.site + 8; at < found.site + 0x30 && code.Has(at);
       at += 4) {
    const Instruction i{code.Word(at)};
    if (!base_reg && at <= found.site + 12 && i.op() == 14 && i.a() == 11) {
      base_reg = i.d();
      base = uint32_t(found.r11) + uint32_t(i.immediate());
    } else if (base_reg && i.op() == 48 && i.a() == base_reg) {
      const uint32_t address = base + uint32_t(i.immediate());
      if (code.Has(address)) {
        values.push_back(std::bit_cast<float>(code.Word(address)));
      }
    }
  }
  float direction = 0;
  for (size_t n = 1; n < values.size(); ++n) {
    direction = values[n] > direction ? values[n] : direction;
  }
  if (values.size() > 1 && values[0] > 0.05f && values[0] < 2 &&
      direction > 0.1f && direction < 1) {
    found.reach = values[0];
    found.direction = direction;
  }
  return found;
}

// NuiIdentityIdentify and NuiIdentityGetEnrollmentInformation, in titles that recognize their
// player's face themselves. Two builds of the library differ in their messages.
struct IdentityFunctions {
  uint32_t identify = 0, enrollment = 0;
  bool newer = false;
};
inline IdentityFunctions FindIdentityFunctions(const Code& code) {
  IdentityFunctions found;
  int identifies = 0, enrollments = 0;
  for (uint32_t start = code.base; code.Has(start); start += 4) {
    if (code.Word(start) != kMflrR12) {
      continue;
    }
    bool not_connected = false, invalid = false, old_job = false,
         new_job = false, flags = false, queues = false;
    bool index = false, no_user = false, high = false, one = false,
         not_ready = false;
    VisitFunction(code, start, 0x200, [&](uint32_t at, Instruction i) {
      const bool ori = i.op() == 24, compare = i.op() == 10;
      not_connected |= ori && i.low() == 0x048F;
      invalid |= ori && i.low() == 0x0057;
      old_job |= i.op() == 7 && i.low() == 0x0150;
      new_job |= i.op() == 7 && i.low() == 0x0160;
      flags |= compare && i.a() == 4 && !i.low();
      flags |= (i.word & 0xFC00FFFF) == 0x540000C3;  // rlwinm. x,x,0,3,1
      queues |= i.word == 0x38600001 && code.Has(at + 4) &&  // li r3,1; bl
                BranchTarget(at + 4, code.Word(at + 4), true);
      index |= compare && i.a() == 3 && i.low() == 8;
      no_user |= i.op() == 14 && !i.a() && i.low() == 0x00FE;
      high |= i.op() == 15 && !i.a() && i.low() == 0x4000;
      one |= ori && i.low() == 1;
      not_ready |= ori && i.low() == 5;
    });
    if (not_connected && invalid && (old_job || new_job) && flags && queues) {
      ++identifies;
      found.identify = start;
      found.newer = new_job;
    }
    if (index && invalid && no_user && high && one && not_ready) {
      ++enrollments;
      found.enrollment = start;
    }
  }
  return identifies == 1 && enrollments == 1 ? found : IdentityFunctions{};
}

// The Kinect speech library asks for the sensor's status in two places where only the microphone
// matters, and there is none. Told "ready" when it starts, it fails at once instead of waiting for a
// notification; told "not ready" when a read of the microphone timed out, it fails instead of
// waiting for ever.
enum class SpeechCall { kNone, kStart, kRead };

// return_address: where the call of the status function goes back to.
// read(address, &word): false when the address cannot be read.
template <typename Read>
SpeechCall SpeechCallAt(uint32_t return_address, Read read) {
  if ((return_address & 3) || return_address < 0x20) {
    return SpeechCall::kNone;
  }
  uint32_t words[12];
  for (uint32_t n = 0; n < 12; ++n) {
    if (!read(return_address - 0x20 + n * 4, &words[n])) {
      return SpeechCall::kNone;
    }
  }
  const auto at = [&words](int n) { return words[8 + n]; };
  // rlwinm rA,r3,0,30,30: the "ready" bit
  const auto ready = [](uint32_t word) {
    return (word & 0xFFE0FFFE) == 0x546007BC;
  };
  const auto beq = [](uint32_t word) { return word >> 16 == 0x4182; };
  if ((at(-1) & 0xFC000003) != 0x48000001) {
    return SpeechCall::kNone;
  }
  if ((at(-3) & 0xFC0007FF) == 0x7C000379 &&  // or.
      at(-2) >> 16 == 0x4080 &&               // bge
      ready(at(0)) && !(at(0) & 1) &&
      (at(1) & 0xFC00FFFF) == 0x20000000 &&  // subfic
      (at(2) & 0xFC0007FE) == 0x7C000110 &&  // subfe
      (at(3) & 0xFC0007FE) == 0x7C000038) {  // and
    return SpeechCall::kStart;
  }
  bool timed_out = false;
  for (int n = -8; n < -1; ++n) {
    timed_out |= (at(n) & 0xFC7FFFFF) == 0x2C030102;  // cmpwi r3,0x102
  }
  if (timed_out && ((ready(at(0)) && (at(0) & 1) && beq(at(1))) ||
                    (at(0) == 0x48000008 && at(1) == 0x38600002 &&
                     ready(at(2)) && (at(2) & 1) && beq(at(3))))) {
    return SpeechCall::kRead;
  }
  return SpeechCall::kNone;
}

// lr and sp: the caller's registers in the status function. The library calls it through a wrapper,
// so the address looked for is one frame up.
template <typename Read>
SpeechCall FindSpeechCall(uint32_t lr, uint32_t sp, Read read) {
  const SpeechCall direct = SpeechCallAt(lr, read);
  uint32_t caller = 0, address = 0;
  if (direct != SpeechCall::kNone || !read(sp, &caller) || caller <= sp ||
      caller - sp > 0x100000 || !read(caller - 8, &address)) {
    return direct;
  }
  return SpeechCallAt(address, read);
}

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_CODE_H_
