// Tests of the answers, searches and settings for single titles (../src/titles, all but the exports). From
// cores/x360:
//   g++ -std=c++20 -Wall -Wextra -Werror -Isrc test/titles_test.cc -o titles_test && ./titles_test
// The PowerPC code in here is written for these tests; none of it is from a title.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "input/tuning.h"
#include "titles/avatar_assets.h"
#include "titles/exception_loop.h"
#include "titles/fitness.h"
#include "titles/game_patches.h"
#include "titles/harmonix_keys.h"
#include "titles/image_headers.h"
#include "titles/keyboard.h"
#include "titles/language.h"
#include "titles/player_ids.h"
#include "titles/settings.h"
#include "titles/title_keys.h"
#include "titles/xam_blocks.h"

using namespace ucl::titles;

namespace {

int g_failed = 0, g_checks = 0;
#define CHECK(what)                                               \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(what)) {                                                \
      ++g_failed;                                                 \
      std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #what); \
    }                                                             \
  } while (0)

void Players() {
  uint64_t next = 0;
  const auto counter = [&] { return next++ / 2 | 0xABCD000000000000; };  // each number twice
  const PlayerIds made = CompletePlayerIds({}, counter);
  for (uint32_t n = 0; n < kPlayers; ++n) {
    CHECK(IsOfflineId(made.offline[n]) && IsOnlineId(made.online[n]));
    CHECK(made.Find(made.offline[n]) == n);  // none is there twice
  }
  CHECK(made.Find(0xB13EBABEBABEBABE) == kPlayers);
  const std::string text = FormatPlayerIds(made);
  CHECK(text.size() == 4 * 34 && ParsePlayerIds(text) == made);
  CHECK(CompletePlayerIds(made, counter) == made);
  // What a user's editor makes of it, and a file that is cut short.
  const PlayerIds edited = ParsePlayerIds("  e000000000000001   0009000000000002\r\nplayer two\n"
                                          "E000000000000001 1\n\nE000000000000009 0009000000000009");
  CHECK(edited.offline[0] == 0xE000000000000001 && edited.online[0] == 0x0009000000000002);
  CHECK(!edited.offline[1] && !edited.online[1] && !edited.online[2] && !edited.offline[3]);
  const PlayerIds complete = CompletePlayerIds(edited, counter);
  CHECK(complete.offline[0] == edited.offline[0] && complete.offline[2] != edited.offline[2]);
  CHECK(ParsePlayerIds("") == PlayerIds{} && ParsePlayerIds("E0") == PlayerIds{});
}

void Avatars() {
  std::vector<uint8_t> set(kAvatarAssetsBytes, 0xCC);
  WriteAvatarAssets(set.data(), 0x40001000, {});
  const GuestCode memory{set.data(), set.size(), 0x40001000};
  CHECK(memory.Word(0x40001000) == 0x40001100);  // the skeleton
  CHECK(memory.Word(0x40001008) == 0);           // components
  CHECK(memory.Word(0x40001010) == 0);
  CHECK(memory.Word(0x40001100) == 71 && memory.Word(0x40001104) == 0x40001110);  // its bones
  // Every bone but the first hangs from one before it and is reached once through the links.
  std::vector<int> reached(71);
  for (uint32_t bone = 0; bone < 71; ++bone) {
    const uint32_t at = 0x40001110 + bone * 0x60;
    CHECK(bone ? memory.Word(at) < bone : memory.Word(at) == 0xFF);
    for (uint32_t child = memory.Word(at + 4); child != 0xFF;
         child = memory.Word(0x40001110 + child * 0x60 + 8)) {
      CHECK(child < 71 && memory.Word(0x40001110 + child * 0x60) == bone);
      ++reached[child];
    }
    CHECK(memory.Word(at + 0x2C) == 0x3F800000 && memory.Word(at + 0x5C) == 0x3F800000);
    CHECK(memory.Word(at + 0x50) == 0x3F800000);  // nobody's figure
  }
  CHECK(!reached[0] && std::count(reached.begin(), reached.end(), 1) == 70);
  CHECK(memory.Word(0x40001000 + kAvatarAssetsBytes - 4) == 0);
  // Taller and heavier: arms (26) grow along x, thighs (7) along y, and hands (33) do not.
  float arm[3], thigh[3], hand[3];
  const AvatarFigure figure{true, 1000, -100};
  AvatarBoneScale(26, figure, arm);
  AvatarBoneScale(7, figure, thigh);
  AvatarBoneScale(33, figure, hand);
  CHECK(arm[0] == 1.12f && arm[1] < 0.75f && arm[1] == arm[2]);
  CHECK(thigh[1] == 1.12f && thigh[0] > 0.75f && thigh[0] < 1 && thigh[0] == thigh[2]);
  CHECK(hand[0] == 1 && hand[1] == 1 && hand[2] == 1);
}

void Fitness() {
  uint8_t record[kBodyRecordBytes + 1];
  std::memset(record, 0xCC, sizeof(record));
  WriteDefaultBody(record, kBodyRecordBytes, 2026);
  CHECK(record[0] == 1 && record[1] == 1);
  const auto real = [&](int at) {
    const uint32_t bits = uint32_t(record[at]) << 24 |
                          uint32_t(record[at + 1]) << 16 |
                          uint32_t(record[at + 2]) << 8 | record[at + 3];
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
  };
  CHECK(real(2) == 1.75f && real(6) == 75.0f);
  CHECK((record[0xA] << 8 | record[0xB]) == 1998);
  CHECK(record[0xC] == 0 && record[0xF] == 0 && record[0x10] == 0xCC);
  std::memset(record, 0xCC, sizeof(record));
  WriteDefaultBody(record, 2, 2026);
  CHECK(record[1] == 1 && record[2] == 0xCC);
  WriteDefaultBody(record, 0xFFFF, 2026);
  CHECK(record[0x10] == 0xCC);

  uint32_t seconds = 1;
  CHECK(ToFitnessSeconds({2003, 1, 1, 0, 0, 0, 0}, &seconds) && seconds == 0);
  CHECK(ToFitnessSeconds({2004, 3, 1, 0, 1, 2, 3}, &seconds) &&
        seconds == (365 + 31 + 29) * 86400 + 3723);
  const FitnessTime back = FromFitnessSeconds(seconds);
  CHECK(back.year == 2004 && back.month == 3 && back.day == 1 &&
        back.day_of_week == 1 && back.hour == 1 && back.minute == 2 &&
        back.second == 3);
  CHECK(FromFitnessSeconds(0).day_of_week == 3);
  const FitnessTime last = FromFitnessSeconds(UINT32_MAX);
  CHECK(ToFitnessSeconds(last, &seconds) && seconds == UINT32_MAX);
  CHECK(!ToFitnessSeconds({2002, 12, 31, 0, 23, 59, 59}, &seconds));
  CHECK(!ToFitnessSeconds({2140, 1, 1, 0, 0, 0, 0}, &seconds));
  CHECK(!ToFitnessSeconds({2011, 2, 29, 0, 0, 0, 0}, &seconds));
  CHECK(!ToFitnessSeconds({2011, 13, 1, 0, 0, 0, 0}, &seconds));
  CHECK(!ToFitnessSeconds({2011, 1, 1, 0, 24, 0, 0}, &seconds));
}

constexpr uint32_t kBase = 0x82000000;

struct Program {
  std::vector<uint32_t> words = std::vector<uint32_t>(64, 0x60000000);  // nop
  static constexpr uint32_t kSetFilter = kBase, kStart = kBase + 0x40,
                            kFilter = kBase + 0x90;

  uint32_t& At(uint32_t address) { return words[(address - kBase) / 4]; }

  Program() {
    const auto put = [&](uint32_t at, std::initializer_list<uint32_t> code) {
      for (uint32_t word : code) {
        At(at) = word;
        at += 4;
      }
    };
    put(kSetFilter, {0x3D608200, 0x7C6A1B78, 0x806B00F0, 0x914B00F0, 0x4E800020});
    put(kStart, {0x3D208200,                                   // lis r9,8200
                 0x38690090,                                   // addi r3,r9,90
                 0x48000001 | ((kSetFilter - (kStart + 8)) & 0x03FFFFFC),
                 0x3D608200,                                   // lis r11,8200
                 0x39400001,                                   // li r10,1
                 0x91400000});                                 // stw r10,0(0)
    put(kFilter, {0x7D8802A6, 0x9181FFF8, 0x9421FFA0, 0x3D608200, 0x806B00F4,
                  0x4E800020});
  }

  std::vector<ExceptionLoop> Find(size_t cut = 0) const {
    std::vector<uint8_t> bytes;
    for (uint32_t word : words) {
      for (int shift = 24; shift >= 0; shift -= 8) {
        bytes.push_back(uint8_t(word >> shift));
      }
    }
    bytes.resize(bytes.size() - cut);
    return FindExceptionLoops({bytes.data(), bytes.size(), kBase});
  }
};

void ExceptionLoops() {
  const uint32_t start = Program::kStart, filter = Program::kFilter;
  {
    const auto loops = Program().Find();
    CHECK(loops.size() == 1);
    if (loops.size() == 1) {
      CHECK(loops[0].store == start + 0x14);
      CHECK(loops[0].filter == filter);
      CHECK(loops[0].call == 0x4800003D);  // bl +3C
    }
  }
  const auto finds_none_with = [](uint32_t at, uint32_t word) {
    Program program;
    program.At(at) = word;
    return program.Find().empty();
  };
  // Something else than the function that swaps the filter.
  CHECK(finds_none_with(kBase + 0xC, 0x914B00F4));
  CHECK(finds_none_with(kBase + 0x10, 0x60000000));
  // The filter is no constant, or changes on the way.
  CHECK(finds_none_with(start, 0x812B0000));      // lwz r9,0(r11)
  CHECK(finds_none_with(start + 4, 0x7D234B78));  // mr r3,r9
  // No store to address 0, a store of something else, or a branch before it.
  CHECK(finds_none_with(start + 0x14, 0x914B0000));
  CHECK(finds_none_with(start + 0x10, 0x39400002));
  CHECK(finds_none_with(start + 0xC, 0x48000010));
  // The filter reads the exception.
  CHECK(finds_none_with(filter + 0xC, 0x81630000));  // lwz r11,0(r3)
  CHECK(finds_none_with(filter + 0x10, 0x80630000));  // lwz r3,0(r3)
  CHECK(finds_none_with(filter + 4, 0x7C6B1B78));     // mr r11,r3
  // Code that ends too soon is not read past its end.
  for (size_t cut = 1; cut < 64 * 4; ++cut) {
    (void)Program().Find(cut);
  }
  CHECK(Program().Find(64 * 4).empty());
  CHECK(FindExceptionLoops({}).empty());
}

void Settings() {
  CHECK(SettingsOf(0x4D5307F1) == (kReadbackFast | kClearPages));  // Fable II
  CHECK(SettingsOf(0x5553083E) == kOcclusionStrict);
  CHECK(SettingsOf(0x4E4D0859) == (kNativeShadows | kReadbackFast));  // Tekken Tag Tournament 2
  CHECK(SettingsOf(0) == 0 && SettingsOf(0xFFFFFFFF) == 0 && SettingsOf(0x4D5307F0) == 0);
  uint32_t known = 0;
  for (const Setting& setting : kSettings) {
    known |= setting.flag;
  }
  uint32_t last = 0;
  for (const TitleSettings& row : kTitleSettings) {
    CHECK(row.title_id > last);  // the search needs the order
    last = row.title_id;
    CHECK(row.flags && !(row.flags & ~known));
    // No two values for one setting.
    for (const Setting& a : kSettings) {
      for (const Setting& b : kSettings) {
        CHECK(!(row.flags & a.flag && row.flags & b.flag) || &a == &b ||
              std::strcmp(a.name, b.name));
      }
    }
  }
}

void Patches() {
  CHECK(Named("One", "One") && Named(" Two (x + y) ;One; ", "Two (x + y)") && Named(";;One", "One"));
  CHECK(!Named("", "One") && !Named("", "") && !Named(" ; ", "") && !Named("One Two", "One"));
  for (std::string_view patches : kGamePatches) {
    // Valid TOML of this form is all that Xenia reads; the hash keeps it from any other executable.
    for (std::string_view needed : {"title_name = \"", "\ntitle_id = \"", "\nhash = \"", "\n[[patch]]\n",
                                    "\nis_enabled = ", "\n[[patch.be32]]\n    address = 0x8"}) {
      CHECK(patches.find(needed) != patches.npos);
    }
    const auto count = [patches](std::string_view text) {
      size_t n = 0;
      for (size_t at = 0; (at = patches.find(text, at)) != patches.npos; ++at) {
        ++n;
      }
      return n;
    };
    CHECK(count("[[patch]]") == count("\nname = ") && count("[[patch]]") == count("is_enabled = "));
    CHECK(count("[[patch.be32]]") == count("address = 0x8"));
    CHECK(count("[[patch.be32]]") == count("value = 0x"));
  }
}

void ImageHeaders() {
  // Headers of 0x800 bytes at `address` with their security info at `offset`: the field afterwards.
  const auto field = [](uint32_t address, uint32_t offset, uint64_t bytes,
                        bool relocated) {
    std::vector<uint8_t> headers(0x800, 0xCC);
    for (int i = 0; i < 4; ++i) {
      headers[0x10 + i] = uint8_t(offset >> (24 - 8 * i));
    }
    CHECK(RelocateSecurityInfo(headers.data(), address, bytes) == relocated);
    CHECK(headers[0xF] == 0xCC && headers[0x14] == 0xCC);
    return GuestCode{headers.data(), headers.size(), 0}.Word(0x10);
  };
  CHECK(field(0x40001000, 0xA0, 0x800, true) == 0x400010A0);
  CHECK(field(0x40001000, 0x6B0, 0x800, true) == 0x400016B0);
  CHECK(field(0x40001000, 0x18, 0x168, true) == 0x40001018);
  CHECK(field(0x40001000, 0x18, 0x167, false) == 0x18);  // cut short
  CHECK(field(0x40001000, 0x6B1, 0x800, false) == 0x6B1);
  CHECK(field(0x40001000, 0x17, 0x800, false) == 0x17);  // in the fixed part
  CHECK(field(0x40001000, 0xFFFFFFFF, 0x800, false) == 0xFFFFFFFF);
  CHECK(field(0xFFFFF000, 0xF00, 0x2000, false) == 0xF00);  // past 4 GiB
  CHECK(field(0x40001000, 0xA0, 0x17, false) == 0xA0);
}

void Blocks() {
  XamBlocks blocks;
  for (uint32_t address : {0x1000u, 0x2000u, 0x3000u}) {
    blocks.Allocated(address);
  }
  using List = std::vector<uint32_t>;
  // Neither what is no block nor what another enumerator holds.
  CHECK((blocks.TakeHeld({5, 0x1000, 0x1000, 0x2000, 0x1004}, {0x2000}) ==
         List{0x1000}));
  CHECK(!blocks.Free(0x1000));  // the title frees it too: once
  CHECK(blocks.Free(0x1000));
  CHECK(blocks.Free(0x3000));
  CHECK(blocks.TakeHeld({0x3000}, {}).empty());
  CHECK((blocks.TakeHeld({0x2000}, {}) == List{0x2000}));
  blocks.Allocated(0x2000);  // the address is used again
  CHECK(blocks.Free(0x2000));
}

void Keys() {
  TitleKeys keys;
  TitleKey key;
  for (size_t n = 0; n < key.size(); ++n) {
    key[n] = uint8_t(n);
  }
  CHECK(!keys.Get(0xE0));
  CHECK(!keys.Set(0xDF, key.data(), 16) && !keys.Set(0xE8, key.data(), 16));
  CHECK(!keys.Set(0xE0, key.data(), 15) && !keys.Set(0xE0, nullptr, 16));
  CHECK(!keys.Get(0xE0) && !keys.Get(0xDF) && !keys.Get(0xE8));
  CHECK(keys.Set(0xE7, key.data(), 16));
  CHECK(keys.Get(0xE7) == key && !keys.Get(0xE6));
  key[0] = 0xFF;
  CHECK(keys.Get(0xE7) != key);
}

void Harmonix() {
  // Made-up bytes. In place of SHA-256, which is Xenia's: the bytes themselves.
  const auto hash = [](const void* data, size_t size) {
    std::string text;
    for (size_t n = 0; n < size; ++n) {
      char digits[3];
      std::snprintf(digits, sizeof(digits), "%02x", static_cast<const uint8_t*>(data)[n]);
      text += digits;
    }
    return text;
  };
  const std::string first = "000102030405060708090a0b0c0d0e0f";
  const std::string second = "f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff";
  // One in each line, with names and remarks or without.
  const auto lines = ListedBytes("# two keys\r\nhv0=" + first + "\r\nF0F1F2F3F4F5F6F7F8F9FAFBFCFDFEFF");
  CHECK(lines.size() == 32 && lines[1] == 1 && lines[31] == 0xFF);
  const auto found = FindKey(lines, second, hash);
  CHECK(found && (*found)[0] == 0xF0 && (*found)[15] == 0xFF);
  CHECK(FindKey(lines, first, hash).has_value());
  CHECK(!FindKey(lines, "00", hash));
  // An array in C, after another one.
  std::string array = "const uint8_t other[1] = {0x55};\nconst uint8_t keys[] = {";
  for (int n = 0; n < 16; ++n) {
    array += "0xF" + std::string(1, "0123456789abcdef"[n]) + (n % 8 == 7 ? ",\n" : ", ");
  }
  const auto listed = ListedBytes(array + "};");
  CHECK(listed.size() == 17);
  CHECK(FindKey(listed, second, hash) == found);
  // No keys: too short, too long, other letters.
  CHECK(ListedBytes("").empty() && ListedBytes(first.substr(1) + " " + first + "0").empty());
  CHECK(ListedBytes("0x1g 0xg1 0x123 x012 g" + first.substr(1)).empty());
  CHECK(!FindKey({}, first, hash) && !FindKey({1, 2, 3}, first, hash));

  std::set<std::string_view> all;
  for (const HarmonixKey& key : kHarmonixKeys) {
    for (std::string_view text : {key.set, key.used}) {
      CHECK(text.size() == 64 && all.insert(text).second);
      CHECK(text.find_first_not_of("0123456789abcdef") == text.npos);
    }
    const auto same = [&key](const void*, size_t) { return std::string(key.set); };
    CHECK(FindHarmonixKey(first.data(), 16, same) == &key);
    CHECK(!FindHarmonixKey(first.data(), 15, same) && !FindHarmonixKey(nullptr, 16, same));
  }
  CHECK(!FindHarmonixKey(first.data(), 16, hash));
}

void Keyboard() {
  const auto allowed = [](uint32_t flags) {
    std::string all;
    for (uint32_t character = 0; character < 0x500; ++character) {
      if (KeyboardAllows(flags, character)) {
        all += character < 0x80 ? char(character) : '\x7f';
      }
    }
    return all;
  };
  CHECK(allowed(kKeyboardNumeric) == "0123456789");
  CHECK(allowed(kKeyboardNumeric | kKeyboardIpAddress) == ".0123456789");
  CHECK(allowed(kKeyboardPhone) == " #()*+-0123456789");
  CHECK(allowed(kKeyboardAlphabet).size() == 53 && allowed(kKeyboardGamertag).size() == 63);
  CHECK(allowed(kKeyboardEmail).size() == 67 && allowed(kKeyboardSubscription).size() == 63);
  // The Sims 3, with the text selected and a Latin keyboard.
  CHECK(allowed(0x20000044) == allowed(kKeyboardGamertag));
  CHECK(allowed(0).size() == 0x500 && allowed(kKeyboardPassword | 0x20000000).size() == 0x500);
}

}  // namespace

void Sticks() {
  using namespace ucl::input;
  struct Pad {
    uint16_t buttons;
    uint8_t left_trigger, right_trigger;
    int16_t lx, ly, rx, ry;
  };
  const auto tuned = [](const Tuning& tuning, Pad pad) {
    Tune(tuning, &pad);
    return pad;
  };
  // Nothing chosen changes nothing.
  for (int32_t at = -32768; at <= 32767; at += 13) {
    const int16_t x = int16_t(at), y = int16_t(-(at + 1));
    const Pad pad = tuned({}, {0x321, 7, 200, x, y, y, x});
    CHECK(pad.buttons == 0x321 && pad.left_trigger == 7 && pad.right_trigger == 200);
    CHECK(pad.lx == x && pad.ly == y && pad.rx == y && pad.ry == x);
  }
  Tuning tuning;
  tuning.left.dead_zone = 0.2;
  CHECK(tuned(tuning, {0, 0, 0, 6500, 0, 6500, 0}).lx == 0);
  CHECK(tuned(tuning, {0, 0, 0, 6500, 0, 6500, 0}).rx == 6500);
  // It starts small, and still reaches the edge and the corners.
  const int16_t start = tuned(tuning, {0, 0, 0, 6600, 0, 0, 0}).lx;
  CHECK(start > 0 && start < 200);
  CHECK(tuned(tuning, {0, 0, 0, 32767, 0, 0, 0}).lx == 32767);
  CHECK(tuned(tuning, {0, 0, 0, -32768, 0, 0, 0}).lx == -32768);
  const Pad corner = tuned(tuning, {0, 0, 0, 32767, -32768, 0, 0});
  CHECK(corner.lx == 32767 && corner.ly == -32768);

  tuning = {};
  tuning.right = {0, 1.6, 0.25};
  CHECK(tuned(tuning, {0, 0, 0, 0, 0, 256, -256}).rx == 0);
  CHECK(tuned(tuning, {0, 0, 0, 0, 0, 1700, 0}).rx > 8100);
  CHECK(tuned(tuning, {0, 0, 0, 0, 0, 32767, 0}).rx == 32767);
  tuning.right = {0, 1.6, 0};
  CHECK(tuned(tuning, {0, 0, 0, 0, 0, 16384, 0}).rx < 12000);
  int16_t last = 0;
  for (int32_t at = 0; at <= 32767; at += 31) {
    const int16_t now = tuned(tuning, {0, 0, 0, 0, 0, int16_t(at), 0}).rx;
    CHECK(now >= last);
    last = now;
  }

  tuning = {};
  tuning.hair_triggers = true;
  const Pad hair = tuned(tuning, {0, 11, 51, 0, 0, 0, 0});
  CHECK(hair.left_trigger == 0 && hair.right_trigger == 255);
  tuning.swap_shoulders = true;
  const Pad swapped = tuned(tuning, {0x1100, 11, 51, 0, 0, 0, 0});
  CHECK(swapped.buttons == 0x1200 && swapped.left_trigger == 255 && swapped.right_trigger == 0);
}

void Languages() {
  CHECK(ConsoleLanguage(0x0415) == 11);                                    // Polish
  CHECK(ConsoleLanguage(0x0409) == 1 && ConsoleLanguage(0x0809) == 1);     // English
  CHECK(ConsoleLanguage(0x0416) == 9 && ConsoleLanguage(0x0816) == 9);     // Portuguese
  CHECK(ConsoleLanguage(0x0C0A) == 5 && ConsoleLanguage(0x0414) == 15);    // Spanish, Norwegian
  CHECK(ConsoleLanguage(0x0404) == 8 && ConsoleLanguage(0x0C04) == 8);     // Taiwan, Hong Kong
  CHECK(ConsoleLanguage(0x0804) == 17 && ConsoleLanguage(0x1004) == 17);   // China, Singapore
  CHECK(ConsoleLanguage(0) == 1 && ConsoleLanguage(0x0425) == 1);          // Estonian: none
}

int main() {
  Keyboard();
  Languages();
  Sticks();
  Avatars();
  Players();
  Fitness();
  ExceptionLoops();
  ImageHeaders();
  Blocks();
  Keys();
  Harmonix();
  Patches();
  Settings();
  std::printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed != 0;
}
