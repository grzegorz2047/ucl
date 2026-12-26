// What the Xbox Fitness service of the console answers a title: the body of the player and times.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360),
// include/xbox360ps5/xbox_fitness.hpp, MIT, Copyright (c) 2026 Xbox360PS5 contributors.
#ifndef UCL_TITLES_FITNESS_H_
#define UCL_TITLES_FITNESS_H_

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>

namespace ucl {
namespace titles {

// The record of a body: +0 version, +1 gender (1 male, 2 female), +2 height in metres and +6 weight
// in kilograms (floats), +0xA year of birth. Big endian and packed.
constexpr uint32_t kBodyRecordBytes = 0x10;

// The body the titles' own library takes when it has none: 1.75 m, 75 kg, 28 years, male. Writes no
// more than `size` bytes.
inline void WriteDefaultBody(uint8_t* out, uint32_t size, int current_year) {
  const int born = current_year - 28;
  const uint8_t record[kBodyRecordBytes] = {
      1,    1,                       //
      0x3F, 0xE0, 0x00, 0x00,        // 1.75f
      0x42, 0x96, 0x00, 0x00,        // 75.0f
      uint8_t(born >> 8), uint8_t(born),
  };
  std::memcpy(out, record, std::min(size, kBodyRecordBytes));
}

struct FitnessTime {
  int year, month, day, day_of_week, hour, minute, second;
};

// The service counts seconds since 2003.
constexpr std::chrono::sys_days kFitnessEpoch =
    std::chrono::year(2003) / std::chrono::January / 1;

// False for a time that is none, or that the 32-bit count cannot hold.
inline bool ToFitnessSeconds(const FitnessTime& time, uint32_t* seconds) {
  const std::chrono::year_month_day date{std::chrono::year(time.year),
                                         std::chrono::month(unsigned(time.month)),
                                         std::chrono::day(unsigned(time.day))};
  if (!date.ok() || time.hour < 0 || time.hour > 23 || time.minute < 0 ||
      time.minute > 59 || time.second < 0 || time.second > 59) {
    return false;
  }
  const int64_t days = (std::chrono::sys_days(date) - kFitnessEpoch).count();
  const int64_t total =
      days * 86400 + time.hour * 3600 + time.minute * 60 + time.second;
  if (total < 0 || total > int64_t(UINT32_MAX)) {
    return false;
  }
  *seconds = uint32_t(total);
  return true;
}

inline FitnessTime FromFitnessSeconds(uint32_t seconds) {
  const std::chrono::sys_days day =
      kFitnessEpoch + std::chrono::days(seconds / 86400);
  const std::chrono::year_month_day date{day};
  const uint32_t rest = seconds % 86400;
  return {int(date.year()),
          int(unsigned(date.month())),
          int(unsigned(date.day())),
          int(std::chrono::weekday(day).c_encoding()),
          int(rest / 3600),
          int(rest / 60 % 60),
          int(rest % 60)};
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_FITNESS_H_
