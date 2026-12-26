// The Xbox Fitness exports of XAM. Titles look them up by ordinal; without them Nike+ Kinect
// Training waits for a body profile without end. There is no service here: the player has the body
// the titles' own library starts from, workouts are not kept, and the console's screens close at
// once.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its patch 171 to
// Xenia, BSD-3-Clause.
#include <chrono>
#include <functional>

#include "titles/fitness.h"
#include "xenia/base/logging.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xam/xam_private.h"
#include "xenia/xbox.h"

namespace xe {
namespace kernel {
namespace xam {

// xam_ui.cc
X_RESULT xeXamDispatchHeadless(std::function<X_RESULT()> run_callback,
                               uint32_t overlapped);

namespace {

UserProfile* FitnessUser(uint32_t user_index) {
  if (user_index >= XUserMaxUserCount ||
      !kernel_state()->xam_state()->IsUserSignedIn(user_index)) {
    return nullptr;
  }
  return kernel_state()->xam_state()->GetUserProfile(user_index);
}

X_RESULT CloseScreen() {
  return xeXamDispatchHeadless([]() -> X_RESULT { return X_ERROR_SUCCESS; }, 0);
}

struct X_SYSTEMTIME {
  be<uint16_t> year;
  be<uint16_t> month;
  be<uint16_t> day_of_week;
  be<uint16_t> day;
  be<uint16_t> hour;
  be<uint16_t> minute;
  be<uint16_t> second;
  be<uint16_t> milliseconds;
};
static_assert_size(X_SYSTEMTIME, 0x10);

}  // namespace

dword_result_t XamFitnessInitialize_entry(lpdword_t ready_ptr) {
  if (!ready_ptr) {
    return X_E_INVALIDARG;
  }
  *ready_ptr = 1;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessInitialize, kNone, kSketchy);

dword_result_t XamFitnessInitializeForOneUser_entry(dword_t user_index,
                                                    lpdword_t ready_ptr) {
  if (user_index >= XUserMaxUserCount || !ready_ptr) {
    return X_E_INVALIDARG;
  }
  *ready_ptr = 1;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessInitializeForOneUser, kNone, kSketchy);

dword_result_t XamFitnessUnInitialize_entry() { return X_E_SUCCESS; }
DECLARE_XAM_EXPORT1(XamFitnessUnInitialize, kNone, kSketchy);

dword_result_t XamFitnessGetCurrentBodyProfileRecord_entry(dword_t user_index,
                                                           lpvoid_t record_ptr,
                                                           dword_t size) {
  const uint32_t length = uint32_t(size) & 0xFFFF;
  if (user_index >= XUserMaxUserCount || !record_ptr || !length) {
    return X_E_INVALIDARG;
  }
  if (!FitnessUser(user_index)) {
    return X_E_FAIL;
  }
  const std::chrono::year_month_day today{
      std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now())};
  ucl::titles::WriteDefaultBody(record_ptr.as<uint8_t*>(), length,
                                int(today.year()));
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessGetCurrentBodyProfileRecord, kNone, kSketchy);

dword_result_t XamFitnessAddFitnessEvent_entry(dword_t user_index,
                                               lpvoid_t event_ptr,
                                               dword_t size) {
  if (user_index >= XUserMaxUserCount || !event_ptr ||
      !(uint32_t(size) & 0xFFFF)) {
    return X_E_INVALIDARG;
  }
  if (!FitnessUser(user_index)) {
    return X_E_FAIL;
  }
  XELOGI("XamFitnessAddFitnessEvent: the workout is not kept");
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessAddFitnessEvent, kNone, kStub);

// 1: a profile that is not on Xbox Live. 2: what a profile on it starts with.
dword_result_t XamFitnessGetPrivacySettings_entry(dword_t user_index,
                                                  lpdword_t setting_ptr) {
  if (user_index >= XUserMaxUserCount || !setting_ptr) {
    return X_E_INVALIDARG;
  }
  const auto* user = FitnessUser(user_index);
  if (!user) {
    return X_E_FAIL;
  }
  *setting_ptr = user->IsLiveEnabled() ? 2 : 1;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessGetPrivacySettings, kNone, kSketchy);

dword_result_t XamFitnessGetSuggestedPrivacySettings_entry(
    dword_t user_index, lpdword_t setting_ptr) {
  if (user_index >= XUserMaxUserCount || !setting_ptr) {
    return X_E_INVALIDARG;
  }
  *setting_ptr = 2;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessGetSuggestedPrivacySettings, kNone, kSketchy);

dword_result_t XamFitnessSystemTimeToMsgTime_entry(
    pointer_t<X_SYSTEMTIME> system_time_ptr, lpdword_t seconds_ptr) {
  if (!system_time_ptr || !seconds_ptr) {
    return X_E_INVALIDARG;
  }
  uint32_t seconds = 0;
  if (!ucl::titles::ToFitnessSeconds(
          {system_time_ptr->year, system_time_ptr->month, system_time_ptr->day,
           0, system_time_ptr->hour, system_time_ptr->minute,
           system_time_ptr->second},
          &seconds)) {
    return X_E_INVALIDARG;
  }
  *seconds_ptr = seconds;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessSystemTimeToMsgTime, kNone, kImplemented);

dword_result_t XamFitnessMsgTimeToSystemTime_entry(
    dword_t seconds, pointer_t<X_SYSTEMTIME> system_time_ptr) {
  if (!system_time_ptr) {
    return X_E_INVALIDARG;
  }
  const auto time = ucl::titles::FromFitnessSeconds(seconds);
  system_time_ptr->year = uint16_t(time.year);
  system_time_ptr->month = uint16_t(time.month);
  system_time_ptr->day_of_week = uint16_t(time.day_of_week);
  system_time_ptr->day = uint16_t(time.day);
  system_time_ptr->hour = uint16_t(time.hour);
  system_time_ptr->minute = uint16_t(time.minute);
  system_time_ptr->second = uint16_t(time.second);
  system_time_ptr->milliseconds = 0;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamFitnessMsgTimeToSystemTime, kNone, kImplemented);

dword_result_t XamShowFitnessBodyProfileUI_entry(dword_t unk1,
                                                 dword_t user_index,
                                                 dword_t unk3) {
  return CloseScreen();
}
DECLARE_XAM_EXPORT1(XamShowFitnessBodyProfileUI, kUI, kStub);

dword_result_t XamShowFitnessWarnAboutPrivacyUI_entry(dword_t unk1,
                                                      dword_t user_index,
                                                      dword_t unk3) {
  return CloseScreen();
}
DECLARE_XAM_EXPORT1(XamShowFitnessWarnAboutPrivacyUI, kUI, kStub);

dword_result_t XamShowFitnessWarnAboutTimeUI_entry(dword_t unk1,
                                                   dword_t user_index,
                                                   dword_t unk3) {
  return CloseScreen();
}
DECLARE_XAM_EXPORT1(XamShowFitnessWarnAboutTimeUI, kUI, kStub);

}  // namespace xam
}  // namespace kernel
}  // namespace xe

DECLARE_XAM_EMPTY_REGISTER_EXPORTS(Fitness);
