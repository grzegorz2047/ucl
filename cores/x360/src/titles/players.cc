// The players of this computer: one with the first controller, and one for each other controller.
//
// When a player signs in follows TrinityX360 v1.0.10, src/canary_game_main.cpp (MIT,
// https://github.com/grzegorz2047/TrinityX360), and so does what happens to their accounts online
// (its fix 22, port/network_switch.hpp, MIT).

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <string>

#include "titles/player_ids.h"
#include "ucl_embed.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/platform_win.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xam/profile_manager.h"
#include "xenia/kernel/xam/xam_state.h"
#include "xenia/kernel/xnet.h"
#include "xenia/ui/imgui_host_notification.h"

DECLARE_int32(network_mode);

namespace ucl {
namespace titles {

namespace {

// How often to look for a new controller, in milliseconds.
constexpr UINT kLookEvery = 500;

// All of this is used on the window's thread only.
xe::Emulator* emulator = nullptr;
std::optional<PlayerIds> known_ids;
std::array<bool, kPlayers> connected{};

xe::kernel::xam::ProfileManager* Profiles() {
  return emulator->kernel_state()->xam_state()->profile_manager();
}

const PlayerIds& Ids() {
  if (!known_ids) {
    // Beside the folders of the titles.
    const std::filesystem::path path = emulator->storage_root().parent_path() / "x360-players.txt";
    std::string text;
    if (std::ifstream file(path, std::ios::binary); file) {
      text.assign(std::istreambuf_iterator<char>(file), {});
    }
    const PlayerIds read = ParsePlayerIds(text);
    std::random_device device;
    known_ids = CompletePlayerIds(read, std::mt19937_64((uint64_t(device()) << 32) | device()));
    if (*known_ids != read) {
      std::ofstream file(path, std::ios::binary | std::ios::trunc);
      file << FormatPlayerIds(*known_ids);
      if (!file.flush()) {
        XELOGE("UCL: cannot write {}: the players will be others in each title",
               xe::path_to_utf8(path));
      }
    }
  }
  return *known_ids;
}

bool HasController(uint32_t player) {
  UclPad pad = {};
  embed::host->pad(embed::host->user, player, &pad);
  return pad.connected != 0;
}

void SignIn(uint32_t player, bool notify) {
  auto* profiles = Profiles();
  const uint64_t xuid = Ids().offline[player];
  const std::string name = player ? "Player " + std::to_string(player + 1) : "Player";
  if (profiles->GetProfile(uint8_t(player)) ||
      profiles->GetUserIndexAssignedToProfile(xuid) < kPlayers) {
    return;
  }
  if (!profiles->GetAccounts()->count(xuid) &&
      !profiles->CreateProfile(name, false, false, 0, nullptr, xuid)) {
    XELOGE("UCL: cannot make the profile of {}", name);
    return;
  }
  profiles->Login(xuid, uint8_t(player), notify);
}

void SignInFirst() {
  auto* profiles = Profiles();
  if (profiles->GetProfile(uint8_t(0))) {
    return;
  }
  // The folder of a title can come from another computer or an older UCL, with its saves in the
  // account it has.
  for (const auto& [xuid, account] : *profiles->GetAccounts()) {
    const uint32_t player = Ids().Find(xuid);
    if (player == 0 || player == kPlayers) {
      profiles->Login(xuid, 0, false);
      return;
    }
  }
  SignIn(0, false);
}

void CALLBACK LookForPlayers(HWND, UINT, UINT_PTR, DWORD) {
  for (uint32_t player = 1; player < kPlayers; ++player) {
    const bool now = HasController(player);
    const bool is_new = now && !connected[player];
    connected[player] = now;
    // As on the console, a player whose controller is gone stays signed in.
    if (!is_new || Profiles()->GetProfile(uint8_t(player))) {
      continue;
    }
    SignIn(player, true);
    GoLive();
    if (const auto* profile = Profiles()->GetProfile(uint8_t(player))) {
      new xe::ui::HostNotificationWindow(emulator->imgui_drawer(), "Signed in",
                                         profile->name().c_str(), 0);
    }
  }
}

}  // namespace

void StartPlayers(xe::Emulator* the_emulator) {
  emulator = the_emulator;
  SignInFirst();
  for (uint32_t player = 1; player < kPlayers; ++player) {
    connected[player] = HasController(player);
    if (connected[player]) {
      SignIn(player, false);
    } else {
      // Xenia keeps who was there the last time; a title would wait for them.
      Profiles()->Logout(uint8_t(player), false);
    }
  }
  GoLive();
  SetTimer(nullptr, 0, kLookEvery, LookForPlayers);
}

void GoLive() {
  if (!emulator || cvars::network_mode != int32_t(xe::kernel::NETWORK_MODE::XBOXLIVE)) {
    return;
  }
  for (uint32_t player = 0; player < kPlayers; ++player) {
    const auto* profile = Profiles()->GetProfile(uint8_t(player));
    if (profile && !profile->IsLiveEnabled()) {
      const std::string name = profile->name();
      const bool converted = Profiles()->ConvertToXboxLiveEnabledProfile(profile->xuid());
      XELOGI("UCL: {} {}", name, converted ? "can play online" : "cannot play online");
    }
  }
}

uint64_t OnlineXuid(uint64_t xuid) {
  if (!emulator) {
    return 0;
  }
  // Before UCL had XUIDs of its own, all first players had this one.
  const uint32_t player = xuid == 0xB13EBABEBABEBABE ? 0 : Ids().Find(xuid);
  return player < kPlayers ? Ids().online[player] : 0;
}

}  // namespace titles
}  // namespace ucl
