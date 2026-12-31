// What the patched parts of Xenia ask of UCL. Everything is empty when Xenia runs on its own.
#ifndef UCL_EMBED_H
#define UCL_EMBED_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "ucl_core.h"

namespace xe {
class Emulator;
namespace hid {
class InputDriver;
}  // namespace hid
namespace ui {
class Window;
}  // namespace ui
}  // namespace xe

namespace ucl {
namespace embed {

// Set once, before Xenia starts.
inline const UclHost* host = nullptr;
// HWND
inline void* parent_window = nullptr;

inline void OnFrame() {
  if (host) {
    host->frame(host->user);
  }
}

// The controllers UCL reads, as a driver of Xenia's.
std::unique_ptr<xe::hid::InputDriver> CreateInputDriver(xe::ui::Window* window,
                                                        size_t window_z_order);

}  // namespace embed

namespace titles {

// The settings the title needs (titles/settings.h): what Xenia's own are, before it reads its files,
// and after that the change.
void PrepareSettings(uint32_t title_id);
void ApplySettings();

// The files UCL found for the title (companions.cc): add-ons, an update, its other discs.
void SetCompanions(const UclStart& start);
// Installs the packages that are not yet, before the title starts. Not on the window's thread.
void InstallPackages(xe::Emulator* emulator);
// Signs in a player for each controller, now and when another one comes (players.cc). On the window's
// thread, like the next.
void StartPlayers(xe::Emulator* emulator);
// Makes the accounts of the players ones that can play online, if that is turned on.
void GoLive();
// The online XUID of the player with this offline one; 0: not a player of this computer.
uint64_t OnlineXuid(uint64_t xuid);
// The name of the update to use; empty: any that is installed.
const std::string& ChosenUpdate();
// From 1. Empty: not known.
std::filesystem::path DiscPath(uint32_t number);

}  // namespace titles
}  // namespace ucl

#endif
