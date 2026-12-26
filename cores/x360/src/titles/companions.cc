// The files that UCL found for the title: add-ons and an update, which are installed before it starts,
// and its other discs.
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "ucl_embed.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/string.h"
#include "xenia/emulator.h"
#include "xenia/kernel/xam/content_manager.h"
#include "xenia/ui/imgui_host_notification.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"

namespace ucl {
namespace titles {

namespace {

// How long the name of a package can be for a title.
constexpr size_t kLongestName = 42;

std::vector<std::filesystem::path> packages, discs;
std::string chosen_update;

void Say(int32_t level, const std::string& text) {
  if (level == UCL_LOG_INFO) {
    XELOGI("UCL: {}", text);
  } else {
    XELOGW("UCL: {}", text);
  }
  if (const UclHost* host = embed::host) {
    host->log(host->user, level, text.c_str());
  }
}

void Install(xe::Emulator* emulator, const std::filesystem::path& path) {
  using Entry = xe::Emulator::ContentInstallEntry;
  auto& ui = emulator->display_window()->app_context();
  const std::string name = xe::path_to_utf8(path.filename());
  Entry entry(path);
  // This makes a picture, which only the window's thread can.
  const auto read = [&]() { emulator->ProcessContentPackageHeader(path, entry); };
  if (!ui.CallInUIThreadSynchronous(read) ||
      entry.installation_state_ != xe::Emulator::InstallState::pending) {
    Say(UCL_LOG_WARN, name + " cannot be installed: " + entry.installation_error_message_);
    return;
  }
  if (name.size() > kLongestName) {
    entry.filename_ = xe::to_path(name.substr(name.size() - kLongestName));
  }
  const std::filesystem::path installed = entry.data_installation_path_ / entry.filename_;
  if (entry.content_type_ == xe::XContentType::kInstaller) {
    chosen_update = xe::path_to_utf8(entry.filename_);
  }

  // The mark stays when UCL is closed meanwhile.
  std::filesystem::path unfinished = installed;
  unfinished += ".unfinished";
  // It lies beside the folder, whose files Xenia takes for packages.
  unfinished = entry.data_installation_path_.parent_path().parent_path() / unfinished.filename();
  std::error_code error;
  const uintmax_t size = std::filesystem::file_size(path, error);
  if (std::filesystem::exists(installed, error) && !std::filesystem::exists(unfinished, error) &&
      (std::filesystem::is_directory(installed, error) ||
       std::filesystem::file_size(installed, error) == size)) {
    return;
  }
  std::filesystem::create_directories(unfinished.parent_path(), error);
  std::ofstream(unfinished).put('\n');
  Say(UCL_LOG_INFO, "installing " + entry.name_);
  ui.CallInUIThread([emulator, text = entry.name_]() {
    new xe::ui::HostNotificationWindow(emulator->imgui_drawer(), "Installing", text, 0);
  });
  if (emulator->InstallContentPackage(path, entry)) {
    Say(UCL_LOG_WARN, name + " was not installed: " + entry.installation_error_message_);
    return;
  }
  std::filesystem::remove(unfinished, error);
}

}  // namespace

void SetCompanions(const UclStart& start) {
  if (start.size < sizeof(UclStart)) {
    return;
  }
  const auto copy = [](const char* const* paths, uint32_t count) {
    std::vector<std::filesystem::path> result;
    for (uint32_t n = 0; n < count; ++n) {
      result.push_back(paths[n] ? xe::to_path(std::string_view(paths[n])) : std::filesystem::path());
    }
    return result;
  };
  packages = copy(start.packages, start.package_count);
  discs = copy(start.discs, start.disc_count);
}

void InstallPackages(xe::Emulator* emulator) {
  for (const auto& path : packages) {
    Install(emulator, path);
  }
}

const std::string& ChosenUpdate() { return chosen_update; }

std::filesystem::path DiscPath(uint32_t number) {
  return number && number <= discs.size() ? discs[number - 1] : std::filesystem::path();
}

}  // namespace titles
}  // namespace ucl
