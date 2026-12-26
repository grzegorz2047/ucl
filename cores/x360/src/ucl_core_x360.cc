// ucl_x360.dll: Xenia Canary's own app behind the interface of cores/ucl_core.h.
//
// It takes the place of Xenia's src/xenia/ui/windowed_app_main_win.cc and is built inside Xenia's
// tree (see README.md). UCL gives the window and the controllers; the rest is Xenia as it is, with
// its settings (F6, `xenia-canary.config.toml` in the title's data folder) and its own log.

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "ucl_core.h"
#include "ucl_embed.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/main_win.h"
#include "xenia/base/platform_win.h"
#include "xenia/kernel/xam/xam_module.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app.h"
#include "xenia/ui/windowed_app_context_win.h"

#include "version.h"

namespace {

// The window's thread asks for the end through this, whether the app is there yet or not.
std::mutex stop_mutex;
xe::ui::Win32WindowedAppContext* running = nullptr;
bool stop_requested = false;

HMODULE ThisModule() {
  HMODULE module = nullptr;
  GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                         GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                     reinterpret_cast<LPCWSTR>(&ThisModule), &module);
  return module;
}

void Log(int32_t level, const std::string& text) {
  if (const UclHost* host = ucl::embed::host) {
    host->log(host->user, level, text.c_str());
  }
}

// What the title a restarted process is to run was given, in the current folder.
std::filesystem::path LaunchData() {
  return xe::kernel::xam::kXamModuleLoaderDataFileName;
}

int32_t Run(const UclStart& start) {
  auto path = [](const char* utf8) { return xe::to_path(std::string_view(utf8)); };
  const std::filesystem::path data = path(start.data_dir);
  std::error_code error;
  // Xenia keeps LaunchData() there.
  std::filesystem::current_path(data, error);
  if (error) {
    Log(UCL_LOG_ERROR, "cannot use " + xe::path_to_utf8(data) + ": " + error.message());
    return 1;
  }

  // The highest priority of Xenia's settings, and never saved to its file.
  std::vector<std::string> arguments = {
      "ucl_x360",
      "--storage_root=" + xe::path_to_utf8(data),
      "--content_root=" + std::string(start.save_dir),
      "--log_file=" + xe::path_to_utf8(data / "logs" / "xenia.log"),
      "--hid=ucl",
      "--discord=false",
      "--fullscreen=false",
      "--logged_profile_slot_0_xuid=B13EBABEBABEBABE",  // (made at the first start)
  };
  if (!std::filesystem::exists(data / LaunchData())) {
    arguments.push_back("--target=" + std::string(start.title_path));
  }  // (else that file names what to start)
  std::vector<char*> argv;
  for (std::string& argument : arguments) {
    argv.push_back(argument.data());
  }
  int argc = int(argv.size());
  char** argv_data = argv.data();

  if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) {
    return 1;
  }
  // Neither this nor the app is ever destroyed: the title's threads still run when the user closes
  // the window (Xenia itself ends with quick_exit). UCL ends the process.
  auto* context = new xe::ui::Win32WindowedAppContext(ThisModule(), SW_SHOWNORMAL);
  if (!context->Initialize()) {
    return 1;
  }
  xe::ui::WindowedApp* app = xe::ui::GetWindowedAppCreator()(*context).release();
  cvar::ParseLaunchArguments(argc, argv_data, app->GetPositionalOptionsUsage(),
                             app->GetPositionalOptions());
  xe::InitializeWin32App("ucl_x360");
  {
    std::lock_guard lock(stop_mutex);
    if (stop_requested) {
      return 0;
    }
    running = context;
  }
  int32_t result = 1;
  if (app->OnInitialize()) {
    result = context->RunMainMessageLoop();
  } else {
    Log(UCL_LOG_ERROR, "Xenia did not start, see logs/xenia.log");
  }
  {
    std::lock_guard lock(stop_mutex);
    running = nullptr;
  }
  app->InvokeOnDestroy();
  if (result == 0 && std::filesystem::exists(data / LaunchData())) {
    return UCL_CORE_AGAIN;
  }
  return result;
}

}  // namespace

void ucl::embed::LeaveTitle(xe::ui::Window* window) {
  if (!host || !window) {
    return;
  }
  window->app_context().RequestDeferredQuit();
  for (;;) {
    Sleep(INFINITE);
  }
}

extern "C" {

UCL_CORE_EXPORT uint32_t ucl_core_abi(void) { return UCL_CORE_ABI; }

UCL_CORE_EXPORT const char* ucl_core_name(void) {
  return "Xenia Canary " XE_BUILD_COMMIT_SHORT;
}

UCL_CORE_EXPORT int32_t ucl_core_run(const UclHost* host, const UclStart* start) {
  if (host->size < sizeof(UclHost) || start->size < sizeof(UclStart)) {
    return 1;
  }
  // Copied: Xenia's threads outlive this call.
  static UclHost kept_host;
  kept_host = *host;
  ucl::embed::parent_window = start->window;
  ucl::embed::host = &kept_host;
  return Run(*start);
}

UCL_CORE_EXPORT void ucl_core_stop(void) {
  std::lock_guard lock(stop_mutex);
  stop_requested = true;
  if (running) {
    running->RequestDeferredQuit();
  }
}

}  // extern "C"
