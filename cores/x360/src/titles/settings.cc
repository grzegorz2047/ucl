// Gives Xenia the settings of settings.h for the title that runs.
#include "titles/settings.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "third_party/tomlplusplus/include/toml++/toml.hpp"
#include "ucl_embed.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

namespace ucl {
namespace titles {

namespace {

uint32_t flags = 0;
// Xenia's own values, by name.
std::map<std::string, std::string> defaults;

cvar::IConfigVar* Find(const char* name) {
  if (!cvar::ConfigVars) {
    return nullptr;
  }
  const auto found = cvar::ConfigVars->find(name);
  return found == cvar::ConfigVars->end() ? nullptr : found->second;
}

}  // namespace

void PrepareSettings(uint32_t title_id) {
  flags = SettingsOf(title_id);
  for (const Setting& setting : kSettings) {
    if (cvar::IConfigVar* var = flags & setting.flag ? Find(setting.name) : nullptr) {
      defaults[setting.name] = var->config_value();
    }
  }
}

void ApplySettings() {
  std::string applied;
  for (const Setting& setting : kSettings) {
    cvar::IConfigVar* var = flags & setting.flag ? Find(setting.name) : nullptr;
    if (!var) {
      continue;
    }
    if (var->config_value() != defaults[setting.name]) {
      XELOGI("UCL: {} stays as set by the user, {} is recommended for this title", setting.name,
             setting.value);
      continue;
    }
    // As a setting of this title only: over the default, never saved, and under what
    // config/<title ID>.config.toml says.
    const bool is_true = !std::strcmp(setting.value, "true");
    if (is_true || !std::strcmp(setting.value, "false")) {
      const toml::value<bool> value(is_true);
      var->LoadGameConfigValue(&value);
    } else if (!setting.value[std::strspn(setting.value, "0123456789")]) {
      const toml::value<int64_t> value(std::atoll(setting.value));
      var->LoadGameConfigValue(&value);
    } else {
      const toml::value<std::string> value{std::string(setting.value)};
      var->LoadGameConfigValue(&value);
    }
    applied += std::string(applied.empty() ? "" : ", ") + setting.name + " = " + setting.value;
  }
  if (!applied.empty()) {
    XELOGI("UCL: settings for this title: {}", applied);
    if (const UclHost* host = embed::host) {
      host->log(host->user, UCL_LOG_INFO, ("settings for this title: " + applied).c_str());
    }
  }
}

}  // namespace titles
}  // namespace ucl
