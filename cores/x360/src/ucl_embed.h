// What the patched parts of Xenia ask of UCL. Everything is empty when Xenia runs on its own.
#ifndef UCL_EMBED_H
#define UCL_EMBED_H

#include <memory>

#include "ucl_core.h"

namespace xe {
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
}  // namespace ucl

#endif
