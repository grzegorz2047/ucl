// Which data that shaders export to memory the CPU has to get a copy of.
//
// Exported data is only in the GPU's copy of the guest's memory unless it is read back, which costs a
// wait for the GPU. When the CPU writes elsewhere in the same page, the page is copied to the GPU again
// and the exported data in it is gone. This finds out when that happens; from then on the exports of the
// same shader, and those to the same page, are to be read back.
//
// After TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), its fix 48 (MIT, Copyright (c)
// 2026 Xbox360PS5 contributors): Call of Duty: Black Ops draws its characters from such data.
#ifndef UCL_GPU_EXPORT_LOSS_H_
#define UCL_GPU_EXPORT_LOSS_H_

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ucl {
namespace gpu {

// Used on the GPU's thread alone. Pages are counted from 0, and `last` is included.
class ExportLoss {
 public:
  // More shaders than any title was seen to need; the list is searched for each draw that exports.
  static constexpr size_t kMostShaders = 32;

  void Resize(uint32_t pages) {
    pages_.assign(pages, Page());
    shaders_.clear();
  }

  bool ReadBackNeeded(uint32_t first, uint32_t last, uint64_t shader) const {
    if (std::find(shaders_.begin(), shaders_.end(), shader) != shaders_.end()) {
      return true;
    }
    for (uint32_t n = first; n <= last && n < pages_.size(); ++n) {
      if (pages_[n].lost_before) {
        return true;
      }
    }
    return false;
  }

  // `shader` has exported to these pages.
  void Exported(uint32_t first, uint32_t last, uint64_t shader, bool read_back) {
    for (uint32_t n = first; n <= last && n < pages_.size(); ++n) {
      pages_[n].gpu_only = !read_back;
      pages_[n].shader = shader;
    }
  }

  // The CPU's data has replaced these pages. How many had data that only the GPU had.
  uint32_t Uploaded(uint32_t first, uint32_t last) {
    uint32_t lost = 0;
    for (uint32_t n = first; n <= last && n < pages_.size(); ++n) {
      Page& page = pages_[n];
      if (!page.gpu_only) {
        continue;
      }
      ++lost;
      page.gpu_only = false;
      page.lost_before = true;
      if (shaders_.size() < kMostShaders &&
          std::find(shaders_.begin(), shaders_.end(), page.shader) == shaders_.end()) {
        shaders_.push_back(page.shader);
      }
    }
    return lost;
  }

 private:
  struct Page {
    uint64_t shader = 0;
    bool gpu_only = false;
    bool lost_before = false;
  };
  std::vector<Page> pages_;
  std::vector<uint64_t> shaders_;
};

}  // namespace gpu
}  // namespace ucl

#endif  // UCL_GPU_EXPORT_LOSS_H_
