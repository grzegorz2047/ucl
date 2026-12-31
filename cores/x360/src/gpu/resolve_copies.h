// Which copy of a picture the GPU drew a title gets when it reads one back without waiting.
//
// Each picture (address and length) has a few buffers. Every time the title resolves it, one buffer
// takes the new copy, which the GPU finishes later, and the title gets the newest finished copy of an
// earlier frame. Three rules come from TrinityX360 v1.0.10
// (https://github.com/grzegorz2047/TrinityX360), its fixes 35, 91 and 233, where the titles that
// need them were found; the code is new:
//
// - Only a copy the GPU has finished is given.
// - A picture resolved several times in a frame holds another pass each time. The title gets the
//   earlier copy of the same pass, never of another.
// - Only a picture resolved in most frames may be late. One that is drawn now and then (a portrait,
//   a costume, the picture of a saved game) has nothing to do with the one before it. For the same
//   reason no copy is given that is older than a few frames.
#ifndef UCL_GPU_RESOLVE_COPIES_H
#define UCL_GPU_RESOLVE_COPIES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>

namespace ucl {
namespace gpu {

class ResolveCopies {
 public:
  static constexpr uint32_t kMaxCopies = 32;

  struct Choice {
    // The buffer with the copy to give, or -1.
    int32_t read;
    // The buffer for the new copy.
    uint32_t write;
    // Resolved in most of the recent frames.
    bool steady;
  };

  // For a resolve in `frame` of a picture of `size` bytes; frames only grow. The GPU has finished
  // the submissions up to `completed`. `busy` is a buffer that is still needed, or anything from
  // kMaxCopies on. The new copy will be in `submission`.
  Choice Choose(uint64_t frame, uint64_t submission, uint64_t completed, uint32_t size,
                uint32_t busy) {
    if (!resolved_ || frame != last_frame_) {
      const float frames = resolved_ ? float(frame - last_frame_) : 0.0f;
      presence_ = presence_ * std::pow(1.0f - kRate, frames) + kRate;
      pass_ = 0;
    }
    resolved_ = true;
    last_frame_ = frame;
    most_passes_ = std::max(most_passes_, ++pass_);

    int32_t read = -1;
    for (uint32_t i = 0; i < kMaxCopies; ++i) {
      const Copy& copy = copies_[i];
      if (i != busy && copy.order && copy.pass == pass_ && copy.frame < frame &&
          frame - copy.frame <= kOldest && copy.submission <= completed && (read < 0 || copy.order > copies_[read].order)) {
        read = int32_t(i);
      }
    }
    const uint32_t write = ChooseWrite(completed, size, busy, read);
    copies_[write] = {++order_, submission, frame, pass_};
    return {read, write, presence_ >= kSteady};
  }

  // The buffer has something else now.
  void Forget(uint32_t index) { copies_[index] = {}; }

 private:
  // The average over about 512 frames of "resolved in this frame", and what counts as most. One
  // that is resolved in every frame gets there after about 260.
  static constexpr float kRate = 1.0f / 512.0f;
  static constexpr float kSteady = 0.4f;
  // The GPU is up to three frames behind.
  static constexpr uint32_t kFrames = 4;
  static constexpr uint32_t kOldest = 8;
  static constexpr uint32_t kMaxBytes = 64 * 1024 * 1024;

  struct Copy {
    uint64_t order = 0;  // 0: none
    uint64_t submission = 0;
    uint64_t frame = 0;
    uint32_t pass = 0;
  };

  uint32_t ChooseWrite(uint64_t completed, uint32_t size, uint32_t busy, int32_t read) const {
    const uint32_t count =
        std::clamp(std::min(most_passes_ * kFrames, kMaxBytes / std::max(size, 1u)), kFrames,
                   kMaxCopies);
    // One a newer finished copy has replaced, one never used, the oldest.
    int32_t replaced = -1, unused = -1, oldest = -1;
    const auto older = [&](uint32_t i, int32_t than) {
      return than < 0 || copies_[i].order < copies_[than].order;
    };
    for (uint32_t i = 0; i < count; ++i) {
      if (i == busy || int32_t(i) == read) {
        continue;
      }
      if (!copies_[i].order) {
        unused = unused < 0 ? int32_t(i) : unused;
        continue;
      }
      if (older(i, replaced) && IsReplaced(copies_[i], completed)) {
        replaced = int32_t(i);
      }
      if (older(i, oldest)) {
        oldest = int32_t(i);
      }
    }
    return uint32_t(replaced >= 0 ? replaced : unused >= 0 ? unused : oldest);
  }

  bool IsReplaced(const Copy& copy, uint64_t completed) const {
    return std::any_of(std::begin(copies_), std::end(copies_), [&](const Copy& other) {
      return other.order > copy.order && other.pass == copy.pass && other.submission <= completed;
    });
  }

  Copy copies_[kMaxCopies];
  uint64_t order_ = 0;
  bool resolved_ = false;
  uint64_t last_frame_ = 0;
  float presence_ = 0;
  uint32_t pass_ = 0, most_passes_ = 1;
};

}  // namespace gpu
}  // namespace ucl

#endif
