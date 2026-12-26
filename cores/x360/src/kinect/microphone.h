// The Kinect's microphones, which hear nothing. A title that needs Kinect knows no Kinect without
// them: Harry Potter for Kinect shows "Kinect required" for as long as it cannot record.
//
// The title's audio library hands over requests, each with an event, and has its own function called
// 187.5 times a second by the sound driver (a "tic": 256 samples at 48 kHz). At every third tic the
// oldest request comes back with 16 ms of sound.
//
// Ported from TrinityX360 v1.0.10, fix 178, include/xbox360ps5/virtual_mic.hpp (MIT,
// https://github.com/grzegorz2047/TrinityX360).
#ifndef UCL_KINECT_MICROPHONE_H_
#define UCL_KINECT_MICROPHONE_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>

namespace ucl {
namespace kinect {

constexpr uint64_t kTicNanoseconds = 16000000 / 3;
constexpr uint32_t kTicsPerBlock = 3;
// What the speakers played in a tic: 256 samples of 6 channels.
constexpr uint32_t kSpeakerFrameBytes = 256 * 6 * 4;

inline uint32_t TicAt(uint64_t nanoseconds) {
  return uint32_t(nanoseconds / kTicNanoseconds);
}
inline uint64_t TicStart(uint32_t tic) { return tic * kTicNanoseconds; }

// The library counts in 16 bits.
inline bool BlockEnds(uint32_t tic) {
  return (tic & 0xFFFF) % kTicsPerBlock == 0;
}
// A block has the number of the tic it started with.
inline uint16_t BlockSequence(uint32_t tic) {
  return uint16_t(tic - kTicsPerBlock);
}

// A request, in words: its size, 5 buffers (all together, then each of the 4 microphones), at 0x18
// their sizes, at 0x40 the block's number (16 bits), at 0x44 where the sound came from.
constexpr uint32_t kRequestBytes = 0x68;
constexpr uint32_t kRequestBuffers = 5;
constexpr uint32_t kLargestBuffer = 0x10000;

// memory: Read(address, &word), Writable(address, size), Clear(address, size) and Write16(address,
// value), in the title's byte order.
template <typename Memory>
bool ValidRequest(Memory& memory, uint32_t request) {
  uint32_t size = 0;
  if (!memory.Read(request, &size) || size != kRequestBytes ||
      !memory.Writable(request, kRequestBytes)) {
    return false;
  }
  for (uint32_t n = 0; n < kRequestBuffers; ++n) {
    uint32_t buffer = 0, bytes = 0;
    if (!memory.Read(request + 0x04 + 4 * n, &buffer) ||
        !memory.Read(request + 0x18 + 4 * n, &bytes) ||
        bytes > kLargestBuffer || !memory.Writable(buffer, bytes)) {
      return false;
    }
  }
  return true;
}

// The request may have changed since it was handed over.
template <typename Memory>
void FillWithSilence(Memory& memory, uint32_t request, uint16_t sequence) {
  if (!ValidRequest(memory, request)) {
    return;
  }
  for (uint32_t n = 0; n < kRequestBuffers; ++n) {
    uint32_t buffer = 0, bytes = 0;
    if (memory.Read(request + 0x04 + 4 * n, &buffer) &&
        memory.Read(request + 0x18 + 4 * n, &bytes)) {
      memory.Clear(buffer, bytes);
    }
  }
  memory.Write16(request + 0x40, sequence);
  memory.Clear(request + 0x44, 8);
}

struct SoundRequest {
  uint32_t request = 0;
  uint32_t event = 0;
};

class SoundRequests {
 public:
  bool Add(SoundRequest request) {
    std::lock_guard lock(mutex_);
    if (requests_.size() >= kMost) {
      return false;
    }
    requests_.push_back(request);
    return true;
  }
  // The one that is done at this tic.
  std::optional<SoundRequest> Take(uint32_t tic) {
    std::lock_guard lock(mutex_);
    if (!BlockEnds(tic) || requests_.empty()) {
      return std::nullopt;
    }
    const SoundRequest request = requests_.front();
    requests_.pop_front();
    return request;
  }
  void Clear() {
    std::lock_guard lock(mutex_);
    requests_.clear();
  }

 private:
  static constexpr size_t kMost = 8;
  std::mutex mutex_;
  std::deque<SoundRequest> requests_;
};

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_MICROPHONE_H_
