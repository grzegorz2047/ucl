/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Xenia Canary. All rights reserved.                          *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// The Kinect's microphones for the title (microphone.h).
//
// Ported from TrinityX360 v1.0.10, fix 178
// (https://github.com/grzegorz2047/TrinityX360).

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>

#include "kinect/kinect.h"
#include "kinect/microphone.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/processor.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_private.h"
#include "xenia/kernel/xevent.h"
#include "xenia/kernel/xthread.h"
#include "xenia/xbox.h"

DEFINE_bool(kinect_microphone, true,
            "Titles that need Kinect find its microphones, which hear nothing. "
            "Off: there are none.",
            "Kinect");

namespace ucl {
namespace kinect {
namespace {

using namespace xe;
using xe::kernel::KernelState;
using xe::kernel::object_ref;
using xe::kernel::XEvent;
using xe::kernel::XHostThread;
using xe::kernel::XObject;

class TitleMemory {
 public:
  explicit TitleMemory(Memory* memory) : memory_(memory) {}

  bool Read(uint32_t address, uint32_t* word) {
    if ((address & 3) || !Accessible(memory_, address, 4, false)) {
      return false;
    }
    *word = load_and_swap<uint32_t>(memory_->TranslateVirtual(address));
    return true;
  }
  bool Writable(uint32_t address, uint32_t size) {
    return Accessible(memory_, address, size, true);
  }
  void Clear(uint32_t address, uint32_t size) {
    std::memset(memory_->TranslateVirtual(address), 0, size);
  }
  void Write16(uint32_t address, uint16_t value) {
    store_and_swap<uint16_t>(memory_->TranslateVirtual(address), value);
  }

 private:
  Memory* memory_;
};

SoundRequests g_requests;

uint32_t CurrentTic() {
  static const auto start = std::chrono::steady_clock::now();
  return TicAt(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - start)
                   .count());
}

// Calls the function of the title's audio library with every tic.
struct Pump {
  Pump(KernelState* kernel, uint32_t callback, uint32_t context)
      : kernel(kernel), callback(callback), context(context) {}

  void Work() {
    // A library that was not called for longer starts anew by itself.
    constexpr uint32_t kMostLate = 6;
    auto* thread_state = xe::kernel::XThread::GetCurrentThread()->thread_state();
    TitleMemory memory(kernel->memory());
    bool said = false;
    while (running) {
      const uint32_t now = CurrentTic();
      if (now == tic) {
        xe::threading::Sleep(std::chrono::milliseconds(1));
        continue;
      }
      if (now - tic > kMostLate) {
        tic = now - kMostLate;
      }
      while (running && tic != now) {
        ++tic;
        if (const auto done = g_requests.Take(tic)) {
          FillWithSilence(memory, done->request, BlockSequence(tic));
          if (auto event = XObject::GetNativeObject<XEvent>(
                  kernel, kernel->memory()->TranslateVirtual(done->event))) {
            event->Set(0, false);
          }
          if (!said) {
            said = true;
            XELOGI("Kinect: the title records (silence)");
          }
        }
        uint64_t args[] = {context};
        kernel->processor()->Execute(thread_state, callback, args,
                                     xe::countof(args));
      }
    }
  }

  KernelState* const kernel;
  const uint32_t callback, context;
  std::atomic<uint32_t> tic{CurrentTic()};
  std::atomic<bool> running{true};
  object_ref<XHostThread> thread;
};

std::mutex g_pump_mutex;
std::shared_ptr<Pump> g_pump;

std::shared_ptr<Pump> TakePump() {
  std::lock_guard lock(g_pump_mutex);
  auto pump = std::move(g_pump);
  g_pump = nullptr;
  if (pump) {
    pump->running = false;
  }
  g_requests.Clear();
  return pump;
}

}  // namespace

bool HasMicrophones(KernelState* kernel) {
  return cvars::kinect_microphone && NeedsKinect(kernel);
}

bool Record(KernelState* kernel, uint32_t request, uint32_t event) {
  TitleMemory memory(kernel->memory());
  return memory.Writable(event, 0x10) && ValidRequest(memory, request) &&
         g_requests.Add({request, event});
}

void StopRecording() {
  if (const auto pump = TakePump()) {
    uint64_t timeout = static_cast<uint64_t>(-10000000);  // a second
    pump->thread->Wait(0, 0, 0, &timeout);
  }
}

}  // namespace kinect
}  // namespace ucl

namespace xe {
namespace kernel {
namespace xboxkrnl {

dword_result_t XAudioRegisterRenderDriverMECClient_entry(
    lpdword_t callback_ptr, lpdword_t handle_ptr) {
  using namespace ucl::kinect;
  if (!HasMicrophones(kernel_state())) {
    return X_E_DEVICE_NOT_CONNECTED;
  }
  if (!callback_ptr || !callback_ptr[0]) {
    return X_E_INVALIDARG;
  }
  TakePump();
  auto pump =
      std::make_shared<Pump>(kernel_state(), callback_ptr[0], callback_ptr[1]);
  pump->thread = object_ref<XHostThread>(new XHostThread(
      kernel_state(), 128 * 1024, 0,
      [pump = pump.get(), keep = std::weak_ptr<Pump>(pump)]() {
        if (const auto alive = keep.lock()) {
          pump->Work();
        }
        return 0;
      },
      kernel_state()->GetTitleProcess()));
  pump->thread->set_name("Kinect Microphones");
  {
    std::lock_guard lock(g_pump_mutex);
    g_pump = pump;
  }
  if (XFAILED(pump->thread->Create())) {
    TakePump();
    return X_E_FAIL;
  }
  if (handle_ptr) {
    *handle_ptr = 0x4D454301;
  }
  return X_E_SUCCESS;
}
DECLARE_XBOXKRNL_EXPORT1(XAudioRegisterRenderDriverMECClient, kAudio, kSketchy);

dword_result_t XAudioUnregisterRenderDriverMECClient_entry(dword_t handle) {
  // Not waited for: this may be a call from it.
  ucl::kinect::TakePump();
  return X_E_SUCCESS;
}
DECLARE_XBOXKRNL_EXPORT1(XAudioUnregisterRenderDriverMECClient, kAudio,
                         kSketchy);

dword_result_t XAudioGetRenderDriverTic_entry() {
  std::lock_guard lock(ucl::kinect::g_pump_mutex);
  return ucl::kinect::g_pump ? ucl::kinect::g_pump->tic.load()
                             : ucl::kinect::CurrentTic();
}
DECLARE_XBOXKRNL_EXPORT2(XAudioGetRenderDriverTic, kAudio, kSketchy,
                         kHighFrequency);

// What the speakers played, for the library to take it out of the recording.
dword_result_t XAudioCaptureRenderDriverFrame_entry(dword_t handle,
                                                    dword_t buffer) {
  ucl::kinect::TitleMemory memory(kernel_memory());
  if (!memory.Writable(buffer, ucl::kinect::kSpeakerFrameBytes)) {
    return X_E_INVALIDARG;
  }
  memory.Clear(buffer, ucl::kinect::kSpeakerFrameBytes);
  return X_E_SUCCESS;
}
DECLARE_XBOXKRNL_EXPORT2(XAudioCaptureRenderDriverFrame, kAudio, kSketchy,
                         kHighFrequency);

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

DECLARE_XBOXKRNL_EMPTY_REGISTER_EXPORTS(KinectMicrophone);
