/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Xenia Canary. All rights reserved.                          *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// The virtual Kinect: the camera device, and the title's own functions that UCL answers.
//
// A title brings its Kinect library with it. The library reads depth pictures from the camera and
// finds the player in them on the GPU, in a way Xenia does not support. So the title gets pictures
// drawn from the pose, which its library reads as from a real sensor, and its function for the next
// skeleton is replaced by one that gives the pose itself.
//
// Ported from TrinityX360 v1.0.10, xboxkrnl_pscam.cc and include/xbox360ps5
// (https://github.com/grzegorz2047/TrinityX360). The requests of the camera are from Xenia Canary
// pull request 1274 by knuckleslee (BSD-3-Clause), its calibration values from libfreenect,
// src/registration.c (Apache-2.0).

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "kinect/body.h"
#include "kinect/camera_picture.h"
#include "kinect/kinect.h"
#include "kinect/picture.h"
#include "kinect/player.h"
#include "kinect/stand_in.h"
#include "third_party/stb/stb_image.h"
#include "ucl_embed.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/raw_module.h"
#include "xenia/cpu/xex_module.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xam/xam_private.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_private.h"
#include "xenia/kernel/xthread.h"
#include "xenia/ui/imgui_host_notification.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"
#include "xenia/xbox.h"

DEFINE_bool(kinect_with_controller, false,
            "Use the phone as Kinect in titles that can also be played with a "
            "controller.",
            "Kinect");
DECLARE_string(draw_resolution_scale_native_passes);
DEFINE_bool(kinect_camera_picture, false,
            "Show the title what the phone's camera sees, if the phone sends "
            "it, and not a drawn figure. The title may keep pictures.",
            "Kinect");

namespace ucl {
namespace kinect {
namespace {

using namespace xe;
using xe::kernel::KernelState;
using xe::kernel::object_ref;
using xe::kernel::XHostThread;

// Makes a range writable for its lifetime.
class WriteAccess {
 public:
  WriteAccess(Memory* memory, uint32_t address, size_t size) {
    for (uint64_t at = address; at < uint64_t(address) + size;
         at = (at & ~uint64_t(4095)) + 4096) {
      auto* heap = memory->LookupHeap(uint32_t(at));
      uint32_t protect = 0;
      if (heap && heap->QueryProtect(uint32_t(at), &protect) &&
          !(protect & kMemoryProtectWrite) &&
          heap->Protect(uint32_t(at), 1, protect | kMemoryProtectWrite)) {
        pages_.push_back({heap, uint32_t(at), protect});
      }
    }
  }
  ~WriteAccess() {
    for (const Page& page : pages_) {
      page.heap->Protect(page.address, 1, page.protect);
    }
  }
  WriteAccess(const WriteAccess&) = delete;
  WriteAccess& operator=(const WriteAccess&) = delete;

 private:
  struct Page {
    BaseHeap* heap;
    uint32_t address, protect;
  };
  std::vector<Page> pages_;
};

cpu::XexModule* Executable(KernelState* kernel) {
  auto module = kernel->GetExecutableModule();
  return module ? module->xex_module() : nullptr;
}

// What the executable says of the system; nothing without UCL.
uint32_t SystemFlags(KernelState* kernel) {
  auto* xex = Executable(kernel);
  uint32_t flags = 0;
  if (!embed::host || !xex ||
      !xex->GetOptHeader(XEX_HEADER_SYSTEM_FLAGS_32, &flags)) {
    return 0;
  }
  return flags;
}

Code ExecutableCode(KernelState* kernel) {
  auto* xex = Executable(kernel);
  if (!xex ||
      !Accessible(kernel->memory(), xex->base_address(), xex->image_size(),
                  false)) {
    return {};
  }
  return {kernel->memory()->TranslateVirtual(xex->base_address()),
          xex->image_size(), xex->base_address()};
}

uint32_t SignedIn(KernelState* kernel) {
  uint32_t mask = 0;
  for (uint32_t slot = 0; slot < XUserMaxUserCount; ++slot) {
    if (kernel->xam_state()->IsUserSignedIn(slot)) {
      mask |= 1u << slot;
    }
  }
  return mask;
}

// The phone's latest pose, from UCL.
Frame PhonePose(Clock::time_point now) {
  Frame frame;
  UclPose pose = {};
  if (!embed::host || !embed::host->pose(embed::host->user, &pose)) {
    return frame;
  }
  for (size_t n = 0; n < frame.joints.size(); ++n) {
    const float* joint = pose.joints[n];
    frame.joints[n] = {joint[0], joint[1], joint[2], joint[3]};
  }
  const std::chrono::milliseconds age(pose.age_ms);
  frame.sequence = pose.sequence;
  frame.session = pose.session;
  frame.tracked = pose.tracked && age <= kPoseLifetime;
  frame.received = now - age;
  return frame;
}

bool BothSticksPressed() {
  constexpr uint16_t kSticks = 0x40 | 0x80;
  for (uint32_t index = 0; embed::host && index < 4; ++index) {
    UclPad pad = {};
    embed::host->pad(embed::host->user, index, &pad);
    if (pad.connected && (pad.buttons & kSticks) == kSticks) {
      return true;
    }
  }
  return false;
}

// --- The camera ---

enum class CameraRequest : uint32_t {
  kGetState = 0,
  kStop = 2,
  kReadFrame = 5,
  kVersion = 13,
  kRegistration = 14,
  kTimeSync = 15,
  kDepthTable = 24,
  kTiming = 25,
  kConfigure = 27,
  kUnknown33 = 33,
  kSetControls = 35,
  kGetControls = 36,
};

struct X_PSCAM_REQUEST {
  be<uint32_t> code;
  be<uint32_t> unknown_04[3];
  be<uint32_t> context;
  // Called with (request, status, bytes). 0 or -1: none.
  be<uint32_t> completion_routine;
};
static_assert_size(X_PSCAM_REQUEST, 0x18);

struct X_PSCAM_STATE_REQUEST {
  be<uint32_t> code;
  be<uint32_t> state;
};
static_assert_size(X_PSCAM_STATE_REQUEST, 0x8);

struct X_PSCAM_READ_FRAME_REQUEST {
  X_PSCAM_REQUEST header;
  be<uint32_t> stream;  // 2 color, 4 depth
  be<uint32_t> buffer_ptr;
  be<uint32_t> buffer_size;
  be<uint32_t> unknown_24;
  be<uint32_t> frame_counter_ptr;
  // Color frames only.
  uint8_t settings_generation;
  uint8_t unknown_2D[3];
};
static_assert_size(X_PSCAM_READ_FRAME_REQUEST, 0x30);

struct X_PSCAM_CONTROLS_REQUEST {
  X_PSCAM_REQUEST header;
  be<uint32_t> settings_generation;
};
static_assert_size(X_PSCAM_CONTROLS_REQUEST, 0x1C);

struct X_PSCAM_VERSION_REQUEST {
  be<uint32_t> code;
  uint8_t major;
  uint8_t minor;
  uint8_t unknown_06[2];
};
static_assert_size(X_PSCAM_VERSION_REQUEST, 0x8);

struct X_PSCAM_REGISTRATION_REQUEST {
  be<uint32_t> code;
  be<uint32_t> unknown_04;
  be<uint32_t> registration[29];
  uint8_t unknown_7C[0x100C];
  // How depth maps to the color picture, as in libfreenect's
  // freenect_init_depth_to_rgb.
  be<double> reference_distance;
  be<double> reference_pixel_size;
  be<uint16_t> frame_width;
  be<uint16_t> shift_to_depth_pixel_const;
  uint8_t unknown_109C[4];
  be<double> shift_to_depth_const_offset;
  be<double> dcmos_rcmos_distance;
};
static_assert_size(X_PSCAM_REGISTRATION_REQUEST, 0x10B0);

struct X_PSCAM_DEPTH_TABLE_REQUEST {
  be<uint32_t> code;
  be<uint32_t> unknown_04;
  be<uint32_t> table_ptr;
  be<uint32_t> entry_count;
};
static_assert_size(X_PSCAM_DEPTH_TABLE_REQUEST, 0x10);

struct X_PSCAM_TIMING_REQUEST {
  be<uint32_t> code;
  be<uint32_t> depth_frame_period;  // microseconds
  be<uint32_t> unknown_08[4];
  be<uint32_t> color_frame_period;  // microseconds
  be<uint32_t> unknown_1C[2];
  be<uint32_t> time_sync;  // 0: off
  be<uint32_t> unknown_28[5];
};
static_assert_size(X_PSCAM_TIMING_REQUEST, 0x3C);

size_t RequestSize(CameraRequest code) {
  switch (code) {
    case CameraRequest::kGetState:
      return sizeof(X_PSCAM_STATE_REQUEST);
    case CameraRequest::kReadFrame:
      return sizeof(X_PSCAM_READ_FRAME_REQUEST);
    case CameraRequest::kVersion:
      return sizeof(X_PSCAM_VERSION_REQUEST);
    case CameraRequest::kRegistration:
      return sizeof(X_PSCAM_REGISTRATION_REQUEST);
    case CameraRequest::kDepthTable:
      return sizeof(X_PSCAM_DEPTH_TABLE_REQUEST);
    case CameraRequest::kTiming:
      return sizeof(X_PSCAM_TIMING_REQUEST);
    case CameraRequest::kSetControls:
    case CameraRequest::kGetControls:
      return sizeof(X_PSCAM_CONTROLS_REQUEST);
    default:
      return sizeof(X_PSCAM_REQUEST);
  }
}

constexpr uint32_t kColorStream = 2, kDepthStream = 4;
constexpr std::chrono::milliseconds kFramePeriod{33};

struct Title;

class Camera {
 public:
  Camera(KernelState* kernel, Title& title)
      : kernel_(kernel), memory_(kernel->memory()), title_(title) {}
  ~Camera() { Close(); }

  bool Open() {
    worker_ = object_ref<XHostThread>(new XHostThread(
        kernel_, 128 * 1024, 0,
        [this]() {
          Work();
          return 0;
        },
        kernel_->GetSystemProcess()));
    worker_->set_can_debugger_suspend(true);
    worker_->set_name("Kinect Camera");
    if (XFAILED(worker_->Create())) {
      worker_.reset();
      return false;
    }
    return true;
  }

  // For good.
  void Close() {
    running_ = false;
    wake_->Set();
    if (worker_) {
      worker_->Wait(0, 0, 0, nullptr);
      worker_.reset();
    }
  }

  // The number of the last depth picture the title got; 0: none yet.
  uint32_t last_depth() const { return last_depth_; }

  X_STATUS Request(uint32_t request_ptr) {
    if (!running_) {
      return X_STATUS_UNSUCCESSFUL;
    }
    if (!Accessible(memory_, request_ptr, sizeof(uint32_t) * 2, false)) {
      return X_STATUS_INVALID_PARAMETER;
    }
    const auto code = CameraRequest(uint32_t(*Guest<be<uint32_t>>(request_ptr)));
    // Readable is enough: Kinect Sports Season Two has its requests on a page that is read-only
    // while it loads, and the console's driver writes to it regardless.
    if (!Accessible(memory_, request_ptr, RequestSize(code), false)) {
      return X_STATUS_INVALID_PARAMETER;
    }
    switch (code) {
      // These have their data where the others have the completion routine.
      case CameraRequest::kGetState:
      case CameraRequest::kVersion:
      case CameraRequest::kRegistration:
      case CameraRequest::kDepthTable:
      case CameraRequest::kTiming:
        return Answer(code, request_ptr);
      default:
        break;
    }

    Pending pending;
    pending.request_ptr = request_ptr;
    pending.routine = Guest<X_PSCAM_REQUEST>(request_ptr)->completion_routine;
    if (pending.routine == UINT32_MAX) {
      pending.routine = 0;
    }
    if (pending.routine && ((pending.routine & 3) ||
                            !Accessible(memory_, pending.routine, 4, false))) {
      return X_STATUS_INVALID_PARAMETER;
    }
    if (code == CameraRequest::kReadFrame) {
      return QueueRead(pending);
    }

    pending.status = Answer(code, request_ptr);
    {
      std::lock_guard lock(mutex_);
      if (code == CameraRequest::kSetControls) {
        pending.generation = requested_generation_;
      }
      if (code == CameraRequest::kStop) {
        ++stops_;
        reading_ = false;
        for (auto* reads : {&depth_reads_, &color_reads_}) {
          for (Pending& read : *reads) {
            read.status = X_STATUS_UNSUCCESSFUL;
            completions_.push_back(read);
          }
          reads->clear();
        }
      }
      completions_.push_back(pending);
    }
    wake_->Set();
    return pending.routine ? X_STATUS_PENDING : pending.status;
  }

 private:
  struct Pending {
    uint32_t request_ptr = 0;
    // Read when the request came: the title may use its memory again. 0: none.
    uint32_t routine = 0;
    X_STATUS status = X_STATUS_SUCCESS;
    uint32_t bytes = 0;
    // Not 0: color pictures carry this once the request is complete.
    uint8_t generation = 0;
  };

  template <typename T>
  T* Guest(uint32_t address) const {
    return memory_->TranslateVirtual<T*>(address);
  }

  X_STATUS QueueRead(const Pending& pending) {
    auto* read = Guest<X_PSCAM_READ_FRAME_REQUEST>(pending.request_ptr);
    const uint32_t stream = read->stream, counter_ptr = read->frame_counter_ptr;
    if (!pending.routine ||
        (stream != kDepthStream && stream != kColorStream) ||
        (counter_ptr && !Accessible(memory_, counter_ptr, 4, true))) {
      return X_STATUS_INVALID_PARAMETER;
    }
    {
      std::lock_guard lock(mutex_);
      if (depth_reads_.size() + color_reads_.size() >= 16) {
        return X_STATUS_INSUFFICIENT_RESOURCES;
      }
      (stream == kDepthStream ? depth_reads_ : color_reads_).push_back(pending);
      reading_ = true;
      last_read_ = Clock::now();
    }
    wake_->Set();
    return X_STATUS_PENDING;
  }

  // The requests that need no picture.
  X_STATUS Answer(CameraRequest code, uint32_t request_ptr) {
    const WriteAccess access(memory_, request_ptr, RequestSize(code));
    switch (code) {
      case CameraRequest::kGetState: {
        // Streaming only while the title reads: the library skips setting the camera up when it is.
        std::lock_guard lock(mutex_);
        const bool streaming =
            reading_ && (!depth_reads_.empty() || !color_reads_.empty() ||
                         Clock::now() - last_read_ <= std::chrono::seconds(1));
        Guest<X_PSCAM_STATE_REQUEST>(request_ptr)->state = streaming ? 2 : 4;
        return X_STATUS_SUCCESS;
      }
      case CameraRequest::kVersion: {
        // 5.1 or later has kRegistration.
        auto* version = Guest<X_PSCAM_VERSION_REQUEST>(request_ptr);
        version->major = 5;
        version->minor = 1;
        return X_STATUS_SUCCESS;
      }
      case CameraRequest::kRegistration: {
        // The color camera sees what the depth camera sees.
        auto* data = Guest<X_PSCAM_REGISTRATION_REQUEST>(request_ptr);
        std::memset(data->registration, 0,
                    sizeof(*data) - offsetof(X_PSCAM_REGISTRATION_REQUEST,
                                             registration));
        data->reference_distance = 120.0;
        data->reference_pixel_size = 120.0 / (2 * 525);
        data->frame_width = uint16_t(kWidth);
        data->shift_to_depth_pixel_const = uint16_t(10);
        data->shift_to_depth_const_offset = 0.375;
        return X_STATUS_SUCCESS;
      }
      case CameraRequest::kDepthTable: {
        // From the values in DrawDepth to millimetres.
        auto* request = Guest<X_PSCAM_DEPTH_TABLE_REQUEST>(request_ptr);
        const uint32_t table_ptr = request->table_ptr;
        const uint32_t count = request->entry_count;
        if (count != 8192 || !Accessible(memory_, table_ptr, count * 2, true)) {
          return X_STATUS_INVALID_PARAMETER;
        }
        auto* table = Guest<be<uint16_t>>(table_ptr);
        for (uint32_t raw = 0; raw < count; ++raw) {
          table[raw] = uint16_t(raw < kNoDepth ? raw * 4 : 0);
        }
        return X_STATUS_SUCCESS;
      }
      case CameraRequest::kTiming: {
        auto* timing = Guest<X_PSCAM_TIMING_REQUEST>(request_ptr);
        std::memset(&timing->depth_frame_period, 0,
                    sizeof(*timing) - sizeof(timing->code));
        timing->depth_frame_period = 33333;
        timing->color_frame_period = 33333;
        return X_STATUS_SUCCESS;
      }
      case CameraRequest::kSetControls: {
        // The settings of the color camera change nothing here.
        std::lock_guard lock(mutex_);
        if (!++requested_generation_) {
          ++requested_generation_;
        }
        Guest<X_PSCAM_CONTROLS_REQUEST>(request_ptr)->settings_generation =
            requested_generation_;
        return X_STATUS_SUCCESS;
      }
      case CameraRequest::kStop:
      case CameraRequest::kConfigure:
      case CameraRequest::kUnknown33:
      case CameraRequest::kGetControls:
      case CameraRequest::kTimeSync:
        return X_STATUS_SUCCESS;
      default:
        XELOGE("Kinect: the camera does not know request {}", uint32_t(code));
        return X_STATUS_NOT_SUPPORTED;
    }
  }

  // false: there is no new picture yet.
  bool Read(Pending& read, bool depth);
  void Work();
  void Complete(const Pending& request);
  // Whether scaled_ has what the phone's camera sees.
  bool PhonePicture();

  KernelState* kernel_;
  Memory* memory_;
  Title& title_;
  object_ref<XHostThread> worker_;
  std::unique_ptr<xe::threading::Event> wake_ =
      xe::threading::Event::CreateAutoResetEvent(false);
  std::atomic<bool> running_{true};
  std::atomic<uint32_t> last_depth_{0};
  const Clock::time_point start_ = Clock::now();

  std::mutex mutex_;
  std::deque<Pending> completions_, depth_reads_, color_reads_;
  uint32_t stops_ = 0;
  bool reading_ = false;
  Clock::time_point last_read_{};
  uint8_t requested_generation_ = 0;

  // The worker's
  uint32_t last_color_ = 0;
  uint8_t generation_ = 0;
  std::vector<uint16_t> depth_;
  std::vector<uint8_t> figure_, jpeg_, scaled_;
  Clock::time_point picture_until_{};
  bool told_picture_ = false;
};

// --- The title ---

// Everything about the title that runs.
struct Title {
  explicit Title(KernelState* kernel)
      : kernel(kernel), camera(kernel, *this) {}

  KernelState* kernel;
  // Its skeleton function is replaced.
  bool bound = false;
  std::atomic<bool> camera_open{false};
  HandReach hand_reach;
  IdentityFunctions identity;
  std::atomic<uint32_t> identity_callback{0};

  Player player;

  std::mutex skeleton_mutex;
  const Clock::time_point start = Clock::now();
  int64_t delivered_period = -1;
  // The title has got a skeleton frame.
  std::atomic<bool> delivered{false};
  TrackingId tracking_id;
  // What the identity callback was last told.
  uint32_t told_callback = 0, told_body = 0, told_user = kNoUser;

  // Last: its thread uses the rest.
  Camera camera;

  Frame CurrentBody() {
    std::lock_guard lock(body_mutex_);
    const auto now = Clock::now();
    const Frame body =
        stand_in_.Apply(body_.Update(PhonePose(now), now), BothSticksPressed(), now);
    if (body.stand_in != standing_in_) {
      standing_in_ = body.stand_in;
      XELOGI("Kinect: {}", standing_in_ ? "both sticks are pressed, the last body is back"
                                        : "the last body is gone again");
    }
    if (body.tracked) {
      told_lost_ = false;
    } else if (!told_lost_ && delivered && stand_in_.Lost(now)) {
      told_lost_ = true;
      TellLost();
    }
    return body;
  }

 private:
  void TellLost() {
    auto* emulator = kernel->emulator();
    auto* window = emulator->display_window();
    auto* drawer = emulator->imgui_drawer();
    if (!window || !drawer) {
      return;
    }
    window->app_context().CallInUIThread([drawer] {
      new xe::ui::HostNotificationWindow(
          drawer, "The phone does not see you",
          "Step back until it sees all of you, or hold both sticks of a controller to go on.", 0);
    });
  }

  std::mutex body_mutex_;
  Body body_;
  StandIn stand_in_;
  bool standing_in_ = false, told_lost_ = false;
};

std::mutex g_title_mutex;
std::shared_ptr<Title> g_title;

std::shared_ptr<Title> CurrentTitle() {
  std::lock_guard lock(g_title_mutex);
  return g_title;
}

bool Camera::Read(Pending& read, bool depth) {
  const uint32_t number =
      uint32_t((Clock::now() - start_) / kFramePeriod) + 1;
  if (number == (depth ? last_depth_.load() : last_color_)) {
    return false;
  }
  if (depth) {
    last_depth_ = number;
  } else {
    last_color_ = number;
  }

  read.status = X_STATUS_INVALID_PARAMETER;
  if (!Accessible(memory_, read.request_ptr, sizeof(X_PSCAM_READ_FRAME_REQUEST),
                  false)) {
    return true;
  }
  auto* request = Guest<X_PSCAM_READ_FRAME_REQUEST>(read.request_ptr);
  const uint32_t size = request->buffer_size;
  // The library takes depth either way. Color is 8-bit, or 16-bit in Harry Potter for Kinect.
  const size_t bytes = depth ? size >= kDepthBytes ? kDepthBytes
                                                   : kPackedDepthBytes
                       : size == kUyvyBytes ? kUyvyBytes
                                            : kMosaicBytes;
  if (size < bytes || !Accessible(memory_, request->buffer_ptr, bytes, true)) {
    return true;
  }
  auto* out = Guest<uint8_t>(request->buffer_ptr);
  const Frame body = title_.CurrentBody();
  if (depth) {
    DrawDepth(body, depth_);
    bytes == kDepthBytes ? WordDepth(depth_, out) : PackDepth(depth_, out);
  } else if (PhonePicture()) {
    bytes == kUyvyBytes ? UyvyPicture(scaled_, out) : MosaicPicture(scaled_, out);
  } else {
    DrawFigure(body, figure_);
    bytes == kUyvyBytes ? UyvyFigure(figure_, out) : MosaicFigure(figure_, out);
  }
  if (!depth) {
    const WriteAccess access(memory_, read.request_ptr, sizeof(*request));
    request->settings_generation = generation_;
  }
  const uint32_t counter_ptr = request->frame_counter_ptr;
  if (counter_ptr && Accessible(memory_, counter_ptr, 4, true)) {
    *Guest<be<uint32_t>>(counter_ptr) = number;
  }
  read.status = X_STATUS_SUCCESS;
  read.bytes = uint32_t(bytes);
  return true;
}

bool Camera::PhonePicture() {
  if (!cvars::kinect_camera_picture || !embed::host || !embed::host->picture) {
    picture_until_ = {};
    return false;
  }
  const auto now = Clock::now();
  jpeg_.resize(UCL_PICTURE_MAX);
  const uint32_t size =
      embed::host->picture(embed::host->user, jpeg_.data(), uint32_t(jpeg_.size()));
  int width = 0, height = 0, channels = 0;
  // From the network: small, or not looked at.
  if (size && stbi_info_from_memory(jpeg_.data(), int(size), &width, &height, &channels) &&
      width <= kWidth && height <= kHeight) {
    if (uint8_t* rgb = stbi_load_from_memory(jpeg_.data(), int(size), &width, &height, &channels, 3)) {
      ScalePicture(rgb, width, height, scaled_);
      stbi_image_free(rgb);
      picture_until_ = now + kPictureLifetime;
      if (!told_picture_) {
        told_picture_ = true;
        XELOGI("Kinect: the title's colour camera shows what the phone sees");
      }
    }
  }
  return now < picture_until_;
}

void Camera::Complete(const Pending& request) {
  if (request.routine) {
    uint64_t args[] = {request.request_ptr, uint32_t(request.status),
                       request.bytes};
    kernel_->processor()->Execute(worker_->thread_state(), request.routine,
                                  args, xe::countof(args));
  }
  if (request.generation) {
    generation_ = request.generation;
  }
}

void Camera::Work() {
  while (running_) {
    xe::threading::Wait(wake_.get(), false, kFramePeriod / 4);
    std::deque<Pending> completions;
    // Taken out, so that a stop does not complete them as well.
    Pending reads[2];
    uint32_t stops;
    {
      std::lock_guard lock(mutex_);
      completions.swap(completions_);
      stops = stops_;
      for (int n = 0; n < 2; ++n) {
        auto& queue = n ? color_reads_ : depth_reads_;
        if (!queue.empty()) {
          reads[n] = queue.front();
          queue.pop_front();
        }
      }
    }
    for (const Pending& request : completions) {
      Complete(request);
    }
    for (int n = 0; n < 2; ++n) {
      if (!reads[n].request_ptr) {
        continue;
      }
      if (!Read(reads[n], n == 0)) {
        std::lock_guard lock(mutex_);
        if (stops == stops_) {
          (n ? color_reads_ : depth_reads_).push_front(reads[n]);
          continue;
        }
        reads[n].status = X_STATUS_UNSUCCESSFUL;
      }
      Complete(reads[n]);
    }
  }
}

// --- The title's functions ---

using Handler = cpu::GuestFunction::ExternHandler;

// The guest runs `handler` for the function at `address`, the way Xenia binds imports.
bool Replace(KernelState* kernel, uint32_t address, Handler handler) {
  cpu::Function* function = nullptr;
  const auto status = Executable(kernel)->DeclareFunction(address, &function);
  if (!function || (status != cpu::Symbol::Status::kNew &&
                    status != cpu::Symbol::Status::kDeclared)) {
    return false;  // compiled already
  }
  static_cast<cpu::GuestFunction*>(function)->SetupExtern(handler);
  {
    const WriteAccess access(kernel->memory(), address, 8);
    auto* code = kernel->memory()->TranslateVirtual<be<uint32_t>*>(address);
    code[0] = 0x44000042;  // sc 2
    code[1] = kBlr;
  }
  function->set_end_address(address + 4);
  function->set_status(cpu::Symbol::Status::kDeclared);
  return true;
}

// Answers what the title asked about its player. It gets a message for a picture that was looked at
// and one with the result.
void DeliverIdentity(Title& title, cpu::ThreadState* thread) {
  const auto requests = title.player.TakeDue();
  if (requests.empty() || !thread) {
    return;
  }
  Memory* memory = title.kernel->memory();
  const uint32_t message =
      memory->SystemHeapAlloc(uint32_t(kIdentityMessageBytes));
  if (!message) {
    return;
  }
  const Identity player = title.player.Profile(SignedIn(title.kernel));
  for (const Player::Request& request : requests) {
    if (!Accessible(memory, request.callback, 4, false)) {
      continue;
    }
    for (bool complete : {false, true}) {
      WriteIdentityMessage(memory->TranslateVirtual(message), complete,
                           title.identity.newer, request.tracking_id, player);
      uint64_t args[] = {request.context, message};
      title.kernel->processor()->Execute(thread, request.callback, args,
                                         xe::countof(args));
    }
    title.player.SetIdentified(request.tracking_id);
    XELOGI("Kinect: told the title that body {} is user {}",
           request.tracking_id, player.user);
  }
  memory->SystemHeapFree(message);
}

X_HRESULT NextSkeleton(Title& title, uint32_t wait_ms, uint32_t frame_ptr) {
  Memory* memory = title.kernel->memory();
  if (!Accessible(memory, frame_ptr, kSkeletonFrameBytes, true)) {
    return X_E_INVALIDARG;
  }
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(std::min(wait_ms, 8000u));
  std::unique_lock lock(title.skeleton_mutex);
  // One in each period, and none before the first depth picture: a skeleton has the number of the
  // picture it was found in, and titles match them by it.
  int64_t period;
  while ((period = (Clock::now() - title.start) / kFramePeriod) ==
             title.delivered_period ||
         !title.camera.last_depth()) {
    if (Clock::now() >= deadline) {
      return X_HRESULT(0x8000000A);  // as the library does
    }
    lock.unlock();
    xe::threading::Sleep(std::chrono::milliseconds(1));
    lock.lock();
  }
  title.delivered_period = period;
  title.delivered = true;

  const Frame body = title.CurrentBody();
  const auto now = Clock::now();
  const uint32_t id = title.tracking_id.Update(body, now);
  Identity player =
      title.player.Deliver(body, id, SignedIn(title.kernel), now);
  const uint32_t user = player.user;
  if (title.identity.identify && title.player.Unidentified(id, now)) {
    player = {};
  }
  const uint32_t number = title.camera.last_depth();
  WriteSkeletonFrame(memory->TranslateVirtual(frame_ptr), body, number,
                     uint64_t(number) * kFramePeriod.count(), id, player);

  const uint32_t callback = title.identity_callback;
  const bool changed =
      callback && (callback != title.told_callback ||
                   id != title.told_body || user != title.told_user);
  if (changed) {
    title.told_callback = callback;
    title.told_body = id;
    title.told_user = user;
    XELOGI("Kinect: body {} is user {}", id, user);
  }
  // The title may ask for something that needs the lock.
  lock.unlock();
  auto* thread = cpu::ThreadState::Get();
  if (changed && thread) {
    uint64_t args[] = {IdentityCallback::kPlayersChanged, 0};
    title.kernel->processor()->Execute(thread, callback, args,
                                       xe::countof(args));
  }
  DeliverIdentity(title, thread);
  return X_E_SUCCESS;
}

void SkeletonGetNextFrame(cpu::ppc::PPCContext* context, KernelState* kernel) {
  const auto title = CurrentTitle();
  context->r[3] = uint32_t(
      title ? NextSkeleton(*title, uint32_t(context->r[3]),
                           uint32_t(context->r[4]))
            : X_HRESULT_FROM_WIN32(X_ERROR_DEVICE_NOT_CONNECTED));
}

void IdentityIdentify(cpu::ppc::PPCContext* context, KernelState* kernel) {
  const auto title = CurrentTitle();
  if (!title) {
    context->r[3] = kBodyNotTracked;
    return;
  }
  const uint32_t allowed = title->identity.newer ? 0x20000000 : 0;
  context->r[3] = title->player.Identify(
      uint32_t(context->r[3]), !(uint32_t(context->r[4]) & ~allowed),
      uint32_t(context->r[5]), uint32_t(context->r[6]));
}

void IdentityGetEnrollment(cpu::ppc::PPCContext* context, KernelState* kernel) {
  const uint32_t index = uint32_t(context->r[3]);
  const uint32_t out_ptr = uint32_t(context->r[4]);
  if (index >= 8 || !Accessible(kernel->memory(), out_ptr, 8, true)) {
    context->r[3] = kInvalidArgument;
    return;
  }
  const auto title = CurrentTitle();
  const Identity player =
      title ? title->player.Profile(SignedIn(kernel)) : Identity{};
  const bool enrolled = index == player.enrollment;
  auto* out = kernel->memory()->TranslateVirtual<be<uint32_t>*>(out_ptr);
  out[0] = enrolled ? player.user : kNoUser;
  out[1] = enrolled;
  context->r[3] = 0;
}

// Dragon Ball Z for Kinect measures its player's hands in the depth picture, which fails for the
// same reason as its skeletons. Runs before it reads the result, in place of "lis r11,X", with its
// object in r30.
void EstimateHands(cpu::ppc::PPCContext* context, KernelState* kernel) {
  constexpr uint32_t kUnavailable = 0x2378, kReach = 0x2710,
                     kDirection = 0x2720, kCursor = 0x2740, kBody = 0xB4;
  const auto title = CurrentTitle();
  if (!title) {
    return;
  }
  const HandReach& needed = title->hand_reach;
  context->r[11] = needed.r11;
  const uint32_t object_ptr = uint32_t(context->r[30]);
  if (!Accessible(kernel->memory(), object_ptr, kBody + 4, false) ||
      !Accessible(kernel->memory(), object_ptr + kUnavailable, 4, false) ||
      !Accessible(kernel->memory(), object_ptr + kReach, 0x78, true)) {
    return;
  }
  auto* object = kernel->memory()->TranslateVirtual(object_ptr);
  const Frame body = title->CurrentBody();
  // It has the right hand first.
  for (int n = 0; n < 2; ++n) {
    const int side = 1 - n;
    uint8_t* reach = object + kReach + n * 4;
    uint8_t* direction = object + kDirection + n * 16;
    if (!load_and_swap<uint32_t>(object + kUnavailable)) {
      // It measured, but an arm that hangs by the body is no reach down.
      const Point at{load_and_swap<float>(direction),
                     load_and_swap<float>(direction + 4),
                     load_and_swap<float>(direction + 8)};
      const float length = std::hypot(at.x, at.y, at.z);
      if (load_and_swap<float>(reach) >= needed.reach && length > 1e-4f &&
          at.y / length <= -needed.direction && Resting(body, side)) {
        StoreFloat(reach, needed.reach * 0.95f);
      }
      continue;
    }
    const bool ours = title->player.tracking_id() ==
                      load_and_swap<uint32_t>(object + kBody);
    const Hand hand = ours ? ReachOf(body, side) : Hand{};
    StoreFloat(reach, hand.reach);
    StoreVector(direction, hand.direction.x, hand.direction.y,
                hand.direction.z, 0);
    StoreFloat(object + kCursor + n * 8, hand.cursor_x);
    StoreFloat(object + kCursor + 4 + n * 8, hand.cursor_y);
  }
}

// The call of EstimateHands needs a function of its own within reach of a branch.
cpu::Module* g_hands_module = nullptr;
uint32_t g_hands_address = 0;

bool BindHands(KernelState* kernel, uint32_t site) {
  auto* processor = kernel->processor();
  auto* memory = kernel->memory();
  if (!processor->FindFunctionsWithAddress(site).empty()) {
    return false;
  }
  auto* heap = memory->LookupHeap(0x83C00000);
  uint32_t address = 0;
  if (!heap ||
      !heap->AllocRange(0x83C00000, 0x83FFFFFF, 4096, 4096,
                        kMemoryAllocationReserve | kMemoryAllocationCommit,
                        kMemoryProtectRead | kMemoryProtectWrite, false,
                        &address)) {
    return false;
  }
  const int64_t distance = int64_t(address) - site;
  auto module = std::make_unique<cpu::RawModule>(processor);
  module->set_name("ucl-kinect-hands");
  module->SetAddressRange(address, 4096);
  cpu::Function* function = nullptr;
  if (distance < -0x2000000 || distance >= 0x2000000 ||
      module->DeclareFunction(address, &function) !=
          cpu::Symbol::Status::kNew) {
    heap->Release(address);
    return false;
  }
  static_cast<cpu::GuestFunction*>(function)->SetupExtern(EstimateHands);
  function->set_end_address(address + 4);
  function->set_status(cpu::Symbol::Status::kDeclared);
  auto* code = memory->TranslateVirtual<be<uint32_t>*>(address);
  code[0] = 0x44000042;  // sc 2
  code[1] = kBlr;
  g_hands_module = module.get();
  g_hands_address = address;
  processor->AddModule(std::move(module));
  const WriteAccess access(memory, site, 4);
  *memory->TranslateVirtual<be<uint32_t>*>(site) =
      0x48000001 | (uint32_t(distance) & 0x03FFFFFC);  // bl
  return true;
}

// Titles whose own recognition of the player was tried with these answers. Dance Central 3 crashes
// with them.
bool AnswersIdentity(uint32_t title_id) {
  switch (title_id) {
    case 0x4D4A07F0:  // Zumba Fitness
    case 0x4D5308C9:  // Kinect Sports
    case 0x4E4D084E:  // Dragon Ball Z for Kinect
    case 0x5553084E:  // Fighters Uncaged
      return true;
    default:
      return false;
  }
}

void Bind(Title& title) {
  KernelState* kernel = title.kernel;
  const Code code = ExecutableCode(kernel);
  const auto skeleton = FindSkeletonGetNextFrame(code);
  if (skeleton.size() != 1 ||
      !Replace(kernel, skeleton[0], SkeletonGetNextFrame)) {
    XELOGW(
        "Kinect: {} functions of this title look like its skeleton function; "
        "it will not see the player",
        skeleton.size());
    return;
  }
  title.bound = true;
  XELOGI("Kinect: the phone is the sensor (skeletons at {:08X})", skeleton[0]);

  title.hand_reach = FindHandReach(code);
  if (title.hand_reach.site) {
    const bool bound = BindHands(kernel, title.hand_reach.site);
    XELOGI("Kinect: the hands at {:08X} {}", title.hand_reach.site,
           bound ? "come from the phone" : "could not be replaced");
  }
  if (AnswersIdentity(kernel->title_id())) {
    const IdentityFunctions found = FindIdentityFunctions(code);
    if (found.identify &&
        Replace(kernel, found.enrollment, IdentityGetEnrollment) &&
        Replace(kernel, found.identify, IdentityIdentify)) {
      title.identity = found;
      XELOGI("Kinect: the player is recognized as the profile ({:08X})",
             found.identify);
    }
  }
}

// The title that runs; made and bound the first time it uses Kinect, before its library's functions
// are compiled.
std::shared_ptr<Title> StartedTitle(KernelState* kernel) {
  std::lock_guard lock(g_title_mutex);
  if (!g_title) {
    auto title = std::make_shared<Title>(kernel);
    Bind(*title);
    PhonePose(Clock::now());  // starts UCL's receiver
    g_title = std::move(title);
  }
  return g_title;
}

}  // namespace

bool Accessible(Memory* memory, uint32_t address, size_t size, bool write) {
  if (!address || !size || uint64_t(address) + size > 0x100000000ull) {
    return false;
  }
  const uint32_t wanted =
      kMemoryProtectRead | (write ? uint32_t(kMemoryProtectWrite) : 0u);
  for (uint64_t at = address; at < uint64_t(address) + size;
       at = (at & ~uint64_t(4095)) + 4096) {
    auto* heap = memory->LookupHeap(uint32_t(at));
    uint32_t protect = 0;
    if (!heap || !heap->QueryProtect(uint32_t(at), &protect) ||
        (protect & wanted) != wanted) {
      return false;
    }
  }
  return true;
}

bool Active(KernelState* kernel) {
  return NeedsKinect(kernel) ||
         (cvars::kinect_with_controller &&
          (SystemFlags(kernel) & XEX_SYSTEM_SKELETAL_TRACKING_SUPPORTED));
}

bool NeedsKinect(KernelState* kernel) {
  return SystemFlags(kernel) & XEX_SYSTEM_SKELETAL_TRACKING_REQUIRED;
}

void OnExecutable(KernelState* kernel) {
  // The library of every Kinect title copies its camera's pictures in a way Xenia only does in the
  // title's own resolution, so these passes keep it (TrinityX360's fixes 162a, 162d and 162f).
  if (NeedsKinect(kernel) && cvars::draw_resolution_scale_native_passes.empty()) {
    cvars::draw_resolution_scale_native_passes = "80x1 160x1 320x1";
  }
}

bool CameraOpen() {
  const auto title = CurrentTitle();
  return title && title->camera_open;
}

bool DeviceReady() {
  const auto title = CurrentTitle();
  return title && title->camera_open && title->bound;
}

Identity PlayerInView(KernelState* kernel) {
  const auto title = CurrentTitle();
  if (!title) {
    return {};
  }
  return title->player.Now(title->CurrentBody(), SignedIn(kernel), Clock::now());
}

void OnLibraryStart(KernelState* kernel) {
  if (Active(kernel)) {
    StartedTitle(kernel);
  }
}

void SetIdentityCallback(KernelState* kernel, uint32_t callback) {
  const auto title = StartedTitle(kernel);
  title->identity_callback = 0;
  if (callback) {
    const auto check = CheckIdentityCallback(ExecutableCode(kernel), callback);
    if (check.ok) {
      title->identity_callback = callback;
    } else {
      XELOGW("Kinect: the callback {:08X} gets no player changes: {}", callback,
             check.why);
    }
  }
}

SpeechCall SpeechCaller(KernelState* kernel, uint32_t lr, uint32_t sp) {
  Memory* memory = kernel->memory();
  return FindSpeechCall(lr, sp, [memory](uint32_t address, uint32_t* word) {
    if ((address & 3) || !Accessible(memory, address, 4, false)) {
      return false;
    }
    *word = load_and_swap<uint32_t>(memory->TranslateVirtual(address));
    return true;
  });
}

void StopTitle() {
  StopRecording();
  if (const auto title = CurrentTitle()) {
    title->identity_callback = 0;
    title->camera.Close();
  }
}

void ForgetTitle() {
  StopTitle();
  std::lock_guard lock(g_title_mutex);
  if (g_hands_module) {
    g_title->kernel->processor()->RemoveModule(g_hands_module);
    g_title->kernel->memory()->LookupHeap(g_hands_address)->Release(
        g_hands_address);
    g_hands_module = nullptr;
  }
  g_title.reset();
}

}  // namespace kinect
}  // namespace ucl

namespace xe {
namespace kernel {
namespace xboxkrnl {

dword_result_t PsCamDeviceRequest_entry(dword_t request_ptr) {
  if (!ucl::kinect::Active(kernel_state())) {
    return X_STATUS_UNSUCCESSFUL;
  }
  const auto title = ucl::kinect::StartedTitle(kernel_state());
  if (!title->camera_open) {
    std::lock_guard lock(title->skeleton_mutex);
    if (!title->camera_open) {
      if (!title->camera.Open()) {
        return X_STATUS_UNSUCCESSFUL;
      }
      title->camera_open = true;
      XELOGI("Kinect: the title opened its camera");
    }
  }
  return title->camera.Request(request_ptr);
}
DECLARE_XBOXKRNL_EXPORT1(PsCamDeviceRequest, kNone, kSketchy);

}  // namespace xboxkrnl

namespace xam {

// What Kinect titles also ask of the system as they pick their player. Nothing is stored: there is
// no face to read, and what they write is dropped.

dword_result_t XamReadBiometricData_entry(dword_t user, lpdword_t version_ptr,
                                          dword_t buffer_ptr,
                                          lpdword_t size_ptr) {
  if (size_ptr) {
    *size_ptr = 0;
  }
  return X_ERROR_NOT_FOUND;
}
DECLARE_XAM_EXPORT1(XamReadBiometricData, kNone, kStub);

dword_result_t XamWriteBiometricData_entry(dword_t user, lpdword_t version_ptr,
                                           dword_t buffer_ptr,
                                           lpdword_t size_ptr) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamWriteBiometricData, kNone, kStub);

dword_result_t XamCacheOpenFile_entry(dword_t unk1, dword_t unk2, dword_t unk3,
                                      dword_t unk4) {
  return X_ERROR_FILE_NOT_FOUND;
}
DECLARE_XAM_EXPORT1(XamCacheOpenFile, kNone, kStub);

dword_result_t XamCacheCloseFile_entry(dword_t unk1) { return X_ERROR_SUCCESS; }
DECLARE_XAM_EXPORT1(XamCacheCloseFile, kNone, kStub);

dword_result_t XamCacheReset_entry(dword_t unk1) { return X_ERROR_SUCCESS; }
DECLARE_XAM_EXPORT1(XamCacheReset, kNone, kStub);

// Uploads to Xbox Live, which is not there.
dword_result_t XamXlfsInitializeUploadQueue_entry(dword_t unk1, dword_t unk2) {
  return X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamXlfsInitializeUploadQueue, kNone, kStub);

dword_result_t XamXlfsUninitializeUploadQueue_entry(dword_t unk1) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamXlfsUninitializeUploadQueue, kNone, kStub);

dword_result_t XamXlfsMountUploadQueueInstance_entry(dword_t unk1,
                                                     dword_t unk2) {
  return X_E_FAIL;
}
DECLARE_XAM_EXPORT1(XamXlfsMountUploadQueueInstance, kNone, kStub);

dword_result_t XamXlfsUnmountUploadQueueInstance_entry(dword_t unk1) {
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamXlfsUnmountUploadQueueInstance, kNone, kStub);

}  // namespace xam
}  // namespace kernel
}  // namespace xe

DECLARE_XBOXKRNL_EMPTY_REGISTER_EXPORTS(PsCam);
