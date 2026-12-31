// What Xenia's own files ask of the virtual Kinect (camera.cc, microphone.cc): the phone's pose from
// UCL as the Kinect of the title that runs.
#ifndef UCL_KINECT_KINECT_H_
#define UCL_KINECT_KINECT_H_

#include <cstddef>
#include <cstdint>

#include "kinect/code.h"
#include "kinect/skeleton.h"

namespace xe {
namespace kernel {
class KernelState;
}  // namespace kernel
class Memory;
}  // namespace xe

namespace ucl {
namespace kinect {

// Whether this title gets it: one that needs Kinect, or one that also plays with a controller when
// the setting says so.
bool Active(xe::kernel::KernelState* kernel);
// Whether the title cannot be played without Kinect.
bool NeedsKinect(xe::kernel::KernelState* kernel);

// The title is known, and nothing of it has run.
void OnExecutable(xe::kernel::KernelState* kernel);

// The title opened the camera.
bool CameraOpen();
// The camera is open and the title reads the player from it.
bool DeviceReady();
// The profile of the player in front of the camera.
Identity PlayerInView(xe::kernel::KernelState* kernel);

// The title starts its Kinect library, or gives it an identity callback (0: takes it back).
void OnLibraryStart(xe::kernel::KernelState* kernel);
void SetIdentityCallback(xe::kernel::KernelState* kernel, uint32_t callback);
// Whether the caller of XamNuiGetDeviceStatus only wants to know about the microphone.
SpeechCall SpeechCaller(xe::kernel::KernelState* kernel, uint32_t lr,
                        uint32_t sp);

// Whether the title finds microphones. If so, it hands over its requests for sound, false for one that
// cannot be filled.
bool HasMicrophones(xe::kernel::KernelState* kernel);
bool Record(xe::kernel::KernelState* kernel, uint32_t request, uint32_t event);
void StopRecording();

// Whether the page table allows it for the whole range.
bool Accessible(xe::Memory* memory, uint32_t address, size_t size, bool write);

// The title ends: first nothing calls into it any more, then, with its threads gone, the virtual
// Kinect forgets it.
void StopTitle();
void ForgetTitle();

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_KINECT_H_
