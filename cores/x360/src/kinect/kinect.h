// What Xenia's own files ask of the virtual Kinect (camera.cc): the phone's pose from UCL as the
// Kinect of the title that runs.
#ifndef UCL_KINECT_KINECT_H_
#define UCL_KINECT_KINECT_H_

#include <cstdint>

#include "kinect/code.h"
#include "kinect/skeleton.h"

namespace xe {
namespace kernel {
class KernelState;
}  // namespace kernel
}  // namespace xe

namespace ucl {
namespace kinect {

// Whether this title gets it: one that needs Kinect, or one that also plays with a controller when
// the setting says so.
bool Active(xe::kernel::KernelState* kernel);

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

// The title ends: first nothing calls into it any more, then, with its threads gone, the virtual
// Kinect forgets it.
void StopTitle();
void ForgetTitle();

}  // namespace kinect
}  // namespace ucl

#endif  // UCL_KINECT_KINECT_H_
