/*
 * The interface between UCL and the emulator cores of the older consoles:
 *
 *   ucl_x360.dll   Xbox 360
 *   ucl_xbox.dll   original Xbox
 *
 * UCL loads a core only for a title that needs it, in a process of its own. UCL owns the window,
 * the controllers, the Kinect pose and the folders. The core owns everything that is the console.
 *
 * `crates/ucl/src/cores.rs` is the other side. Change both, and UCL_CORE_ABI with them.
 */
#ifndef UCL_CORE_H
#define UCL_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UCL_CORE_ABI 1

enum { UCL_LOG_ERROR = 0, UCL_LOG_WARN = 1, UCL_LOG_INFO = 2, UCL_LOG_DEBUG = 3 };

/* The layout and the button bits are XInput's. */
typedef struct UclPad {
    uint32_t connected;
    uint16_t buttons;
    uint8_t left_trigger, right_trigger;
    int16_t lx, ly, rx, ry;
} UclPad;

/*
 * The body the phone camera sees, as TrinityX360's XMP1 packet carries it: the 20 joints of the
 * Xbox 360's skeleton in its order. Each is x, y (up) and z in metres from the middle of the hips
 * as the camera sees them, and a confidence from 0 to 1.
 */
typedef struct UclPose {
    uint32_t sequence;
    uint32_t session;
    uint32_t tracked;
    uint32_t age_ms;
    float joints[20][4];
} UclPose;

/* What the core may call, from any thread, until ucl_core_run returns. */
typedef struct UclHost {
    uint32_t size;
    void* user;
    /* UTF-8, one line */
    void (*log)(void* user, int32_t level, const char* text);
    /* index: 0 to 3 */
    void (*pad)(void* user, uint32_t index, UclPad* out);
    void (*rumble)(void* user, uint32_t index, uint16_t low, uint16_t high);
    /* 1: *out has the latest pose. 0: none came yet. The first call starts the receiver, so call it
     * only for a title that uses Kinect. */
    int32_t (*pose)(void* user, UclPose* out);
    /* after each picture the title shows */
    void (*frame)(void* user);
    /* What the phone's camera sees: writes the next picture that came since the last call, a JPEG, and
     * returns its size, or 0. A core looks at `size` first: an older UCL does not have it. The phone sends
     * them only while a core calls this, so call it only when the user wants the title to have them. */
    uint32_t (*picture)(void* user, uint8_t* out, uint32_t size);
} UclHost;
/* what every UCL gives */
#define UCL_HOST_MIN_SIZE offsetof(UclHost, picture)
/* No picture is larger. */
#define UCL_PICTURE_MAX 65536

/* Paths are UTF-8. */
typedef struct UclStart {
    uint32_t size;
    uint32_t title_id;
    void* window; /* HWND: draw to its client area, whose size can change */
    const char* title_path; /* the disc image, the package or the executable */
    const char* data_dir; /* this title's folder: caches, settings */
    const char* save_dir; /* its saves, which UCL backs up */
    /* The rest is for the Xbox 360. A core looks at `size` first: an older UCL does not have it. */
    /* add-ons and at most one update to install before the title starts */
    const char* const* packages;
    /* the title's discs by their number less one, null where it was not found */
    const char* const* discs;
    uint32_t package_count, disc_count;
} UclStart;
/* what every UCL gives */
#define UCL_START_MIN_SIZE offsetof(UclStart, packages)

#ifdef _WIN32
#define UCL_CORE_EXPORT __declspec(dllexport)
#else
#define UCL_CORE_EXPORT __attribute__((visibility("default")))
#endif

/* UCL_CORE_ABI of the header the core was built with */
UCL_CORE_EXPORT uint32_t ucl_core_abi(void);
/* the core's name and version, for the log */
UCL_CORE_EXPORT const char* ucl_core_name(void);
/* The title asked for another one, or for itself again, and the core has kept what to start in
 * data_dir: UCL runs it again in a new process. */
#define UCL_CORE_AGAIN 100

/* Runs the title. Returns when it ends or after ucl_core_stop. 0: it ended well. Called once in a
 * process, on a thread that is not the window's; UCL ends the process soon after, so threads and
 * memory may stay behind. */
UCL_CORE_EXPORT int32_t ucl_core_run(const UclHost* host, const UclStart* start);
/* The user closed the window. Called on the window's thread; must not wait for the title. */
UCL_CORE_EXPORT void ucl_core_stop(void);

#ifdef __cplusplus
}
#endif

#endif
