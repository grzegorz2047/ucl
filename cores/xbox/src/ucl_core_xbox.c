/*
 * ucl_xbox.dll: hakuX behind the interface of cores/ucl_core.h.
 *
 * In place of hakuX's front end for Android (native/app/app_main.c), after which this is modelled:
 * <https://github.com/ZiZc3/XPSemu>, GPL-3.0-or-later. The core runs on a thread of its own, and the
 * one UCL gives shows the pictures and hands over the controllers.
 */
#include "ucl_xbox_core.h"

#include "native/app/app.h"
#include "native/core/options.h"
#include "native/dev/usb.h"
#include "native/hle/hle_native.h"
#include "hw/xbox/hle/vk/back.h"

#ifdef _WIN32
#include <windows.h>

#include <mmsystem.h>
#endif

#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

/* native/app/present.c shows a menu of the PS5 version over the picture; there is none here. */
volatile int g_qm_open, g_qm_overlay;
volatile uint32_t g_qm_serial;
void xog_qm_frame(void) {}

void nc_present_set_widescreen(bool on);
uint64_t nc_present_new_frames(void);

NcCore ucl_xbox_core;

enum { BOOTING, RUNNING, ENDED, NOT_BOOTED };
static int g_state;
static bool g_stop;
static int g_disc = -1;

static void make_folder(const char *path)
{
    mkdir(path, 0775);
}

static void *run_core(void *unused)
{
    (void)unused;
    if (!nc_core_boot(&ucl_xbox_core, g_disc)) {
        __atomic_store_n(&g_state, NOT_BOOTED, __ATOMIC_RELEASE);
        return NULL;
    }
    __atomic_store_n(&g_state, RUNNING, __ATOMIC_RELEASE);
    nc_core_run(&ucl_xbox_core);
    __atomic_store_n(&g_state, ENDED, __ATOMIC_RELEASE);
    return NULL;
}

/* The buttons that were pressed by degrees come from ones that are pressed or not. */
static void read_pad(const UclPad *in, NcPadState *out)
{
    static const struct {
        uint16_t from, to;
    } digital[] = {
        {0x0001, NC_PAD_DPAD_UP}, {0x0002, NC_PAD_DPAD_DOWN}, {0x0004, NC_PAD_DPAD_LEFT}, {0x0008, NC_PAD_DPAD_RIGHT},
        {0x0010, NC_PAD_START},   {0x0020, NC_PAD_BACK},      {0x0040, NC_PAD_LTHUMB},    {0x0080, NC_PAD_RTHUMB},
    };
    /* A, B, X, Y, black, white: the last two where the right and the left bumper are now */
    static const uint16_t analog[6] = {0x1000, 0x2000, 0x4000, 0x8000, 0x0200, 0x0100};
    memset(out, 0, sizeof(*out));
    for (unsigned n = 0; n < sizeof(digital) / sizeof(digital[0]); n++) {
        out->buttons |= in->buttons & digital[n].from ? digital[n].to : 0;
    }
    for (unsigned n = 0; n < 6; n++) {
        out->analog[n] = in->buttons & analog[n] ? 0xFF : 0;
    }
    out->analog[6] = in->left_trigger;
    out->analog[7] = in->right_trigger;
    out->lx = in->lx;
    out->ly = in->ly;
    out->rx = in->rx;
    out->ry = in->ry;
}

static void pass_pads(const UclHost *host)
{
    static unsigned connected = 1; /* what hakuX starts with */
    static uint16_t rumble[4][2];
    unsigned now = 0;
    for (unsigned player = 0; player < 4; player++) {
        UclPad pad = {0};
        host->pad(host->user, player, &pad);
        if (pad.connected) {
            now |= 1u << player;
            NcPadState state;
            read_pad(&pad, &state);
            nc_pad_set(player, &state);
        }
        uint16_t low = 0, high = 0;
        nc_pad_rumble(player, &low, &high);
        if (low != rumble[player][0] || high != rumble[player][1]) {
            rumble[player][0] = low;
            rumble[player][1] = high;
            host->rumble(host->user, player, low, high);
        }
    }
    /* Titles stop with a message when the last one is pulled out. */
    now = now ? now : 1;
    if (now != connected) {
        connected = now;
        nc_dev_ohci_set_pads(now);
    }
}

/* A disc image, or an unpacked disc by its default.xbe. */
static bool open_title(const char *path)
{
    const size_t len = strlen(path);
    if (len > 4 && !strcasecmp(path + len - 4, ".xbe")) {
        char folder[512];
        snprintf(folder, sizeof(folder), "%s", path);
        size_t end = strlen(folder);
        while (end && folder[end - 1] != '/' && folder[end - 1] != '\\') {
            end--;
        }
        folder[end ? end - 1 : 0] = 0;
        extern void nc_core_set_folder(const char *path);
        nc_core_set_folder(end ? folder : ".");
        return true;
    }
    g_disc = open(path, O_RDONLY | O_CLOEXEC | O_BINARY);
    return g_disc >= 0;
}

UCL_CORE_EXPORT uint32_t ucl_core_abi(void)
{
    return UCL_CORE_ABI;
}

UCL_CORE_EXPORT const char *ucl_core_name(void)
{
    return "hakuX " UCL_XBOX_REV;
}

UCL_CORE_EXPORT int32_t ucl_core_run(const UclHost *host, const UclStart *start)
{
    static UclHost kept;
    if (host->size < UCL_HOST_MIN_SIZE || start->size < UCL_START_MIN_SIZE) {
        return 1;
    }
    memcpy(&kept, host, host->size < sizeof(kept) ? host->size : sizeof(kept));
    ucl_xbox_host = host = &kept;

    char path[512];
    snprintf(path, sizeof(path), "%s/logs", start->data_dir);
    make_folder(path);
    snprintf(path, sizeof(path), "%s/logs/hakux.log", start->data_dir);
    ucl_xbox_log_to(path);

    /* The hard disk: its partition 1 holds the saves, the others what titles keep to load faster. */
    snprintf(path, sizeof(path), "%s/hdd", start->data_dir);
    make_folder(path);
    nc_io_set_hdd_root(path);
    nc_io_set_save_root(start->save_dir);
    for (int n = 0; n <= 5; n++) {
        snprintf(path, sizeof(path), "%s/Partition%d", nc_io_part_root(n), n);
        make_folder(path);
    }
    snprintf(path, sizeof(path), "%s/gpu", start->data_dir);
    make_folder(path);
    setenv("HAKUX_NATIVE_BASE", path, 1);
    setenv("HAKUX_HLE_MODE", "replace", 0);

    NcOptions options;
    nc_options_init(&options);
    /* UCL_XBOX_OPTIONS="scale=2 ...": those of native/core/options.h */
    char *extra = strdup(getenv("UCL_XBOX_OPTIONS") ? getenv("UCL_XBOX_OPTIONS") : ""), *rest = NULL;
    for (char *option = strtok_r(extra, " ", &rest); option; option = strtok_r(NULL, " ", &rest)) {
        if (!nc_option(&options, option)) {
            nc_log("ucl", "UCL_XBOX_OPTIONS: %s is not known", option);
        }
    }
    free(extra);
    char again[512];
    nc_kernel_relaunch_file(again, sizeof(again));
    nc_core_set_relaunch(access(again, F_OK) == 0);
    nc_options_apply(&options);
    nc_present_set_widescreen(options.video >= 0 && (options.video & NC_VIDEO_WIDESCREEN));

    if (!open_title(start->title_path)) {
        host->log(host->user, UCL_LOG_ERROR, "the title's file cannot be opened");
        return 1;
    }
    if (!nc_present_init()) {
        return 1;
    }
    ucl_xbox_take_faults();
#ifdef _WIN32
    timeBeginPeriod(1); /* what waits with a time limit is woken on time */
#endif
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 16u << 20);
    pthread_t core;
    if (pthread_create(&core, &attributes, run_core, NULL)) {
        return 1;
    }

    struct ANativeWindow *window = ucl_xbox_window(start->window);
    uint64_t frames = 0;
    int state;
    for (;;) {
        state = __atomic_load_n(&g_state, __ATOMIC_ACQUIRE);
        if (state >= ENDED || __atomic_load_n(&g_stop, __ATOMIC_RELAXED) || nc_hle_fatal()) {
            break;
        }
        if (state == RUNNING) {
            pass_pads(host);
        }
        if (!nc_present_frame(window)) {
            usleep(8000);
        }
        const uint64_t shown = nc_present_new_frames();
        for (; frames < shown; frames++) {
            host->frame(host->user);
        }
    }
    if (nc_hle_fatal()) {
        host->log(host->user, UCL_LOG_ERROR, nc_hle_fatal());
        return 1;
    }
    if (state == NOT_BOOTED) {
        host->log(host->user, UCL_LOG_ERROR, "the title did not start, see logs/hakux.log");
        return 1;
    }
    hle_back_save_caches(); /* the shaders for the next time */
    if (state != ENDED) {
        return 0; /* the user closed it */
    }
    const NcKernel *kernel = &ucl_xbox_core.kernel;
    return kernel->relaunch ? UCL_CORE_AGAIN : kernel->quit || !kernel->stop ? 0 : 1;
}

UCL_CORE_EXPORT void ucl_core_stop(void)
{
    __atomic_store_n(&g_stop, true, __ATOMIC_RELAXED);
}
