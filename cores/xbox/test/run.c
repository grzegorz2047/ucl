/*
 * Runs a title through the interface UCL uses, without UCL: no window, no controllers.
 *
 *   xbox_run <disc image or default.xbe> <folder for its data> [last frame [frame to save,...]]
 *
 * The pictures go to frames/ in the current folder. Ends after a minute at the latest.
 */
#include "ucl_core.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

void nc_capture_frames(const char *list, uint64_t stop);

static uint64_t g_frames;
static time_t g_start;

static void on_log(void *user, int32_t level, const char *text)
{
    (void)user;
    fprintf(stderr, "[%d] %s\n", level, text);
}

static void on_pad(void *user, uint32_t index, UclPad *out)
{
    (void)user;
    (void)index;
    *out = (UclPad){0};
    if (time(NULL) - g_start > 60) {
        ucl_core_stop();
    }
}

static void on_rumble(void *user, uint32_t index, uint16_t low, uint16_t high)
{
    (void)user, (void)index, (void)low, (void)high;
}

static int32_t on_pose(void *user, UclPose *out)
{
    (void)user, (void)out;
    return 0;
}

static void on_frame(void *user)
{
    (void)user;
    g_frames++;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "xbox_run <title> <data folder> [last frame [frames to save]]\n");
        return 2;
    }
    char saves[512];
    snprintf(saves, sizeof(saves), "%s/saves", argv[2]);
    mkdir(argv[2], 0775);
    mkdir(saves, 0775);
    const UclHost host = {
        .size = sizeof(host), .log = on_log, .pad = on_pad, .rumble = on_rumble, .pose = on_pose, .frame = on_frame,
    };
    const UclStart start = {.size = sizeof(start), .title_path = argv[1], .data_dir = argv[2], .save_dir = saves, .window = argv};
    if (argc > 3) {
        mkdir("frames", 0775);
        nc_capture_frames(argc > 4 ? argv[4] : NULL, strtoull(argv[3], NULL, 10));
    }
    g_start = time(NULL);
    const int32_t result = ucl_core_run(&host, &start);
    fprintf(stderr, "%s: %d, %llu frames\n", ucl_core_name(), result, (unsigned long long)g_frames);
    fflush(NULL);
    _exit(result);
}
