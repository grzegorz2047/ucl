/* hakuX's log: all of it into a file, the milestones to UCL as well. */
#include "ucl_xbox_core.h"

#include <pthread.h>
#include <time.h>

const UclHost *ucl_xbox_host;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_file;

void ucl_xbox_log_to(const char *path)
{
    g_file = fopen(path, "w");
    if (g_file) {
        setvbuf(g_file, NULL, _IOLBF, 4096);
    }
}

void ucl_xbox_log(const char *tag, const char *text)
{
    const bool milestone = !strcmp(tag, "hakuX-native-frontier") || !strncmp(tag, "ucl", 3);
    if (ucl_xbox_host && milestone) {
        ucl_xbox_host->log(ucl_xbox_host->user, UCL_LOG_INFO, text);
    }
    if (!g_file) {
        fprintf(stderr, "%s: %s\n", tag, text);
        return;
    }
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    pthread_mutex_lock(&g_lock);
    fprintf(g_file, "%6lld.%03ld %s: %s\n", (long long)now.tv_sec, now.tv_nsec / 1000000, tag, text);
#ifdef _WIN32
    fflush(g_file); /* Windows has no buffering by line */
#endif
    pthread_mutex_unlock(&g_lock);
}

void ucl_xbox_stage(const char *what)
{
    ucl_xbox_log("ucl", what);
}
