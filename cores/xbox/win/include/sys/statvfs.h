/* The free space, which is what hakuX asks for (win/posix.c). */
#ifndef UCL_WIN_STATVFS_H
#define UCL_WIN_STATVFS_H
#include <stdint.h>
struct statvfs {
    uint64_t f_bavail, f_frsize;
};
int statvfs(const char *path, struct statvfs *out);
#endif
