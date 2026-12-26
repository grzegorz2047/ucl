/*
 * What hakuX takes for granted from a POSIX system and mingw-w64 lacks or has otherwise (win/posix.c).
 * Before every C file of the core on Windows, ahead of compat/ucl_xbox.h.
 *
 * Paths are UTF-8, files are binary, and a file that is open can be renamed or deleted.
 */
#ifndef UCL_WIN_H
#define UCL_WIN_H

#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ---- faults: src/fault.c hands them over */

typedef struct siginfo_t {
    void *si_addr;
    int si_code;
} siginfo_t;
typedef uint64_t ucl_sigset;
struct sigaction {
    void (*sa_sigaction)(int, siginfo_t *, void *);
    ucl_sigset sa_mask;
    int sa_flags;
};
#define sigset_t ucl_sigset
#undef SIGBUS
#undef SIGPROF
#define SIGBUS 10
#define SIGPROF 27
#define SA_SIGINFO 4
#define SA_RESTART 0x10000000
#define SA_ONSTACK 0x08000000
#undef SIG_UNBLOCK
#define SIG_UNBLOCK 1
#define sigemptyset(set) (*(set) = 0)
#define sigaddset(set, number) (*(set) |= 1ull << (number))
#undef pthread_sigmask
#define pthread_sigmask(how, set, old) ((void)(set), 0)
/* No signals: what asks for one (the samplers) goes without. */
#define sigaction(number, action, old) ((void)(action), errno = ENOSYS, -1)
#undef pthread_kill
#define pthread_kill(thread, number) ENOSYS

/* ---- threads: winpthreads has no condition on the monotonic clock, and the system's own are faster */

typedef struct { void *lock; } ucl_mutex;
typedef struct { void *condition; int clock; } ucl_cond;
typedef int ucl_condattr;
int ucl_mutex_lock(ucl_mutex *mutex);
int ucl_mutex_trylock(ucl_mutex *mutex);
int ucl_mutex_unlock(ucl_mutex *mutex);
int ucl_cond_wait(ucl_cond *cond, ucl_mutex *mutex);
int ucl_cond_timedwait(ucl_cond *cond, ucl_mutex *mutex, const struct timespec *until);
int ucl_cond_signal(ucl_cond *cond);
int ucl_cond_broadcast(ucl_cond *cond);
static inline int ucl_mutex_init(ucl_mutex *mutex, const void *none) { (void)none; mutex->lock = 0; return 0; }
static inline int ucl_cond_init(ucl_cond *cond, const ucl_condattr *attributes)
{
    cond->condition = 0;
    cond->clock = attributes ? *attributes : CLOCK_REALTIME;
    return 0;
}
#define pthread_mutex_t ucl_mutex
#define pthread_cond_t ucl_cond
#define pthread_condattr_t ucl_condattr
#undef PTHREAD_MUTEX_INITIALIZER
#undef PTHREAD_COND_INITIALIZER
#define PTHREAD_MUTEX_INITIALIZER {0}
#define PTHREAD_COND_INITIALIZER {0, CLOCK_REALTIME}
#define pthread_mutex_init ucl_mutex_init
#define pthread_mutex_destroy(mutex) ((void)(mutex), 0)
#define pthread_mutex_lock ucl_mutex_lock
#define pthread_mutex_trylock ucl_mutex_trylock
#define pthread_mutex_unlock ucl_mutex_unlock
#define pthread_cond_init ucl_cond_init
#define pthread_cond_destroy(cond) ((void)(cond), 0)
#define pthread_cond_wait ucl_cond_wait
#define pthread_cond_timedwait ucl_cond_timedwait
#define pthread_cond_signal ucl_cond_signal
#define pthread_cond_broadcast ucl_cond_broadcast
#define pthread_condattr_init(attributes) (*(attributes) = CLOCK_REALTIME, 0)
#define pthread_condattr_destroy(attributes) ((void)(attributes), 0)
#define pthread_condattr_setclock(attributes, which) (*(attributes) = (which), 0)

#define pthread_setname_np ucl_thread_name
int ucl_thread_name(pthread_t thread, const char *name);
#undef pthread_getcpuclockid
#define pthread_getcpuclockid(thread, clock) ((void)(clock), ENOSYS)
unsigned long ucl_thread_id(void);
#define gettid() ((int)ucl_thread_id())

/* ---- time: Sleep's steps are too long for the console's */

#ifndef CLOCK_MONOTONIC_COARSE
#define CLOCK_MONOTONIC_COARSE CLOCK_MONOTONIC
#endif
#ifndef TIMER_ABSTIME
#define TIMER_ABSTIME 1
#endif
int ucl_clock_nanosleep(int clock, int flags, const struct timespec *time, struct timespec *left);
int ucl_nanosleep(const struct timespec *time, struct timespec *left);
int ucl_usleep(unsigned microseconds);
#define clock_nanosleep ucl_clock_nanosleep
#define nanosleep ucl_nanosleep
#define usleep ucl_usleep

/* ---- files */

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#define AT_FDCWD (-100)
#define UTIME_NOW ((1l << 30) - 1l)
#define UTIME_OMIT ((1l << 30) - 2l)

typedef long suseconds_t;

struct ucl_stat {
    uint32_t st_mode;
    int64_t st_size;
    uint64_t st_ino, st_dev;
    struct timespec st_atim, st_mtim, st_ctim;
};
#undef st_atime
#undef st_mtime
#undef st_ctime
#define st_atime st_atim.tv_sec
#define st_mtime st_mtim.tv_sec
#define st_ctime st_ctim.tv_sec
#undef stat
#undef lstat
#undef fstat
#define stat ucl_stat
#define lstat ucl_stat
#define fstat ucl_fstat
int ucl_stat(const char *path, struct ucl_stat *out);
int ucl_fstat(int fd, struct ucl_stat *out);

int ucl_open(const char *path, int flags, ...);
FILE *ucl_fopen(const char *path, const char *mode);
int ucl_mkdir(const char *path, int mode);
int ucl_rmdir(const char *path);
int ucl_unlink(const char *path);
int ucl_rename(const char *from, const char *to);
int ucl_access(const char *path, int mode);
int ucl_chmod(const char *path, int mode);
int ucl_fchmod(int fd, int mode);
int ucl_utimensat(int folder, const char *path, const struct timespec times[2], int flags);
int ucl_futimens(int fd, const struct timespec times[2]);
int utimes(const char *path, const struct timeval times[2]);
int futimes(int fd, const struct timeval times[2]);
#undef open
#undef fopen
#undef unlink
#define open ucl_open
#define fopen ucl_fopen
#define mkdir ucl_mkdir
#define rmdir ucl_rmdir
#define unlink ucl_unlink
#define rename ucl_rename
#define access ucl_access
#define chmod ucl_chmod
#define fchmod ucl_fchmod
#define utimensat ucl_utimensat
#define futimens ucl_futimens
#define fsync _commit
ssize_t pread(int fd, void *out, size_t len, int64_t at);
ssize_t pwrite(int fd, const void *data, size_t len, int64_t at);

/* ---- the rest */

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 30
#define _SC_NPROCESSORS_ONLN 84
#endif
long ucl_sysconf(int name);
#define sysconf ucl_sysconf
int posix_memalign(void **out, size_t alignment, size_t len);
void *memmem(const void *in, size_t len, const void *what, size_t what_len);
int setenv(const char *name, const char *value, int replace);
int unsetenv(const char *name);
void arc4random_buf(void *out, size_t len);
struct tm *localtime_r(const time_t *time, struct tm *out);
struct tm *gmtime_r(const time_t *time, struct tm *out);
#ifndef strtok_r
char *strtok_r(char *text, const char *delimiters, char **rest);
#endif

#endif
