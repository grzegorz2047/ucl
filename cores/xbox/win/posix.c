/* The POSIX functions of ucl_win.h and of the headers beside it, over Windows 10. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <bcrypt.h>
#include <dirent.h>
#include <dlfcn.h>
#include <ftw.h>
#include <malloc.h>
#include <stdarg.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/statvfs.h>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 2
#endif

static int failed(void)
{
    switch (GetLastError()) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_INVALID_NAME:
    case ERROR_BAD_PATHNAME:
    case ERROR_DELETE_PENDING: errno = ENOENT; break;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS: errno = EEXIST; break;
    case ERROR_DIR_NOT_EMPTY: errno = ENOTEMPTY; break;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL: errno = ENOSPC; break;
    case ERROR_INVALID_HANDLE: errno = EBADF; break;
    case ERROR_DIRECTORY: errno = ENOTDIR; break;
    case ERROR_SHARING_VIOLATION:
    case ERROR_ACCESS_DENIED:
    case ERROR_WRITE_PROTECT: errno = EACCES; break;
    default: errno = EIO; break;
    }
    return -1;
}

/* ---- threads */

int ucl_mutex_lock(ucl_mutex *mutex)
{
    AcquireSRWLockExclusive((SRWLOCK *)mutex);
    return 0;
}

int ucl_mutex_trylock(ucl_mutex *mutex)
{
    return TryAcquireSRWLockExclusive((SRWLOCK *)mutex) ? 0 : EBUSY;
}

int ucl_mutex_unlock(ucl_mutex *mutex)
{
    ReleaseSRWLockExclusive((SRWLOCK *)mutex);
    return 0;
}

int ucl_cond_wait(ucl_cond *cond, ucl_mutex *mutex)
{
    SleepConditionVariableSRW((CONDITION_VARIABLE *)&cond->condition, (SRWLOCK *)mutex, INFINITE, 0);
    return 0;
}

static int64_t until(int clock, const struct timespec *time)
{
    struct timespec now;
    clock_gettime(clock, &now);
    return ((int64_t)time->tv_sec - now.tv_sec) * 1000000000 + time->tv_nsec - now.tv_nsec;
}

int ucl_cond_timedwait(ucl_cond *cond, ucl_mutex *mutex, const struct timespec *time)
{
    const int64_t left = until(cond->clock, time);
    const DWORD ms = left <= 0 ? 0 : left > INT32_MAX * 1000000ll ? INT32_MAX : (DWORD)((left + 999999) / 1000000);
    if (SleepConditionVariableSRW((CONDITION_VARIABLE *)&cond->condition, (SRWLOCK *)mutex, ms, 0)) {
        return 0;
    }
    return ETIMEDOUT;
}

int ucl_cond_signal(ucl_cond *cond)
{
    WakeConditionVariable((CONDITION_VARIABLE *)&cond->condition);
    return 0;
}

int ucl_cond_broadcast(ucl_cond *cond)
{
    WakeAllConditionVariable((CONDITION_VARIABLE *)&cond->condition);
    return 0;
}

/* Not in every version of mingw-w64's headers. */
WINBASEAPI HRESULT WINAPI SetThreadDescription(HANDLE thread, PCWSTR description);

/* hakuX only names the thread that asks. */
int ucl_thread_name(pthread_t thread, const char *name)
{
    (void)thread;
    wchar_t wide[64];
    if (MultiByteToWideChar(CP_UTF8, 0, name, -1, wide, 64)) {
        SetThreadDescription(GetCurrentThread(), wide);
    }
    return 0;
}

unsigned long ucl_thread_id(void)
{
    return GetCurrentThreadId();
}

int setpriority(int which, id_t thread, int nice)
{
    (void)which, (void)thread;
    return SetThreadPriority(GetCurrentThread(), nice > 0 ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL) ? 0 : -1;
}

/* ---- time */

static int sleep_ns(int64_t ns)
{
    static __thread HANDLE timer;
    if (ns <= 0) {
        return 0;
    }
    if (!timer) {
        timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }
    LARGE_INTEGER due = {.QuadPart = -((ns + 99) / 100)};
    if (timer && SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE)) {
        WaitForSingleObject(timer, INFINITE);
    } else { /* before Windows 10 1803, or Wine */
        Sleep((DWORD)((ns + 999999) / 1000000));
    }
    return 0;
}

int ucl_clock_nanosleep(int clock, int flags, const struct timespec *time, struct timespec *left)
{
    (void)left;
    return sleep_ns(flags & TIMER_ABSTIME ? until(clock, time) : (int64_t)time->tv_sec * 1000000000 + time->tv_nsec);
}

int ucl_nanosleep(const struct timespec *time, struct timespec *left)
{
    (void)left;
    return sleep_ns((int64_t)time->tv_sec * 1000000000 + time->tv_nsec);
}

int ucl_usleep(unsigned microseconds)
{
    return sleep_ns((int64_t)microseconds * 1000);
}

/* ---- files */

#define PATH 1024
#define SHARE (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)

static wchar_t *wide(const char *path, wchar_t out[PATH])
{
    if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, out, PATH)) {
        out[0] = 0; /* which nothing can be opened by */
    }
    return out;
}

static HANDLE handle_of(int fd)
{
    return fd < 0 ? INVALID_HANDLE_VALUE : (HANDLE)_get_osfhandle(fd);
}

int ucl_open(const char *path, int flags, ...)
{
    wchar_t name[PATH];
    const int how = flags & (O_RDONLY | O_WRONLY | O_RDWR);
    const DWORD access = how == O_RDWR ? GENERIC_READ | GENERIC_WRITE : how == O_WRONLY ? GENERIC_WRITE : GENERIC_READ;
    const DWORD make = flags & O_CREAT ? (flags & O_EXCL ? CREATE_NEW : flags & O_TRUNC ? CREATE_ALWAYS : OPEN_ALWAYS)
                       : flags & O_TRUNC ? TRUNCATE_EXISTING : OPEN_EXISTING;
    HANDLE file = CreateFileW(wide(path, name), access, SHARE, NULL, make, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        return failed();
    }
    const int fd = _open_osfhandle((intptr_t)file, (how == O_RDONLY ? _O_RDONLY : 0) | (flags & O_APPEND ? _O_APPEND : 0) | _O_BINARY);
    if (fd < 0) {
        CloseHandle(file);
    }
    return fd;
}

FILE *ucl_fopen(const char *path, const char *mode)
{
    const bool both = strchr(mode, '+') != NULL;
    const int flags = mode[0] == 'r' ? (both ? O_RDWR : O_RDONLY)
                      : (both ? O_RDWR : O_WRONLY) | O_CREAT | (mode[0] == 'a' ? O_APPEND : O_TRUNC);
    const int fd = ucl_open(path, flags);
    if (fd < 0) {
        return NULL;
    }
    const char binary[] = {mode[0], 'b', both ? '+' : 0, 0};
    FILE *file = _fdopen(fd, binary);
    if (!file) {
        _close(fd);
    }
    return file;
}

/* Windows counts 100 ns from 1601. */
#define FROM_1601 116444736000000000ll

static struct timespec time_of(int64_t filetime)
{
    const int64_t units = filetime - FROM_1601;
    return (struct timespec){.tv_sec = units / 10000000, .tv_nsec = (long)(units % 10000000) * 100};
}

static int stat_handle(HANDLE file, struct ucl_stat *out)
{
    BY_HANDLE_FILE_INFORMATION about;
    FILE_BASIC_INFO times;
    if (!GetFileInformationByHandle(file, &about) || !GetFileInformationByHandleEx(file, FileBasicInfo, &times, sizeof(times))) {
        return failed();
    }
    const bool folder = about.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY;
    const bool fixed = about.dwFileAttributes & FILE_ATTRIBUTE_READONLY;
    *out = (struct ucl_stat){
        .st_mode = (folder ? S_IFDIR | 0111 : S_IFREG) | (fixed && !folder ? 0444 : 0666),
        .st_size = (int64_t)about.nFileSizeHigh << 32 | about.nFileSizeLow,
        .st_ino = (uint64_t)about.nFileIndexHigh << 32 | about.nFileIndexLow,
        .st_dev = about.dwVolumeSerialNumber,
        .st_atim = time_of(times.LastAccessTime.QuadPart),
        .st_mtim = time_of(times.LastWriteTime.QuadPart),
        .st_ctim = time_of(times.ChangeTime.QuadPart),
    };
    return 0;
}

static HANDLE open_attributes(const char *path, DWORD access)
{
    wchar_t name[PATH];
    return CreateFileW(wide(path, name), access, SHARE, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
}

int ucl_stat(const char *path, struct ucl_stat *out)
{
    HANDLE file = open_attributes(path, FILE_READ_ATTRIBUTES);
    if (file == INVALID_HANDLE_VALUE) {
        return failed();
    }
    const int result = stat_handle(file, out);
    CloseHandle(file);
    return result;
}

int ucl_fstat(int fd, struct ucl_stat *out)
{
    return stat_handle(handle_of(fd), out);
}

int ucl_mkdir(const char *path, int mode)
{
    (void)mode;
    wchar_t name[PATH];
    return CreateDirectoryW(wide(path, name), NULL) ? 0 : failed();
}

int ucl_rmdir(const char *path)
{
    wchar_t name[PATH];
    return RemoveDirectoryW(wide(path, name)) ? 0 : failed();
}

int ucl_unlink(const char *path)
{
    wchar_t name[PATH];
    return DeleteFileW(wide(path, name)) ? 0 : failed();
}

/* Not in every version of the headers: FILE_RENAME_INFO with flags. */
struct rename_info {
    DWORD flags; /* 1: replace, 2: as POSIX does, also when either is open */
    HANDLE root;
    DWORD len;
    wchar_t name[PATH];
};
#define FILE_RENAME_INFO_EX ((FILE_INFO_BY_HANDLE_CLASS)22)

int ucl_rename(const char *from, const char *to)
{
    wchar_t name[PATH];
    struct rename_info info = {.flags = 1 | 2};
    /* The new name must be a whole path. */
    const DWORD len = GetFullPathNameW(wide(to, name), PATH, info.name, NULL);
    if (!len || len >= PATH) {
        return failed();
    }
    info.len = len * (DWORD)sizeof(wchar_t);
    HANDLE file = open_attributes(from, DELETE);
    if (file == INVALID_HANDLE_VALUE) {
        return failed();
    }
    bool done = SetFileInformationByHandle(file, FILE_RENAME_INFO_EX, &info, sizeof(info));
    CloseHandle(file);
    if (!done) { /* not NTFS, or Wine */
        done = MoveFileExW(wide(from, name), info.name, MOVEFILE_REPLACE_EXISTING);
    }
    return done ? 0 : failed();
}

int ucl_access(const char *path, int mode)
{
    wchar_t name[PATH];
    const DWORD attributes = GetFileAttributesW(wide(path, name));
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        return failed();
    }
    if (mode & W_OK && attributes & FILE_ATTRIBUTE_READONLY && !(attributes & FILE_ATTRIBUTE_DIRECTORY)) {
        errno = EACCES;
        return -1;
    }
    return 0;
}

/* What stays 0 in the basic information stays as it was. */
static int change(HANDLE file, FILE_BASIC_INFO info)
{
    return SetFileInformationByHandle(file, FileBasicInfo, &info, sizeof(info)) ? 0 : failed();
}

static FILE_BASIC_INFO with_mode(int mode)
{
    return (FILE_BASIC_INFO){.FileAttributes = mode & S_IWUSR ? FILE_ATTRIBUTE_NORMAL : FILE_ATTRIBUTE_READONLY};
}

static FILE_BASIC_INFO with_times(const struct timespec times[2])
{
    int64_t units[2];
    for (int n = 0; n < 2; n++) {
        FILETIME now;
        GetSystemTimeAsFileTime(&now);
        units[n] = times[n].tv_nsec == UTIME_OMIT ? 0
                   : times[n].tv_nsec == UTIME_NOW ? (int64_t)now.dwHighDateTime << 32 | now.dwLowDateTime
                                                   : times[n].tv_sec * 10000000ll + times[n].tv_nsec / 100 + FROM_1601;
    }
    return (FILE_BASIC_INFO){.LastAccessTime.QuadPart = units[0], .LastWriteTime.QuadPart = units[1]};
}

static int change_path(const char *path, FILE_BASIC_INFO info)
{
    HANDLE file = open_attributes(path, FILE_WRITE_ATTRIBUTES);
    if (file == INVALID_HANDLE_VALUE) {
        return failed();
    }
    const int result = change(file, info);
    CloseHandle(file);
    return result;
}

int ucl_chmod(const char *path, int mode)
{
    return change_path(path, with_mode(mode));
}

int ucl_fchmod(int fd, int mode)
{
    return change(handle_of(fd), with_mode(mode));
}

int ucl_utimensat(int folder, const char *path, const struct timespec times[2], int flags)
{
    (void)folder, (void)flags;
    return change_path(path, with_times(times));
}

int ucl_futimens(int fd, const struct timespec times[2])
{
    return change(handle_of(fd), with_times(times));
}

int utimes(const char *path, const struct timeval times[2])
{
    return change_path(path, with_times((struct timespec[2]){{times[0].tv_sec, times[0].tv_usec * 1000}, {times[1].tv_sec, times[1].tv_usec * 1000}}));
}

int futimes(int fd, const struct timeval times[2])
{
    return change(handle_of(fd), with_times((struct timespec[2]){{times[0].tv_sec, times[0].tv_usec * 1000}, {times[1].tv_sec, times[1].tv_usec * 1000}}));
}

ssize_t pread(int fd, void *out, size_t len, int64_t at)
{
    OVERLAPPED where = {.Offset = (DWORD)at, .OffsetHigh = (DWORD)(at >> 32)};
    DWORD done = 0;
    if (!ReadFile(handle_of(fd), out, len > INT32_MAX ? INT32_MAX : (DWORD)len, &done, &where) && GetLastError() != ERROR_HANDLE_EOF) {
        return failed();
    }
    return done;
}

ssize_t pwrite(int fd, const void *data, size_t len, int64_t at)
{
    OVERLAPPED where = {.Offset = (DWORD)at, .OffsetHigh = (DWORD)(at >> 32)};
    DWORD done = 0;
    if (!WriteFile(handle_of(fd), data, len > INT32_MAX ? INT32_MAX : (DWORD)len, &done, &where)) {
        return failed();
    }
    return done;
}

struct ucl_dir {
    HANDLE find;
    bool first;
    WIN32_FIND_DATAW found;
    struct dirent entry;
};

DIR *opendir(const char *path)
{
    wchar_t name[PATH + 2];
    DIR *dir = calloc(1, sizeof(*dir));
    if (!dir) {
        return NULL;
    }
    wcscat(wide(path, name), L"\\*");
    dir->find = FindFirstFileW(name, &dir->found);
    dir->first = true;
    if (dir->find == INVALID_HANDLE_VALUE) {
        failed();
        free(dir);
        return NULL;
    }
    return dir;
}

struct dirent *readdir(DIR *dir)
{
    if (!dir->first && !FindNextFileW(dir->find, &dir->found)) {
        return NULL;
    }
    dir->first = false;
    WideCharToMultiByte(CP_UTF8, 0, dir->found.cFileName, -1, dir->entry.d_name, sizeof(dir->entry.d_name), NULL, NULL);
    return &dir->entry;
}

int closedir(DIR *dir)
{
    FindClose(dir->find);
    free(dir);
    return 0;
}

int nftw(const char *path, int (*each)(const char *, const struct stat *, int, struct FTW *), int depth, int flags)
{
    DIR *dir = opendir(path);
    int result = 0;
    for (struct dirent *entry; dir && !result && (entry = readdir(dir));) {
        char inside[PATH];
        struct stat about;
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..") ||
            snprintf(inside, sizeof(inside), "%s/%s", path, entry->d_name) >= (int)sizeof(inside) || stat(inside, &about)) {
            continue;
        }
        result = S_ISDIR(about.st_mode) ? nftw(inside, each, depth, flags) : each(inside, &about, FTW_F, NULL);
    }
    if (dir) {
        closedir(dir);
    }
    return result;
}

int statvfs(const char *path, struct statvfs *out)
{
    wchar_t name[PATH];
    ULARGE_INTEGER left;
    if (!GetDiskFreeSpaceExW(wide(path, name), &left, NULL, NULL)) {
        return failed();
    }
    *out = (struct statvfs){.f_bavail = left.QuadPart / 4096, .f_frsize = 4096};
    return 0;
}

/* ---- modules */

void *dlopen(const char *name, int flags)
{
    (void)flags;
    return LoadLibraryA(name);
}

void *dlsym(void *library, const char *name)
{
    return (void *)GetProcAddress(library, name);
}

const char *dlerror(void)
{
    return "not found";
}

int dladdr(const void *address, Dl_info *out)
{
    HMODULE module;
    const DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExW(flags, address, &module)) {
        return 0;
    }
    out->dli_fbase = module;
    return 1;
}

/* ---- the rest */

/* The console's page and the smallest the memory here is protected by. */
long ucl_sysconf(int name)
{
    if (name == _SC_NPROCESSORS_ONLN) {
        return (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    }
    return 4096;
}

/* Only for what is never freed: free() would not take it. */
int posix_memalign(void **out, size_t alignment, size_t len)
{
    *out = _aligned_malloc(len, alignment);
    return *out ? 0 : ENOMEM;
}

void *memmem(const void *in, size_t len, const void *what, size_t what_len)
{
    const uint8_t *at = in, *end = at + len;
    if (!what_len) {
        return (void *)in;
    }
    while (len >= what_len && (at = memchr(at, *(const uint8_t *)what, (size_t)(end - at) - what_len + 1))) {
        if (!memcmp(at, what, what_len)) {
            return (void *)at;
        }
        at++;
        if ((size_t)(end - at) < what_len) {
            break;
        }
    }
    return NULL;
}

struct tm *localtime_r(const time_t *time, struct tm *out)
{
    return localtime_s(out, time) ? NULL : out;
}

struct tm *gmtime_r(const time_t *time, struct tm *out)
{
    return gmtime_s(out, time) ? NULL : out;
}

void arc4random_buf(void *out, size_t len)
{
    if (BCryptGenRandom(NULL, out, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG)) {
        abort();
    }
}

int unsetenv(const char *name)
{
    return _putenv_s(name, "");
}

int setenv(const char *name, const char *value, int replace)
{
    return !replace && getenv(name) ? 0 : _putenv_s(name, value);
}
