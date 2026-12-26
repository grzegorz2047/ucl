/* As much of it as hakuX uses (win/posix.c). */
#ifndef UCL_WIN_DLFCN_H
#define UCL_WIN_DLFCN_H
typedef struct {
    void *dli_fbase; /* the module's start */
} Dl_info;
#define RTLD_NOW 0
#define RTLD_LOCAL 0
void *dlopen(const char *name, int flags);
void *dlsym(void *library, const char *name);
const char *dlerror(void);
int dladdr(const void *address, Dl_info *out);
#endif
