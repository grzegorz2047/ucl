/*
 * Before every file of hakuX: what Android's headers bring in by the way, and UCL's own functions
 * that the patches call.
 */
#ifndef UCL_XBOX_H
#define UCL_XBOX_H

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* src/log.c */
void ucl_xbox_log(const char *tag, const char *text);
/* A step of the start, for the log. */
void ucl_xbox_stage(const char *what);

/* cpu/src/lib.rs: where the host was at a fault. */
uintptr_t ucl_host_pc(const void *context);

/* src/fault.c: a device register the running title touched at `address`. False: not something this
 * decodes. */
bool ucl_xbox_device_fault(void *context, uint32_t address);

/* src/fault.c, on Windows: from inside the handling of a fault back to where nc_setjmp filled `env`
 * (native/core/jmp.h). */
__attribute__((noreturn)) void ucl_xbox_leave_fault(const uint64_t *env);

/* src/kernel_more.c: the functions that native/kernel does not have */
struct NcKernel;
void ucl_xbox_more_kernel(struct NcKernel *k);

/* src/window.c */
extern const char ucl_xbox_vulkan[]; /* the loader's file */
extern const char ucl_xbox_surface_extension[];
struct VkInstance_T;
struct VkSurfaceKHR_T;
struct ANativeWindow;
bool ucl_xbox_surface(struct VkInstance_T *instance, struct ANativeWindow *window, struct VkSurfaceKHR_T **surface);

#endif
