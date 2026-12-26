/* What the files here share. */
#ifndef UCL_XBOX_CORE_H
#define UCL_XBOX_CORE_H

#include "native/core/core.h"
#include "ucl_core.h"

extern NcCore ucl_xbox_core;
/* Until UCL ends the process. */
extern const UclHost *ucl_xbox_host;

/* log.c: also to this file from now on. */
void ucl_xbox_log_to(const char *path);
/* fault.c: before the core starts. */
void ucl_xbox_take_faults(void);
/* cpu/: an instruction whose operand is a device's register, done with `access`, which returns 0 done,
 * 1 no device there, 2 the guest shall try again. False: nothing happened. */
bool ucl_xbox_cpu_can_use_device(const NcCpu *cpu, uint32_t eip);
bool ucl_xbox_cpu_use_device(NcCpu *cpu, int (*access)(uint32_t address, unsigned bytes, bool store, uint32_t *value));
/* window.c */
struct ANativeWindow *ucl_xbox_window(void *hwnd);

#endif
