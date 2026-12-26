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
/* window.c */
struct ANativeWindow *ucl_xbox_window(void *hwnd);

#endif
