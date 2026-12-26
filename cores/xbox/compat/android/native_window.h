/* The window a picture is shown in, by Android's name for it; src/window.c has UCL's. */
#ifndef UCL_XBOX_NATIVE_WINDOW_H
#define UCL_XBOX_NATIVE_WINDOW_H

#include <stdint.h>

typedef struct ANativeWindow ANativeWindow;

int32_t ANativeWindow_getWidth(ANativeWindow *window);
int32_t ANativeWindow_getHeight(ANativeWindow *window);

#endif
