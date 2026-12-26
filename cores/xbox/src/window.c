/* UCL's window as hakuX's presenter (hw/xbox/hle/vk/swapchain.c) sees it. */
#include "ucl_xbox_core.h"

#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#ifdef _WIN32
#include <windows.h>
#endif
#include <volk.h>

#include <android/native_window.h>

struct ANativeWindow *ucl_xbox_window(void *hwnd)
{
    return hwnd;
}

#ifdef _WIN32

const char ucl_xbox_vulkan[] = "vulkan-1.dll";
const char ucl_xbox_surface_extension[] = VK_KHR_WIN32_SURFACE_EXTENSION_NAME;

bool ucl_xbox_surface(VkInstance instance, struct ANativeWindow *window, VkSurfaceKHR *surface)
{
    PFN_vkCreateWin32SurfaceKHR create =
        (PFN_vkCreateWin32SurfaceKHR)(void *)vkGetInstanceProcAddr(instance, "vkCreateWin32SurfaceKHR");
    const VkWin32SurfaceCreateInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
        .hinstance = (HINSTANCE)GetWindowLongPtrW((HWND)window, GWLP_HINSTANCE),
        .hwnd = (HWND)window,
    };
    return create && create(instance, &info, NULL, surface) == VK_SUCCESS;
}

/* Empty while the window is minimised. A swapchain needs a pixel. */
static int32_t extent(ANativeWindow *window, bool height)
{
    RECT area = {0};
    GetClientRect((HWND)window, &area);
    const LONG size = height ? area.bottom : area.right;
    return size > 0 ? size : 1;
}

int32_t ANativeWindow_getWidth(ANativeWindow *window)
{
    return extent(window, false);
}

int32_t ANativeWindow_getHeight(ANativeWindow *window)
{
    return extent(window, true);
}

#else

/* No window: the tests go through the presenter all the same. */
const char ucl_xbox_vulkan[] = "libvulkan.so.1";
const char ucl_xbox_surface_extension[] = VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME;

bool ucl_xbox_surface(VkInstance instance, struct ANativeWindow *window, VkSurfaceKHR *surface)
{
    (void)window;
    PFN_vkCreateHeadlessSurfaceEXT create =
        (PFN_vkCreateHeadlessSurfaceEXT)(void *)vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT");
    const VkHeadlessSurfaceCreateInfoEXT info = {.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    return create && create(instance, &info, NULL, surface) == VK_SUCCESS;
}

int32_t ANativeWindow_getWidth(ANativeWindow *window)
{
    (void)window;
    return 1280;
}

int32_t ANativeWindow_getHeight(ANativeWindow *window)
{
    (void)window;
    return 720;
}

#endif
