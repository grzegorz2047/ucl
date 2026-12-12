/* UCL-Start • DXGI enumeration in the same order as UCL @UCL_SHORT_SHA@.
 * Build with MSVC:      cl /nologo /O2 /W3 /MT gpu-list.c /Fe:gpu-list.exe dxgi.lib dxguid.lib
 * Build with MinGW-w64: gcc -std=c11 -O2 -s -static-libgcc gpu-list.c -o gpu-list.exe -ldxgi
 */
#define COBJMACROS
#define INITGUID
#include <windows.h>
#include <initguid.h>
#include <dxgi1_6.h>
#include <stdio.h>

int main(void) {
    IDXGIFactory6 *factory = NULL;
    HRESULT hr = CreateDXGIFactory2(0, &IID_IDXGIFactory6, (void **)&factory);
    if (FAILED(hr)) return 2;
    unsigned next = 0;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1 *a = NULL;
        hr = IDXGIFactory6_EnumAdapterByGpuPreference(factory, i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                      &IID_IDXGIAdapter1, (void **)&a);
        if (FAILED(hr)) break;
        DXGI_ADAPTER_DESC1 d;
        HRESULT desc = IDXGIAdapter1_GetDesc1(a, &d);
        IDXGIAdapter1_Release(a);
        if (FAILED(desc) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        char name[520] = {0};
        d.Description[127] = 0;
        WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, (int)sizeof(name), NULL, NULL);
        for (char *p = name; *p; ++p) if ((unsigned char)*p < 32) *p = ' ';
        printf("%u\t%llu\t%s\n", next++, (unsigned long long)(d.DedicatedVideoMemory >> 20), name);
    }
    IDXGIFactory6_Release(factory);
    return 0;
}
