/*
 * mmap for Windows, as far as sys/mman.h here says.
 *
 * The Xbox maps its memory in pages of 4 KiB, and Windows places views in steps of 64 KiB. It takes
 * any page of a placeholder, though (Windows 10 1803 and later). The reservation is therefore one
 * large placeholder, and pieces are split off it as mappings come. Such a view can only be taken away
 * as a whole, so small ones have a single page each; the whole of the console's memory in its fixed
 * windows is one view.
 */
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>

#include <errno.h>
#include <io.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "sys/mman.h"

/* Not in every SDK's headers. */
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif

#ifdef XOG_LARGE_PAGES
#define PAGE 0x4000u /* the host's, below Wine (src/large_pages.h) */
#else
#define PAGE 0x1000u
#endif
/* Views from this size on are not cut into pages. It is the size of the console's memory: only its
 * fixed windows are as large, and those stay. */
#define WHOLE (64u << 20)

typedef PVOID(WINAPI *VirtualAlloc2Fn)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void *, ULONG);
typedef PVOID(WINAPI *MapViewOfFile3Fn)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void *, ULONG);
typedef BOOL(WINAPI *UnmapViewOfFile2Fn)(HANDLE, PVOID, ULONG);

static VirtualAlloc2Fn virtual_alloc2;
static MapViewOfFile3Fn map_view3;
static UnmapViewOfFile2Fn unmap_view2;

/* What a page of the reservation belongs to. */
enum {
    P_FREE,       /* a placeholder, one with its free neighbours */
    P_SINGLE,     /* a placeholder of its own */
    P_VIEW,       /* a view of its own */
    P_WHOLE,      /* the first page of a large view */
    P_WHOLE_REST, /* the others */
};

static uint8_t *g_base;
static size_t g_len;
static uint8_t *g_page;
static SRWLOCK g_lock = SRWLOCK_INIT;

/* Descriptors no C runtime gives out. */
#define FD_BASE 0x40000000
static HANDLE g_section[16];
static int g_sections;

static int fail(int error)
{
    errno = error;
    return -1;
}

static int load(void)
{
    if (!unmap_view2) {
        HMODULE base = GetModuleHandleW(L"kernelbase.dll");
        virtual_alloc2 = (VirtualAlloc2Fn)(void *)GetProcAddress(base, "VirtualAlloc2");
        map_view3 = (MapViewOfFile3Fn)(void *)GetProcAddress(base, "MapViewOfFile3");
        unmap_view2 = (UnmapViewOfFile2Fn)(void *)GetProcAddress(base, "UnmapViewOfFile2");
    }
    return virtual_alloc2 && map_view3 && unmap_view2 ? 0 : fail(ENOSYS);
}

static DWORD protection(int prot)
{
    return prot & PROT_WRITE ? PAGE_READWRITE : prot & PROT_READ ? PAGE_READONLY : PAGE_NOACCESS;
}

static int in_reservation(const void *address, size_t len)
{
    const uint8_t *at = address;
    return g_base && at >= g_base && len <= g_len && (size_t)(at - g_base) <= g_len - len;
}

int win_memfd(size_t size)
{
    if (g_sections == (int)(sizeof(g_section) / sizeof(g_section[0]))) {
        return fail(EMFILE);
    }
    const WCHAR *name = NULL;
#ifdef XOG_LARGE_PAGES
    /* The PlayStation 5's Wine takes a section with this name from the large
     * part of the console's memory, not from the 440 MiB all of a title's
     * other memory shares (TrinityXSX, patches/prospero-win). */
    WCHAR unique[64];
    _snwprintf(unique, 64, L"Local\\ucl_direct_xbox_%lu_%d", GetCurrentProcessId(), g_sections);
    name = unique;
#endif
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, (DWORD)((uint64_t)size >> 32),
                                        (DWORD)size, name);
    if (!section) {
        return fail(ENOMEM);
    }
    g_section[g_sections] = section;
    return FD_BASE + g_sections++;
}

static HANDLE section_of(int fd)
{
    return fd >= FD_BASE && fd < FD_BASE + g_sections ? g_section[fd - FD_BASE] : NULL;
}

/* Makes [at, at + len) a placeholder of just this size. It is one of the free pages, or a single. */
static int split(uint8_t *at, size_t len)
{
    const size_t first = (size_t)(at - g_base) / PAGE, pages = len / PAGE;
    if (pages == 1 && g_page[first] == P_SINGLE) {
        return 0;
    }
    for (size_t n = 0; n < pages; n++) {
        if (g_page[first + n] != P_FREE) {
            return fail(EINVAL);
        }
    }
    if (VirtualFree(at, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) {
        return 0;
    }
    /* It fails where nothing is left to split off. */
    MEMORY_BASIC_INFORMATION info;
    if (VirtualQuery(at, &info, sizeof(info)) && info.AllocationBase == (void *)at && info.RegionSize == len) {
        return 0;
    }
    return fail(EINVAL);
}

/* Takes away what is mapped at one page. */
static int clear_page(size_t page)
{
    switch (g_page[page]) {
    case P_FREE:
    case P_SINGLE:
        return 0;
    case P_VIEW:
        if (!unmap_view2(GetCurrentProcess(), g_base + page * PAGE, MEM_PRESERVE_PLACEHOLDER)) {
            return fail(EINVAL);
        }
        g_page[page] = P_SINGLE;
        return 0;
    default:
        return fail(EINVAL); /* a part of a large view */
    }
}

static int map_fixed(uint8_t *at, size_t len, int prot, HANDLE section, uint64_t offset)
{
    const size_t first = (size_t)(at - g_base) / PAGE, pages = len / PAGE;
    const size_t step = len >= WHOLE ? pages : 1;
    for (size_t n = 0; n < pages; n += step) {
        uint8_t *to = at + n * PAGE;
        if ((step == 1 && clear_page(first + n)) || split(to, step * PAGE)) {
            return -1;
        }
        if (step == 1) {
            g_page[first + n] = P_SINGLE;
        }
        if (map_view3(section, GetCurrentProcess(), to, offset + n * PAGE, step * PAGE, MEM_REPLACE_PLACEHOLDER,
                      protection(prot | PROT_READ), NULL, 0) != (void *)to) {
            return fail(ENOMEM);
        }
        if (step == 1) {
            g_page[first + n] = P_VIEW;
        } else {
            memset(g_page + first, P_WHOLE_REST, pages);
            g_page[first] = P_WHOLE;
        }
    }
    return 0;
}

static void *copy_file(size_t len, int fd, int64_t offset)
{
    uint8_t *copy = VirtualAlloc(NULL, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!copy) {
        fail(ENOMEM);
        return MAP_FAILED;
    }
    HANDLE file = (HANDLE)_get_osfhandle(fd);
    for (size_t done = 0; done < len;) {
        const uint64_t at = (uint64_t)offset + done;
        OVERLAPPED where = {0};
        where.Offset = (DWORD)at;
        where.OffsetHigh = (DWORD)(at >> 32);
        const DWORD want = len - done > (1u << 30) ? 1u << 30 : (DWORD)(len - done);
        DWORD got = 0;
        if (!ReadFile(file, copy + done, want, &got, &where)) {
            if (GetLastError() == ERROR_HANDLE_EOF) {
                break;
            }
            VirtualFree(copy, 0, MEM_RELEASE);
            fail(EIO);
            return MAP_FAILED;
        }
        if (!got) {
            break;
        }
        done += got;
    }
    return copy;
}

void *mmap(void *address, size_t len, int prot, int flags, int fd, int64_t offset)
{
    if (!len || load()) {
        return MAP_FAILED;
    }
    len = (len + PAGE - 1) & ~(size_t)(PAGE - 1);
    HANDLE section = section_of(fd);
    if (flags & MAP_FIXED) {
        const size_t misaligned = ((uintptr_t)address | (uint64_t)offset) & (PAGE - 1);
        if (misaligned || !in_reservation(address, len)) {
            fail(EINVAL);
            return MAP_FAILED;
        }
        int result = 0;
        AcquireSRWLockExclusive(&g_lock);
        if (section) {
            result = map_fixed(address, len, prot, section, (uint64_t)offset);
        } else if (flags & MAP_ANONYMOUS && prot == PROT_NONE) {
            for (size_t n = 0; n < len / PAGE && !result; n++) {
                result = clear_page((size_t)((uint8_t *)address - g_base) / PAGE + n);
            }
        } else {
            result = fail(EINVAL);
        }
        ReleaseSRWLockExclusive(&g_lock);
        return result ? MAP_FAILED : address;
    }
    if (section) {
        void *view = MapViewOfFile(section, prot & PROT_WRITE ? FILE_MAP_WRITE : FILE_MAP_READ, (DWORD)((uint64_t)offset >> 32),
                                   (DWORD)offset, len);
        if (!view) {
            fail(ENOMEM);
        }
        return view ? view : MAP_FAILED;
    }
    if (!(flags & MAP_ANONYMOUS)) {
        return copy_file(len, fd, offset);
    }
    if (prot != PROT_NONE || g_base) {
        fail(EINVAL);
        return MAP_FAILED;
    }
    g_page = calloc(len / PAGE, 1);
    g_base = g_page ? virtual_alloc2(GetCurrentProcess(), NULL, len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                                     PAGE_NOACCESS, NULL, 0)
                    : NULL;
    if (!g_base) {
        free(g_page);
        g_page = NULL;
        fail(ENOMEM);
        return MAP_FAILED;
    }
    g_len = len;
    return g_base;
}

int munmap(void *address, size_t len)
{
    (void)len;
    if (in_reservation(address, 0)) {
        return fail(EINVAL);
    }
    return UnmapViewOfFile(address) || VirtualFree(address, 0, MEM_RELEASE) ? 0 : fail(EINVAL);
}

int mprotect(void *address, size_t len, int prot)
{
    /* A write fault's handler calls this too, so it takes no lock: a page that is just being mapped
     * is not there yet for the caller either. */
    const DWORD to = protection(prot);
    DWORD before;
    len = (len + PAGE - 1) & ~(size_t)(PAGE - 1);
    if (!in_reservation(address, len)) {
        return VirtualProtect(address, len, to, &before) ? 0 : fail(EACCES);
    }
    const size_t first = (size_t)((uint8_t *)address - g_base) / PAGE, pages = len / PAGE;
    for (size_t n = 0; n < pages;) {
        const uint8_t kind = g_page[first + n];
        size_t run = 1;
        if (kind >= P_WHOLE) {
            while (n + run < pages && g_page[first + n + run] == P_WHOLE_REST) {
                run++;
            }
        } else if (kind != P_VIEW) {
            return fail(ENOMEM);
        }
        if (!VirtualProtect((uint8_t *)address + n * PAGE, run * PAGE, to, &before)) {
            return fail(EACCES);
        }
        n += run;
    }
    return 0;
}
