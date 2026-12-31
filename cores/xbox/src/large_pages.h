/*
 * The Xbox's 4 KiB pages on a host whose pages have 16 KiB: Wine on a PlayStation 5. Included by
 * native/core/vm.c, before XPSemu's vmblocks_ps5.inc, which says how it is done. These are the calls
 * of its host layer that vmblocks_ps5.inc makes, over the mmap that the rest of the core uses. The
 * title's addresses are the host's there, and an offset from the base here.
 */
#ifndef UCL_XBOX_LARGE_PAGES_H
#define UCL_XBOX_LARGE_PAGES_H

#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

static const NcVm *g_rx_vm;

static bool rx_map(uint32_t va, uint32_t pa, uint32_t len)
{
    void *at = g_rx_vm->base + va;
    return mmap(at, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, g_rx_vm->ram_fd, pa) == at;
}

static bool rx_unmap(uint32_t va, uint32_t len)
{
    void *at = g_rx_vm->base + va;
    return mmap(at, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == at;
}

/* `at` is an address of the title's, `access` 0 for none, 1 to read or 3 to write too. */
static int rx_protect(void *at, size_t len, int access)
{
    const int to = access & 2 ? PROT_READ | PROT_WRITE : access ? PROT_READ : PROT_NONE;
    return mprotect(g_rx_vm->base + (uintptr_t)at, len, to);
}

#endif
