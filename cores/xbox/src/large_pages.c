/*
 * What native/hle/dirty.c asks of XPSemu's host layer where the host's pages have 16 KiB
 * (large_pages.h): an access that must not open its page, or whose page the host can't map, is
 * carried out here.
 */
#ifdef XOG_LARGE_PAGES
#include "ucl_xbox_core.h"

#include "native/kernel/kernel.h"

/* The last access met an address of the title's without a page. */
bool rx_ram_hole_set, rx_ram_hole_store;
uint32_t rx_ram_hole;

extern uint8_t *g_va_soft;
extern bool nc_paging_never_used(NcKernel *kernel, uint32_t va);
extern volatile uint32_t g_steps_n;
uint32_t g_soft_filled;

static void (*g_stored)(uint32_t pa, uint32_t bytes);

NcCpu *g_cpu_for_ram(void)
{
    return ucl_xbox_core.cpu;
}

/* Bytes that the title sees at `va`: a shadowed block's are not in its physical pages. */
static uint8_t *bytes_at(const NcVm *vm, uint32_t va, uint32_t *pa)
{
    *pa = nc_vm_phys(vm, va);
    if (*pa == UINT32_MAX) {
        return NULL;
    }
    return g_va_soft[va >> 14] == 2 ? vm->base + va : vm->phys + *pa;
}

static int access_ram(uint32_t address, unsigned bytes, bool store, uint32_t *value)
{
    const NcVm *vm = &ucl_xbox_core.vm;
    uint8_t *at[4];
    uint32_t pa[4];
    for (unsigned n = 0; n < bytes; n++) {
        at[n] = bytes_at(vm, address + n, &pa[n]);
        if (!at[n]) {
            rx_ram_hole_set = true;
            rx_ram_hole_store = store;
            rx_ram_hole = address + n;
            return 2;
        }
    }
    uint8_t *const it = (uint8_t *)value;
    for (unsigned n = 0; n < bytes; n++) {
        if (!store) {
            it[n] = *at[n];
            continue;
        }
        *at[n] = it[n];
        g_stored(pa[n], 1);
    }
    return 0;
}

bool rx_ram_emulate(NcVm *vm, void *context, uint32_t address, void (*stored)(uint32_t pa, uint32_t bytes))
{
    (void)vm, (void)address;
    rx_ram_hole_set = false;
    NcCpu *cpu = ucl_xbox_core.cpu;
    if (!nc_cpu_fault_frame(cpu, context)) {
        return false;
    }
    g_stored = stored;
    if (!ucl_xbox_cpu_use_device(cpu, access_ram) || rx_ram_hole_set) {
        return false;
    }
    nc_cpu_fault_resume(cpu, context);
    return true;
}

/* The title's own page fault. */
bool rx_guest_page_fault(void *context, uint32_t va, bool store)
{
    NcKernel *kernel = &ucl_xbox_core.kernel;
    NcFrame *frame = nc_cpu_fault_frame(ucl_xbox_core.cpu, context);
    if (!frame) {
        return false;
    }
    if (nc_paging_fault(kernel, va)) {
        return true; /* mapped now: the access runs again */
    }
    if (!nc_kernel_page_fault(kernel, frame, va, store)) {
        return false;
    }
    nc_cpu_fault_resume(ucl_xbox_core.cpu, context);
    return true;
}

/* A page that is missing in a block the host can't map, if the title has never used it: its fault
 * comes now, so that the block may be whole afterwards. */
bool rx_soft_fill(void *context, uint32_t va)
{
    NcKernel *kernel = &ucl_xbox_core.kernel;
    NcFrame *frame = nc_cpu_fault_frame(ucl_xbox_core.cpu, context);
    if (!frame || !nc_frame_if(frame) || kernel->in_dpc || g_steps_n) {
        return false;
    }
    for (uint32_t n = 0; n < 4; n++) {
        const uint32_t hole = (va & ~0x3FFFu) + n * NC_PAGE;
        if (nc_vm_phys(&ucl_xbox_core.vm, hole) != UINT32_MAX || !nc_paging_never_used(kernel, hole)) {
            continue;
        }
        if (!nc_kernel_page_fault(kernel, frame, hole, false)) {
            return false;
        }
        g_soft_filled++;
        nc_cpu_fault_resume(ucl_xbox_core.cpu, context);
        return true;
    }
    return false;
}

/* Only the translator reads the title's code, and that is no fault of the title's. */
bool nc_cpu_fault_is_fetch(const void *context)
{
    (void)context;
    return false;
}

void rx_soft_site_note(void) {}

#endif
