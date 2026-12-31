/*
 * hakuX as XPSemu has it calls into the host layer of its PS5 version (`ps5/src` there), which is not
 * built here. These are the answers of a host with none of what that layer adds: no fast forward, no
 * page tables of its own, no helper process for the disk, no generated frames, no compressed images.
 */
#include "ucl_xbox_core.h"

#include "native/state/state.h"

#include <volk.h>

/* Time: the host's, never faster. */
static uint64_t host_ns(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec;
}

uint64_t nc_ff_now_ns(void) { return host_ns(); }
uint64_t nc_ff_host_ns(uint64_t at) { return at; }
unsigned nc_ff_mul(void) { return 1; }
void nc_ff_off(const char *why) { (void)why; }
uint64_t rx_now_ms(void) { return host_ns() / 1000000u; }

#ifndef XOG_LARGE_PAGES
/* Memory: no block of 16 KiB is reached in another way than the rest. */
static uint8_t g_no_block[1u << 18];
uint8_t *g_va_soft = g_no_block;
void rx_vm_mark_table(uint32_t pa) { (void)pa; }
bool rx_vm_is_table(uint32_t pa) { (void)pa; return false; }
void rx_soft_dump_pa(uint32_t pa) { (void)pa; }
void rx_shadow_sync(void) {}
#endif
volatile int rx_pf_depth;

/* Numbers for its statistics. */
volatile uint32_t g_xog_idle;
volatile uint64_t g_xog_hdd_write_ms;
#ifndef XOG_LARGE_PAGES
void nc_soft_report(void) {}
void nc_fault_kinds(uint32_t *out, unsigned n) { memset(out, 0, n * sizeof(*out)); }
#endif
void xog_prof_thread(const char *name) { (void)name; }

/* Files: the process writes its own, and a disc image is as it is. */
int wbwr_available(void) { return 0; }
int wbwr_open(const char *host) { (void)host; return -1; }
long wbwr_write(int handle, uint64_t at, const void *data, uint32_t len) { (void)handle, (void)at, (void)data, (void)len; return -1; }
int wbwr_fsync(int handle) { (void)handle; return -1; }
void wbwr_close(int handle) { (void)handle; }
bool rx_cci_is(int fd) { (void)fd; return false; }
bool rx_cci_read(int fd, void *out, size_t len, uint64_t at) { (void)fd, (void)out, (void)len, (void)at; return false; }
int sceKernelAvailableFlexibleMemorySize(size_t *out) { *out = (size_t)1 << 30; return 0; }

/* The screen's rate is not known: hakuX takes 59.94 Hz then. Frames between those of the title: none. */
unsigned g_xog_refresh_mhz;
bool xog_fg_create(VkDevice device, VkPhysicalDevice physical, uint32_t w, uint32_t h, uint32_t slots)
{
    (void)device, (void)physical, (void)w, (void)h, (void)slots;
    return false;
}
void xog_fg_destroy(void) {}
void xog_fg_record(VkCommandBuffer commands, uint32_t slot, VkImageView from, VkImageView to, float at, VkImageView out)
{
    (void)commands, (void)slot, (void)from, (void)to, (void)at, (void)out;
}

/* Saved states: this processor keeps nothing beside the console. */
bool rx_state_save(NcBuf *out) { return !out->fail; }
bool rx_state_load(NcRd *in, unsigned version) { (void)in, (void)version; return true; }
void rx_state_before_save(void) {}
