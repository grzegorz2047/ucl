//! XMem heap allocators, title allocation hooks, and memory status / query telemetry.

use super::*;

/// XALLOC_ATTRIBUTES bit fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XAllocAttrs {
    pub object_type: u32,
    pub page_size: u32,
    pub allocator_id: u32,
    pub alignment: u32,
    pub memory_type: u32,
}

impl XAllocAttrs {
    pub fn decode(a: u64) -> Self {
        XAllocAttrs {
            object_type: (a & 0x3FFF) as u32,
            page_size: ((a >> 14) & 0x3) as u32,
            allocator_id: ((a >> 16) & 0xFF) as u32,
            alignment: ((a >> 24) & 0x1F) as u32,
            memory_type: ((a >> 29) & 0xF) as u32,
        }
    }

    /// Returns true for CPU heap allocations (`dwMemoryType` 0 or 3).
    /// Console runtime libraries pass `0x6400_0000` / `0x6000_0000` (`memory_type == 3`)
    /// for general C++ heap and vector allocations, while `1`/`2` denote graphics pools.
    pub fn is_heap(self) -> bool {
        matches!(self.memory_type, 0 | 3)
    }
}

static XMEM_HEAP_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Leaf lock tracking live `XMemAlloc` / `runtime_alloc` / `aligned_heap_alloc` ranges when
/// `ram_telemetry` VA/resident/WS-watch tracking is active (default OFF: zero mutex traffic).
static XMEM_HOOK_RANGES: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static XMEM_HOOK_COUNT: AtomicUsize = AtomicUsize::new(0);
static XMEM_PROVIDER_REGISTERED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[inline]
fn ensure_xmem_provider_registered() {
    if !XMEM_PROVIDER_REGISTERED.load(Ordering::Relaxed)
        && !XMEM_PROVIDER_REGISTERED.swap(true, Ordering::AcqRel)
    {
        crate::ram_telemetry::register_xmem_provider(xmem_hook_ranges, xmem_heap_live_bytes);
    }
}

#[inline]
fn note_xmem_hook_alloc(ptr: usize, size: usize) {
    if ptr == 0 || size == 0 || !crate::ram_telemetry::xmem_tracking_active() {
        return;
    }
    ensure_xmem_provider_registered();
    let mut g = XMEM_HOOK_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    g.insert(ptr, size);
    XMEM_HOOK_COUNT.store(g.len(), Ordering::Relaxed);
}

#[inline]
fn forget_xmem_hook_alloc(ptr: usize) {
    if ptr == 0 || XMEM_HOOK_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut g = XMEM_HOOK_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    g.remove(&ptr);
    XMEM_HOOK_COUNT.store(g.len(), Ordering::Relaxed);
}

pub(super) fn xmem_hook_ranges() -> Vec<(usize, usize)> {
    XMEM_HOOK_RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&base, &len)| (base, len))
        .collect()
}

unsafe fn aligned_heap_alloc(size: usize, align: usize) -> *mut c_void {
    let Some(total) = size.checked_add(align).and_then(|n| n.checked_add(16)) else {
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        return std::ptr::null_mut();
    };
    let raw = mem::HeapAlloc(mem::GetProcessHeap(), mem::HEAP_ZERO_MEMORY, total) as usize;
    if raw == 0 {
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        return std::ptr::null_mut();
    }
    let aligned = (raw + 16 + align - 1) & !(align - 1);
    *((aligned - 8) as *mut usize) = raw;
    *((aligned - 16) as *mut usize) = size;
    XMEM_HEAP_LIVE_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    ensure_xmem_provider_registered();
    note_xmem_hook_alloc(aligned, size);
    aligned as *mut c_void
}

unsafe fn aligned_heap_free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    forget_xmem_hook_alloc(p as usize);
    let raw = *((p as usize - 8) as *const usize);
    let size = *((p as usize - 16) as *const usize);
    XMEM_HEAP_LIVE_BYTES.fetch_sub(size as u64, Ordering::Relaxed);
    mem::HeapFree(mem::GetProcessHeap(), 0, raw as *const c_void);
    if size >= 64 * 1024 {
        note_residency_change();
    }
}

pub(super) fn xmem_heap_live_bytes() -> u64 {
    XMEM_HEAP_LIVE_BYTES.load(Ordering::Relaxed)
}

/// Rounded byte size and alignment for an XMem graphics allocation honoring `page_size`
/// (`2` = `XALLOC_PAGESIZE_4MB`, otherwise 64 KiB sparse tile grain) and `alignment`.
pub(super) fn xmem_graphics_layout(size: usize, a: XAllocAttrs) -> Option<(usize, usize)> {
    let page_grain = match a.page_size {
        2 => 4 << 20, // XALLOC_PAGESIZE_4MB
        _ => crate::gpu::uma::GRAIN,
    };
    let align = (1usize << a.alignment.min(usize::BITS - 2)).max(page_grain);
    let rounded = size.max(1).checked_next_multiple_of(page_grain)?;
    Some((rounded, align))
}

pub unsafe extern "system" fn XMemAllocDefault(size: usize, attrs: u64) -> *mut c_void {
    let a = XAllocAttrs::decode(attrs);
    if a.is_heap() {
        let q = aligned_heap_alloc(size, 1usize << a.alignment.clamp(4, usize::BITS - 2));
        trace_mem("XMemAlloc", 0, size, attrs, 0, q as usize);
        return q;
    }
    let Some((rounded, align)) = xmem_graphics_layout(size, a) else {
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        return std::ptr::null_mut();
    };
    // Graphics memory types live in the sparse VRAM pool (fallback to coherent UMA, then Windows).
    if let Some((q, _)) = crate::hle::d3d12x::sparse::alloc_lazy(rounded, align) {
        trace_mem("XMemAlloc (graphics, sparse VRAM)", 0, rounded, attrs, 0, q);
        return q as *mut c_void;
    }
    if let Some(q) = crate::gpu::uma::get().and_then(|u| u.alloc(rounded, align)) {
        note_title_coherent_alloc(q as usize, rounded, 0, true, attrs);
        trace_mem("XMemAlloc (graphics, UMA)", 0, rounded, attrs, 0, q as usize);
        return q as *mut c_void;
    }
    let q = commit_cpu_alloc(std::ptr::null(), rounded, mem::MEM_COMMIT | mem::MEM_RESERVE, mem::PAGE_READWRITE);
    if !q.is_null() {
        note_title_region(q as usize, rounded, TitleRegionKind::GpuFallback);
    }
    q
}

pub unsafe extern "system" fn XMemFreeDefault(p: *mut c_void, attrs: u64) {
    if p.is_null() {
        return;
    }
    if XAllocAttrs::decode(attrs).is_heap() {
        return aligned_heap_free(p);
    }
    let n = reserved_from(p as usize);
    if !crate::hle::d3d12x::sparse::free(p as usize) {
        if crate::gpu::uma::get().is_some_and(|u| u.free(p as usize)) {
            forget_title_coherent_alloc(p as usize);
        } else {
            let a = p as usize;
            let taken = TITLE_REGIONS.lock().unwrap().remove(&a);
            let ok = mem::VirtualFree(p, 0, mem::MEM_RELEASE);
            #[cfg(test)]
            tests::run_after_plain_virtual_free_hook(a, ok);
            if ok == 0 {
                if let Some(reg) = taken {
                    TITLE_REGIONS.lock().unwrap().insert(a, reg);
                }
            }
        }
    }
    note_residency_change();
    memory_changes::note([(p as usize, p as usize + n)]);
}

type XMemAllocFn = unsafe extern "system" fn(usize, u64) -> *mut c_void;
type XMemFreeFn = unsafe extern "system" fn(*mut c_void, u64);
static XMEM_ALLOC_HOOK: AtomicUsize = AtomicUsize::new(0);
static XMEM_FREE_HOOK: AtomicUsize = AtomicUsize::new(0);

pub unsafe extern "system" fn XMemAlloc(size: usize, attrs: u64) -> *mut c_void {
    match XMEM_ALLOC_HOOK.load(Ordering::Acquire) {
        0 => XMemAllocDefault(size, attrs),
        f => {
            let p = std::mem::transmute::<usize, XMemAllocFn>(f)(size, attrs);
            if !p.is_null() {
                note_xmem_hook_alloc(p as usize, size);
            }
            p
        }
    }
}

pub unsafe extern "system" fn XMemFree(p: *mut c_void, attrs: u64) {
    match XMEM_FREE_HOOK.load(Ordering::Acquire) {
        0 => XMemFreeDefault(p, attrs),
        f => {
            forget_xmem_hook_alloc(p as usize);
            std::mem::transmute::<usize, XMemFreeFn>(f)(p, attrs);
        }
    }
}

/// The exe's exported data `__XMemAllocationHooks__` {alloc, free, …}: the allocator functions
/// of a title that replaces XMem's, which the console's runtime libraries call for the memory
/// they need (`runtime_alloc`). Titles see there what the runtime allocates – and may supply the
/// memory themselves.
static TITLE_HOOKS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

pub unsafe fn adopt_title_hooks(main: &crate::modules::MappedModule) {
    let Some(crate::pe::ExportTarget::Rva(rva)) = main.exports.by_name.get("__XMemAllocationHooks__") else { return };
    let p = (main.base + *rva as usize) as *const usize;
    let (alloc, free) = (p.read_unaligned(), p.add(1).read_unaligned());
    let inside = |f: usize| f > main.base && f < main.base + main.size;
    if inside(alloc) && inside(free) {
        TITLE_HOOKS[1].store(free, Ordering::Release);
        TITLE_HOOKS[0].store(alloc, Ordering::Release);
        crate::xlog_info!("XMem: the title has allocation hooks ({}, {})", crate::modules::describe_address(alloc), crate::modules::describe_address(free));
    }
}

/// XALLOC_ATTRIBUTES of a descriptor heap's memory: object type 4, 64 KiB pages and alignment,
/// allocator 0x80 (the D3D runtime), graphics memory. The retail game's heap class (its alloc hook for
/// allocator 0x80 compares object type and size) gives the memory of its heaps this way and
/// asserts that they start there.
pub const D3D_DESCRIPTOR_HEAP: u64 = 4 | 1 << 14 | 0x80 << 16 | 16 << 24 | 1 << 29;

/// XALLOC_ATTRIBUTES of a display target's memory: 4 MiB pages (the retail game's hook for its back buffers
/// takes every request with them), allocator 0x80, graphics memory.
pub const D3D_DISPLAY_TARGET: u64 = 2 << 14 | 0x80 << 16 | 16 << 24 | 1 << 29;

/// What the title's allocation hook gives a console runtime library (None: no hook, or null).
pub unsafe fn runtime_alloc(size: usize, attrs: u64) -> Option<usize> {
    let f = TITLE_HOOKS[0].load(Ordering::Acquire);
    if f == 0 {
        return None;
    }
    let p = std::mem::transmute::<usize, XMemAllocFn>(f)(size, attrs) as usize;
    if p != 0 {
        note_xmem_hook_alloc(p, size);
    }
    (p != 0).then_some(p)
}

pub unsafe fn runtime_free(p: usize, attrs: u64) {
    forget_xmem_hook_alloc(p);
    let f = TITLE_HOOKS[1].load(Ordering::Acquire);
    if f != 0 {
        std::mem::transmute::<usize, XMemFreeFn>(f)(p as *mut c_void, attrs);
    }
}

/// `void* XMemVirtualAlloc(void* address, SIZE_T size, DWORD type, XALLOC_ATTRIBUTES attributes,
/// DWORD protect)`: VirtualAlloc with an allocator's attributes – a graphics memory type is
/// GPU-visible memory (as MEM_GRAPHICS: sparse VRAM pool).
pub unsafe extern "system" fn XMemVirtualAlloc(addr: *const c_void, size: usize, t: u32, attrs: u64, p: u32) -> *mut c_void {
    let a = XAllocAttrs::decode(attrs);
    let mut t = if !a.is_heap() { t | MEM_GRAPHICS } else { t };
    if !a.is_heap() && a.page_size == 2 {
        t |= 0x8000_0000;
    }
    VirtualAlloc(addr, size, t, p)
}

struct MemQueryAtomics {
    calls: AtomicU64,
    total: AtomicU64,
    avail: AtomicU64,
    used: AtomicU64,
    extra: AtomicU64,
}

impl MemQueryAtomics {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            total: AtomicU64::new(0),
            avail: AtomicU64::new(0),
            used: AtomicU64::new(0),
            extra: AtomicU64::new(0),
        }
    }
}

static MEM_QUERY_TMS: MemQueryAtomics = MemQueryAtomics::new();
static MEM_QUERY_JTMS: MemQueryAtomics = MemQueryAtomics::new();
static MEM_QUERY_WSS: MemQueryAtomics = MemQueryAtomics::new();

struct GlobalMemStatusAtomics {
    calls: AtomicU64,
    mem_load: AtomicU64,
    total_phys: AtomicU64,
    avail_phys: AtomicU64,
    total_pagefile: AtomicU64,
    avail_pagefile: AtomicU64,
    total_virtual: AtomicU64,
}

impl GlobalMemStatusAtomics {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            mem_load: AtomicU64::new(0),
            total_phys: AtomicU64::new(0),
            avail_phys: AtomicU64::new(0),
            total_pagefile: AtomicU64::new(0),
            avail_pagefile: AtomicU64::new(0),
            total_virtual: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> GlobalMemStatusEntry {
        GlobalMemStatusEntry {
            calls: self.calls.load(Ordering::Relaxed),
            mem_load: self.mem_load.load(Ordering::Relaxed) as u32,
            total_phys: self.total_phys.load(Ordering::Relaxed),
            avail_phys: self.avail_phys.load(Ordering::Relaxed),
            total_pagefile: self.total_pagefile.load(Ordering::Relaxed),
            avail_pagefile: self.avail_pagefile.load(Ordering::Relaxed),
            total_virtual: self.total_virtual.load(Ordering::Relaxed),
        }
    }
}

static MEM_QUERY_GMS_EX: GlobalMemStatusAtomics = GlobalMemStatusAtomics::new();
static REAL_GLOBAL_MEMORY_STATUS_EX: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemQueryEntry {
    pub calls: u64,
    pub total: u64,
    pub avail: u64,
    pub used: u64,
    pub extra: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalMemStatusEntry {
    pub calls: u64,
    pub mem_load: u32,
    pub total_phys: u64,
    pub avail_phys: u64,
    pub total_pagefile: u64,
    pub avail_pagefile: u64,
    pub total_virtual: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryQuerySnapshot {
    pub title_memory_status: MemQueryEntry,
    pub job_title_memory_status: MemQueryEntry,
    pub working_set_stats: MemQueryEntry,
    pub global_memory_status_ex: GlobalMemStatusEntry,
}

impl MemQueryAtomics {
    fn snapshot(&self) -> MemQueryEntry {
        MemQueryEntry {
            calls: self.calls.load(Ordering::Relaxed),
            total: self.total.load(Ordering::Relaxed),
            avail: self.avail.load(Ordering::Relaxed),
            used: self.used.load(Ordering::Relaxed),
            extra: self.extra.load(Ordering::Relaxed),
        }
    }
}

/// Lock-free snapshot of title memory-status API counters and last returned values.
pub fn memory_query_snapshot() -> MemoryQuerySnapshot {
    MemoryQuerySnapshot {
        title_memory_status: MEM_QUERY_TMS.snapshot(),
        job_title_memory_status: MEM_QUERY_JTMS.snapshot(),
        working_set_stats: MEM_QUERY_WSS.snapshot(),
        global_memory_status_ex: MEM_QUERY_GMS_EX.snapshot(),
    }
}

impl MemoryQuerySnapshot {
    /// Format a summary line only when at least one counter changed since `prev`.
    pub fn summary_line(&self, prev: &Self) -> Option<String> {
        let d_tms = self.title_memory_status.calls.saturating_sub(prev.title_memory_status.calls);
        let d_jtms = self.job_title_memory_status.calls.saturating_sub(prev.job_title_memory_status.calls);
        let d_wss = self.working_set_stats.calls.saturating_sub(prev.working_set_stats.calls);
        let d_gms = self.global_memory_status_ex.calls.saturating_sub(prev.global_memory_status_ex.calls);
        if d_tms == 0 && d_jtms == 0 && d_wss == 0 && d_gms == 0 {
            return None;
        }
        let mb = |b: u64| b >> 20;
        let mut parts = Vec::new();
        if self.title_memory_status.calls > 0 {
            let e = self.title_memory_status;
            parts.push(format!(
                "TitleMemoryStatus {} (+{}, total {} MB, avail {} MB, title_used {} MB)",
                e.calls,
                d_tms,
                mb(e.total),
                mb(e.avail),
                mb(e.used),
            ));
        }
        if self.job_title_memory_status.calls > 0 {
            let e = self.job_title_memory_status;
            parts.push(format!(
                "JobTitleMemoryStatus {} (+{}, total {} MB, avail {} MB, title_used {} MB)",
                e.calls,
                d_jtms,
                mb(e.total),
                mb(e.avail),
                mb(e.used),
            ));
        }
        if self.working_set_stats.calls > 0 {
            let e = self.working_set_stats;
            parts.push(format!(
                "XMemGetWorkingSetStatistics {} (+{}, flags {:#x}, limit {} MB, used {} MB)",
                e.calls,
                d_wss,
                e.extra,
                mb(e.total),
                mb(e.used),
            ));
        }
        if self.global_memory_status_ex.calls > 0 {
            let e = self.global_memory_status_ex;
            parts.push(format!(
                "GlobalMemoryStatusEx {} (+{}, load {}%, total_phys {} MB, avail_phys {} MB, total_pf {} MB, avail_pf {} MB, total_virt {} MB)",
                e.calls,
                d_gms,
                e.mem_load,
                mb(e.total_phys),
                mb(e.avail_phys),
                mb(e.total_pagefile),
                mb(e.avail_pagefile),
                mb(e.total_virtual),
            ));
        }
        Some(format!("memory queries: {}", parts.join("; ")))
    }
}

#[inline(never)]
fn capture_memory_query_caller_skip(skip: u32) -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let mut frames = [std::ptr::null_mut::<c_void>(); 4];
    let n = unsafe { RtlCaptureStackBackTrace(skip, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    if n == 0 {
        return "unknown".to_string();
    }
    frames[..n]
        .iter()
        .map(|&f| modules::describe_address(f as usize))
        .collect::<Vec<_>>()
        .join(" < ")
}

#[inline(never)]
fn record_memory_query(slot: &MemQueryAtomics, name: &str, total: u64, avail: u64, used: u64, extra: u64, is_wss: bool) {
    slot.total.store(total, Ordering::Relaxed);
    slot.avail.store(avail, Ordering::Relaxed);
    slot.used.store(used, Ordering::Relaxed);
    slot.extra.store(extra, Ordering::Relaxed);
    if slot.calls.fetch_add(1, Ordering::Relaxed) == 0 {
        let caller = capture_memory_query_caller_skip(3);
        if is_wss {
            crate::xlog_info!(
                "memory query: {name}(flags={extra:#x}) first call from {caller}: limit={} MB, used={} MB",
                total >> 20,
                used >> 20,
            );
        } else {
            crate::xlog_info!(
                "memory query: {name} first call from {caller}: total={} MB, avail={} MB, title_used={} MB",
                total >> 20,
                avail >> 20,
                used >> 20,
            );
        }
    }
}

/// Pass-through diagnostic wrapper for system `GlobalMemoryStatusEx`: preserves exact host return
/// values while counting calls and logging the first caller and reported memory figures.
pub fn wrap_global_memory_status_ex(real_addr: usize) -> usize {
    let hook = global_memory_status_ex_hook as usize;
    if real_addr == 0 || real_addr == hook {
        return real_addr;
    }
    let _ = REAL_GLOBAL_MEMORY_STATUS_EX.compare_exchange(
        0,
        real_addr,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    hook
}

#[inline(never)]
unsafe extern "system" fn global_memory_status_ex_hook(
    buf: *mut windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX,
) -> BOOL {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let real = REAL_GLOBAL_MEMORY_STATUS_EX.load(Ordering::Acquire);
    let ok = if real != 0 {
        let f: unsafe extern "system" fn(*mut MEMORYSTATUSEX) -> BOOL = std::mem::transmute(real);
        f(buf)
    } else {
        GlobalMemoryStatusEx(buf)
    };
    if ok != 0 && !buf.is_null() {
        let s = std::ptr::read_unaligned(buf);
        MEM_QUERY_GMS_EX.mem_load.store(s.dwMemoryLoad as u64, Ordering::Relaxed);
        MEM_QUERY_GMS_EX.total_phys.store(s.ullTotalPhys, Ordering::Relaxed);
        MEM_QUERY_GMS_EX.avail_phys.store(s.ullAvailPhys, Ordering::Relaxed);
        MEM_QUERY_GMS_EX.total_pagefile.store(s.ullTotalPageFile, Ordering::Relaxed);
        MEM_QUERY_GMS_EX.avail_pagefile.store(s.ullAvailPageFile, Ordering::Relaxed);
        MEM_QUERY_GMS_EX.total_virtual.store(s.ullTotalVirtual, Ordering::Relaxed);
        if MEM_QUERY_GMS_EX.calls.fetch_add(1, Ordering::Relaxed) == 0 {
            let caller = capture_memory_query_caller_skip(2);
            crate::xlog_info!(
                "memory query: GlobalMemoryStatusEx first call from {caller}: load={}% total_phys={} MB, avail_phys={} MB, total_pf={} MB, avail_pf={} MB, total_virt={} MB",
                s.dwMemoryLoad,
                s.ullTotalPhys >> 20,
                s.ullAvailPhys >> 20,
                s.ullTotalPageFile >> 20,
                s.ullAvailPageFile >> 20,
                s.ullTotalVirtual >> 20,
            );
        }
    } else if MEM_QUERY_GMS_EX.calls.fetch_add(1, Ordering::Relaxed) == 0 {
        let caller = capture_memory_query_caller_skip(2);
        crate::xlog_info!(
            "memory query: GlobalMemoryStatusEx first call from {caller}: failed (ok={ok}, null={})",
            buf.is_null(),
        );
    }
    ok
}

/// `BOOL XMemGetWorkingSetStatistics(UINT32 allocator, void* stats)` (as FSR's upscaler calls
/// it: allocator 0x20000001, 128-byte buffer, reads +8 only on success). No statistics:
/// FALSE, which the caller reports as 0 bytes.
/// `BOOL XMemGetWorkingSetStatistics(DWORD flags, XMEM_WORKING_SET_STATISTICS* stats)`: +0 the
/// title's memory limit, +8 what it uses – engines size their pools and texture streaming from
/// these (game B: flags 0x10000001). Only those two are written: the structure's size
/// differs between GDK versions (game B's exe passes 0x78 bytes, its EOSSDK – older – has
/// at most 0x50 bytes before its stack cookie, which zeroing 0x78 bytes destroyed: the DLL's
/// static initializer failed its cookie check, 0xC0000409).
pub unsafe extern "system" fn XMemGetWorkingSetStatistics(flags: u32, stats: *mut u8) -> BOOL {
    if stats.is_null() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let limit = crate::state::config().title_memory_budget_mb() * 1024 * 1024;
    let used = reported_title_used_bytes(limit);
    (stats as *mut u64).write_unaligned(limit);
    (stats.add(8) as *mut u64).write_unaligned(used);
    record_memory_query(&MEM_QUERY_WSS, "XMemGetWorkingSetStatistics", limit, limit - used, used, flags as u64, true);
    1
}

/// `BOOL XMemTransferMemory(direction, size)`: moving budget between the title and the tools
/// pools – there is one budget here
pub unsafe extern "system" fn XMemTransferMemory(_direction: u32, _size: usize) -> BOOL {
    1
}

pub unsafe extern "system" fn XMemSetAllocationHooks(alloc: usize, free: usize) {
    if alloc == 0 {
        XMEM_ALLOC_HOOK.store(0, Ordering::Release);
        XMEM_FREE_HOOK.store(0, Ordering::Release);
    } else {
        XMEM_ALLOC_HOOK.store(alloc, Ordering::Release);
        XMEM_FREE_HOOK.store(free, Ordering::Release);
    }
}

#[repr(C)]
pub struct TitleMemoryStatusT {
    pub dw_length: u32,
    pub dw_reserved: u32,
    pub total: u64,
    pub avail: u64,
    pub legacy_used: u64,
    pub legacy_peak: u64,
    pub legacy_avail: u64,
    pub title_used: u64,
    pub title_avail: u64,
    pub legacy_page_table_used: u64,
    pub title_page_table_used: u64,
}

pub(super) fn process_private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        if K32GetProcessMemoryInfo(thr::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) != 0 {
            // Wine fills the fields before PrivateUsage only; PagefileUsage is the same number
            // on Windows (the commit charge)
            if c.PrivateUsage != 0 { c.PrivateUsage as u64 } else { c.PagefileUsage as u64 }
        } else {
            0
        }
    }
}

pub(super) fn parse_guest_memory_status_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        let s = v.trim();
        s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_GUEST_MEMORY_STATUS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct GuestMemoryStatusGuard(Option<bool>);

#[cfg(test)]
impl GuestMemoryStatusGuard {
    pub(super) fn enable() -> Self {
        Self(TEST_GUEST_MEMORY_STATUS.with(|c| c.replace(Some(true))))
    }

    pub(super) fn disable() -> Self {
        Self(TEST_GUEST_MEMORY_STATUS.with(|c| c.replace(Some(false))))
    }
}

#[cfg(test)]
impl Drop for GuestMemoryStatusGuard {
    fn drop(&mut self) {
        TEST_GUEST_MEMORY_STATUS.with(|c| c.set(self.0));
    }
}

/// Kill switch: `UCL_GUEST_MEMORY_STATUS=0` restores legacy host `PrivateUsage` reporting in
/// `XMemGetWorkingSetStatistics` and `TitleMemoryStatus`/`JobTitleMemoryStatus` (default ON).
fn guest_memory_status_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_GUEST_MEMORY_STATUS.with(|c| c.get()) {
        return ov;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_guest_memory_status_enabled(
            std::env::var("UCL_GUEST_MEMORY_STATUS").ok().as_deref(),
        )
    })
}

/// Pure metadata-only sum of `MEM_COMMIT` bytes (excluding `PAGE_NOACCESS`) across `ranges`,
/// touching zero page contents.
unsafe fn committed_bytes_in_ranges(ranges: &[(usize, usize)]) -> u64 {
    let mut total = 0u64;
    for &(base, len) in ranges {
        if base == 0 || len == 0 {
            continue;
        }
        let range_end = base.saturating_add(len);
        let mut pos = base;
        while pos < range_end {
            let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let n = mem::VirtualQuery(pos as *const c_void, &mut mbi, std::mem::size_of_val(&mbi));
            if n == 0 || mbi.RegionSize == 0 {
                break;
            }
            let reg_end = (mbi.BaseAddress as usize)
                .saturating_add(mbi.RegionSize)
                .min(range_end);
            if reg_end <= pos {
                break;
            }
            if mbi.State == mem::MEM_COMMIT && (mbi.Protect & mem::PAGE_NOACCESS) == 0 {
                total = total.saturating_add((reg_end - pos) as u64);
            }
            pos = reg_end;
        }
    }
    total
}

/// Pure combination of pairwise-disjoint guest allocation buckets.
pub(super) fn combine_guest_used_bytes(
    phys_live_bytes: u64,
    committed_virtual_bytes: u64,
    lazy_sparse_bytes: u64,
    xmem_heap_bytes: u64,
) -> u64 {
    phys_live_bytes
        .saturating_add(committed_virtual_bytes)
        .saturating_add(lazy_sparse_bytes)
        .saturating_add(xmem_heap_bytes)
}

/// Total bytes allocated to the guest via `kernelx` (`AllocateTitlePhysicalPages`, guest
/// `VirtualAlloc` coherent/plain/sparse allocations, and `XMemAllocDefault`), strictly excluding
/// host-only allocations (UCL D3D12 heaps, driver PSO/shader heaps, uncommitted VA reserves, and
/// unallocated UMA headroom) and never double-counting mapped physical pages (`AWAY`).
pub(super) fn guest_allocated_bytes() -> u64 {
    use std::sync::PoisonError;

    let (phys_live_bytes, mut exclude) = {
        let g = PHYS_BLOCKS.lock().unwrap_or_else(PoisonError::into_inner);
        let mut live = 0u64;
        let mut homes = Vec::with_capacity(g.len());
        for &PhysBlock { count, live: live_pages, home, .. } in g.values() {
            live = live.saturating_add((live_pages as u64).saturating_mul(PHYS_PAGE as u64));
            if home != 0 && count > 0 {
                homes.push((home, count.saturating_mul(PHYS_PAGE)));
            }
        }
        (live, homes)
    };

    {
        let g = AWAY.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(a) = g.as_ref() {
            exclude.extend(a.at.keys().map(|&va| (va, PHYS_PAGE)));
        }
    }

    let mut tracked = Vec::new();
    {
        let g = TITLE_COHERENT_ALLOCS.lock().unwrap_or_else(PoisonError::into_inner);
        for (&base, &meta) in g.iter() {
            if !meta.noaccess_only && base != 0 && meta.size > 0 {
                tracked.push((base, meta.size));
            }
        }
    }
    {
        let g = TITLE_REGIONS.lock().unwrap_or_else(PoisonError::into_inner);
        for (&base, &r) in g.iter() {
            if base != 0 && r.size > 0 {
                tracked.push((base, r.size));
            }
        }
    }
    if let Some(uma) = crate::gpu::uma::get() {
        for (base, len) in uma.sparse_window_ranges() {
            if base != 0 && len > 0 {
                tracked.push((base, len));
            }
        }
    }

    let non_phys = zero_scan::subtract_ranges(&tracked, &exclude);
    let committed_virtual = unsafe { committed_bytes_in_ranges(&non_phys) };
    let lazy_sparse = lazy::sparse_bytes_in_ranges(&non_phys);
    combine_guest_used_bytes(phys_live_bytes, committed_virtual, lazy_sparse, xmem_heap_live_bytes())
}

pub(super) fn reported_title_used_bytes(limit: u64) -> u64 {
    let used = if guest_memory_status_enabled() {
        guest_allocated_bytes()
    } else {
        process_private_bytes()
    };
    used.min(limit)
}

unsafe fn fill_title_memory_status(buf: *mut TitleMemoryStatusT) -> Option<(u64, u64, u64)> {
    if buf.is_null() || (*buf).dw_length < std::mem::size_of::<TitleMemoryStatusT>() as u32 {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return None;
    }
    let total = crate::state::config().title_memory_budget_mb() * 1024 * 1024;
    let used = reported_title_used_bytes(total);
    let avail = total - used;
    let b = &mut *buf;
    b.total = total;
    b.avail = avail;
    b.legacy_used = 0;
    b.legacy_peak = 0;
    b.legacy_avail = 0;
    b.title_used = used;
    b.title_avail = avail;
    b.legacy_page_table_used = 0;
    b.title_page_table_used = 0;
    Some((total, avail, used))
}

pub unsafe extern "system" fn TitleMemoryStatus(buf: *mut TitleMemoryStatusT) -> BOOL {
    let Some((total, avail, used)) = fill_title_memory_status(buf) else { return 0 };
    record_memory_query(&MEM_QUERY_TMS, "TitleMemoryStatus", total, avail, used, 0, false);
    1
}

pub unsafe extern "system" fn JobTitleMemoryStatus(buf: *mut TitleMemoryStatusT) -> BOOL {
    let Some((total, avail, used)) = fill_title_memory_status(buf) else { return 0 };
    record_memory_query(&MEM_QUERY_JTMS, "JobTitleMemoryStatus", total, avail, used, 0, false);
    1
}

pub unsafe extern "system" fn ToolingMemoryStatus(buf: *mut u32) -> BOOL {
    if buf.is_null() || *buf < 40 {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    std::ptr::write_bytes((buf as *mut u8).add(8), 0, 32);
    1
}

/// `BOOL XMemIsToolsMemAvailable()`: whether tooling (debug) memory is available on the console.
/// Returns FALSE (0) in retail title execution.
pub unsafe extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

#[cfg(test)]
mod xmem_tests {
    use super::*;

    #[test]
    fn xmem_heap_memory_type_3_uses_cpu_heap() {
        assert!(XAllocAttrs::decode(0).is_heap());
        assert!(XAllocAttrs::decode(0x6400_0000).is_heap());
        assert!(XAllocAttrs::decode(0x6000_0000).is_heap());
        assert!(!XAllocAttrs::decode(0x2000_0000).is_heap());
        assert!(!XAllocAttrs::decode(0x4000_0000).is_heap());
        unsafe {
            let p = XMemAllocDefault(0xc0, 0x6400_0000);
            assert!(!p.is_null());
            assert_eq!(p as usize % 16, 0);
            let mut mbi = std::mem::zeroed::<mem::MEMORY_BASIC_INFORMATION>();
            assert_ne!(mem::VirtualQuery(p, &mut mbi, std::mem::size_of_val(&mbi)), 0);
            assert_ne!(mbi.AllocationBase, p, "small memory_type=3 alloc must come from CPU heap, not VirtualAlloc");
            XMemFreeDefault(p, 0x6000_0000);
        }
    }
}
