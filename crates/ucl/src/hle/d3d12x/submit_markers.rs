//! Per-list `MARKER_IN` / `MARKER_OUT` GPU progress markers (`UCL_SUBMIT_MARKERS=1`).
//!
//! When the driver removes a device without DRED auto-breadcrumbs, UCL still needs to know which
//! command list the GPU had entered (or stopped before) on every queue. With
//! `UCL_SUBMIT_MARKERS=1` each recorded command list (title and UCL-internal) gets a non-zero
//! `serial` and emits two `WriteBufferImmediate` markers into a 128 KiB CPU-visible marker ring
//! (`8192` slots × `16` B: `[in_word, out_word, ei_ord, reserved]`):
//! - `MARKER_IN` at list start (`CreateCommandList` / `Reset`) writing `serial` to `in_word`
//! - `MARKER_OUT` right before `Close` writing `serial` to `out_word`
//! - With `UCL_DRED_EI=1`, one `MARKER_IN` before each title compute / non-two-pass
//!   `ExecuteIndirect` writing its 1-based ordinal to `ei_ord` (re-armed to `0` on submit)
//!
//! Backing memory: a dedicated 128 KiB `VirtualAlloc` range opened via
//! `ID3D12Device3::OpenExistingHeapFromAddress` and placed in `D3D12_RESOURCE_STATE_COMMON`
//! (`ALLOW_CROSS_ADAPTER`), so OS-owned process pages survive device removal without `Map` and
//! implicitly promote `COMMON -> COPY_DEST` (and decay back to `COMMON`) across DIRECT, COMPUTE,
//! and COPY queues with no extra resource barriers. If `OpenExistingHeapFromAddress` is
//! unavailable (e.g. `E_NOTIMPL` on WARP), it falls back to a persistently mapped `READBACK`
//! buffer (`COPY_DEST`). All post-removal reads use `ReadProcessMemory` with brief retry.
//!
//! Per-execution arming, FIFO fence proof & resubmission ambiguity:
//! Because marker values are baked into command lists at record time, a second execution of the
//! same recording could look complete from the first execution's words. Right before each native
//! `ExecuteCommandLists`, the CPU zeroes `(in_word, out_word)` for every non-overlapped list in
//! the call and records `(serial, submit_seq)` per list. Completion is proven in FIFO order per
//! queue using only fences signalled exclusively and strictly monotonically by that same queue
//! (never shared across queues or signalled on the CPU). If a recording's prior execution fence is
//! unfinished or unknown (or its recording metadata is unknown) when re-arming, the ambiguity bit
//! is latched on the submit entry and preserved even if the earlier execution later retires: the
//! report prints `"ambiguous (re-armed while an earlier execution was in flight)"` with no IN/OUT
//! verdict.
//!
//! Hot-path cost when enabled: per recorded command, one thread-local pointer hit and two relaxed
//! atomic stores (no global mutex); per list, two `WriteBufferImmediate` calls; per native submit,
//! one `STATE` lock (two only when a resubmitted recording has an unretired prior execution,
//! looking only at its owning queue(s) from that submit onward) and one 8-byte atomic store per
//! list. Off by default (`UCL_SUBMIT_MARKERS` unset): one cached `OnceLock` read, zero allocation,
//! zero extra commands.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// Number of 16-byte slots in the marker ring (`>= 4096`; `8192 * 16 = 131072` B = two 64 KiB
/// `VirtualAlloc` granularity pages). Each slot holds `[in_word, out_word, ei_ord, reserved]`.
pub(super) const RING_SLOTS: usize = 8192;
pub(super) const SLOT_BYTES: usize = 16;
const RING_BYTES: usize = RING_SLOTS * SLOT_BYTES;

/// Maximum per-queue native submits retained in memory (enough for any backlog of unfinished work).
const MAX_SUBMITS_PER_QUEUE: usize = 512;
/// Maximum inactive per-recording metadata entries retained (`> RING_SLOTS`). Recordings still
/// referenced by `active` are pinned and never evicted while live.
const MAX_RECORDINGS: usize = 32768;
/// Maximum lists printed per queue in the removal dump (suspect list beyond the cap is still shown).
pub(super) const MAX_LISTS_PER_QUEUE: usize = 64;
/// Distinct exclusive fences tracked directly per submit record (FIFO propagation covers earlier
/// submits whose own transient fences were evicted).
const MAX_SIGNALS_PER_SUBMIT: usize = 4;
/// Shard count for cross-thread `note_op` lookup fallback (only allocated when switch is on).
const COUNTER_SHARDS: usize = 64;
/// Maximum tracked per-fence signaller entries (`> gpu_history::fences::MOST`).
const MAX_FENCE_SIGNALLERS: usize = 8192;
/// Maximum probed EI notes retained per list recording for the no-breadcrumb fallback.
const MAX_EI_PROBES_PER_LIST: usize = 256;
/// Maximum probed EI entries returned by the no-breadcrumb removal fallback.
const MAX_UNFINISHED_EI_PROBES: usize = 64;
/// Maximum compute / non-two-pass EI summary entries retained per list recording
/// (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`).
pub(super) const MAX_COMPUTE_EIS_PER_LIST: usize = 1024;

fn parse_switch(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1" | "true" | "on"))
}

/// Whether `UCL_SUBMIT_MARKERS=1` is enabled. Cached in a `OnceLock`; off = zero allocation and
/// zero GPU commands.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("UCL_SUBMIT_MARKERS").ok();
        parse_switch(raw.as_deref())
    })
}

pub(super) fn slot_of(serial: u32) -> usize {
    (serial as usize) % RING_SLOTS
}

thread_local! {
    /// Suppresses title `real::cl_reset`/`real::cl_close` submit-marker hooks while UCL's own
    /// `reset_ucl_list`/`close_ucl_list` runs on an adopted internal list.
    static IN_UCL_LIST_LIFECYCLE: Cell<bool> = const { Cell::new(false) };
    /// Thread-local cache of `(list_ptr, counters)` so per-command `note_op` pays zero locks on
    /// single-threaded command list recording.
    static LAST_COUNTERS: RefCell<Option<(usize, Arc<OpCounters>)>> = const { RefCell::new(None) };
}

pub(super) fn in_ucl_lifecycle() -> bool {
    IN_UCL_LIST_LIFECYCLE.with(Cell::get)
}

fn with_ucl_lifecycle<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            IN_UCL_LIST_LIFECYCLE.with(|c| c.set(self.0));
        }
    }
    let prev = IN_UCL_LIST_LIFECYCLE.with(|c| c.replace(true));
    let _reset = Reset(prev);
    f()
}

/// RAII guard for short-lived unadopted UCL command lists so their `active[ptr]` mapping is always
/// cleared before the COM object is released and its heap address can be reused.
pub(super) struct UclListGuard(usize);

impl UclListGuard {
    pub(super) fn new(list: *mut c_void) -> Self {
        Self(list as usize)
    }
}

impl Drop for UclListGuard {
    fn drop(&mut self) {
        if self.0 != 0 {
            forget_list(self.0 as *mut c_void);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Origin {
    Title,
    Ucl(&'static str),
}

impl Origin {
    fn label(self) -> &'static str {
        match self {
            Origin::Title => "title",
            Origin::Ucl(tag) => tag,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueueKind {
    Direct,
    Compute,
    Copy,
    Other(i32),
}

impl QueueKind {
    fn from_d3d(ty: D3D12_COMMAND_LIST_TYPE) -> Self {
        match ty {
            D3D12_COMMAND_LIST_TYPE_DIRECT => QueueKind::Direct,
            D3D12_COMMAND_LIST_TYPE_COMPUTE => QueueKind::Compute,
            D3D12_COMMAND_LIST_TYPE_COPY => QueueKind::Copy,
            other => QueueKind::Other(other.0),
        }
    }

    fn label(self) -> &'static str {
        match self {
            QueueKind::Direct => "direct",
            QueueKind::Compute => "compute",
            QueueKind::Copy => "copy",
            QueueKind::Other(_) => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum OpKind {
    #[default]
    None = 0,
    Draw = 1,
    Dispatch = 2,
    DispatchMesh = 3,
    ExecuteIndirect = 4,
    Copy = 5,
    Clear = 6,
    Barrier = 7,
    Resolve = 8,
    WriteImm = 9,
}

impl OpKind {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => OpKind::Draw,
            2 => OpKind::Dispatch,
            3 => OpKind::DispatchMesh,
            4 => OpKind::ExecuteIndirect,
            5 => OpKind::Copy,
            6 => OpKind::Clear,
            7 => OpKind::Barrier,
            8 => OpKind::Resolve,
            9 => OpKind::WriteImm,
            _ => OpKind::None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            OpKind::None => "none",
            OpKind::Draw => "draw",
            OpKind::Dispatch => "dispatch",
            OpKind::DispatchMesh => "dispatch_mesh",
            OpKind::ExecuteIndirect => "ei",
            OpKind::Copy => "copy",
            OpKind::Clear => "clear",
            OpKind::Barrier => "barrier",
            OpKind::Resolve => "resolve",
            OpKind::WriteImm => "write_imm",
        }
    }
}

/// Lock-free per-recording command counters updated via relaxed atomics from `note_op`.
#[derive(Debug)]
struct OpCounters {
    active: AtomicBool,
    draws: AtomicU32,
    dispatches: AtomicU32,
    ei: AtomicU32,
    copies: AtomicU32,
    last_op: AtomicU32,
}

impl Default for OpCounters {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(true),
            draws: AtomicU32::new(0),
            dispatches: AtomicU32::new(0),
            ei: AtomicU32::new(0),
            copies: AtomicU32::new(0),
            last_op: AtomicU32::new(0),
        }
    }
}

impl OpCounters {
    fn note(&self, kind: OpKind) {
        match kind {
            OpKind::Draw | OpKind::DispatchMesh => {
                self.draws.fetch_add(1, Ordering::Relaxed);
            }
            OpKind::Dispatch => {
                self.dispatches.fetch_add(1, Ordering::Relaxed);
            }
            OpKind::ExecuteIndirect => {
                self.ei.fetch_add(1, Ordering::Relaxed);
            }
            OpKind::Copy | OpKind::Resolve => {
                self.copies.fetch_add(1, Ordering::Relaxed);
            }
            OpKind::None | OpKind::Clear | OpKind::Barrier | OpKind::WriteImm => {}
        }
        self.last_op.store(kind as u32, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (u32, u32, u32, u32, OpKind) {
        (
            self.draws.load(Ordering::Relaxed),
            self.dispatches.load(Ordering::Relaxed),
            self.ei.load(Ordering::Relaxed),
            self.copies.load(Ordering::Relaxed),
            OpKind::from_u32(self.last_op.load(Ordering::Relaxed)),
        )
    }
}

static ACTIVE_COUNTERS: OnceLock<Box<[Mutex<HashMap<usize, Arc<OpCounters>>>]>> = OnceLock::new();

fn counter_shards() -> &'static [Mutex<HashMap<usize, Arc<OpCounters>>>] {
    ACTIVE_COUNTERS
        .get_or_init(|| {
            (0..COUNTER_SHARDS)
                .map(|_| Mutex::new(HashMap::new()))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
        .as_ref()
}

fn shard_idx(list: usize) -> usize {
    ((list >> 4) ^ (list >> 12)) & (COUNTER_SHARDS - 1)
}

fn set_active_counters(list: usize, counters: Arc<OpCounters>) {
    let shard = &counter_shards()[shard_idx(list)];
    let prev = shard
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(list, Arc::clone(&counters));
    if let Some(old) = prev {
        old.active.store(false, Ordering::Relaxed);
    }
    LAST_COUNTERS.with(|c| {
        *c.borrow_mut() = Some((list, counters));
    });
}

fn clear_thread_local_counters(list: usize) {
    LAST_COUNTERS.with(|c| {
        let mut slot = c.borrow_mut();
        if slot.as_ref().is_some_and(|&(p, _)| p == list) {
            *slot = None;
        }
    });
}

fn remove_active_counters(list: usize) {
    clear_thread_local_counters(list);
    if let Some(shards) = ACTIVE_COUNTERS.get() {
        let removed = shards[shard_idx(list)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&list);
        if let Some(old) = removed {
            old.active.store(false, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Debug)]
struct ListSummary {
    queue_type: QueueKind,
    origin: Origin,
    counters: Arc<OpCounters>,
    marker_in_emitted: bool,
    marker_out_emitted: bool,
}

impl ListSummary {
    fn new(queue_type: QueueKind, origin: Origin, counters: Arc<OpCounters>) -> Self {
        Self {
            queue_type,
            origin,
            counters,
            marker_in_emitted: false,
            marker_out_emitted: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RingBacking {
    OpenExistingHeap,
    ReadbackFallback,
}

impl RingBacking {
    fn label(self) -> &'static str {
        match self {
            RingBacking::OpenExistingHeap => "OpenExistingHeapFromAddress",
            RingBacking::ReadbackFallback => "READBACK fallback",
        }
    }
}

struct MarkerRing {
    dev: usize,
    cpu: usize,
    gpu_va: u64,
    backing: RingBacking,
    /// Kept alive for process lifetime on the global singleton; dropped cleanly in unit tests.
    _res: ID3D12Resource,
    _heap: Option<ID3D12Heap>,
    /// OS `VirtualAlloc` base pointer when `backing == OpenExistingHeap` (freed in test `destroy`).
    #[cfg(test)]
    os_mem: usize,
}

unsafe impl Send for MarkerRing {}
unsafe impl Sync for MarkerRing {}

impl MarkerRing {
    unsafe fn create(dev: &ID3D12Device, log_creation: bool) -> Option<Self> {
        let ring = super::title_textures::own_work(|| {
            super::gpu_history::not_followed(|| {
                Self::try_open_existing(dev).or_else(|| Self::try_readback(dev))
            })
        })?;
        if log_creation {
            crate::xlog_info!(
                "D3D12.X: submit-markers: ring ready ({RING_SLOTS} slots of {SLOT_BYTES} B = {} KiB, {}, CPU {:#x}, GPU VA {:#x})",
                RING_BYTES >> 10,
                ring.backing.label(),
                ring.cpu,
                ring.gpu_va,
            );
        }
        Some(ring)
    }

    unsafe fn try_open_existing(dev: &ID3D12Device) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        let dev3: ID3D12Device3 = dev.cast().ok()?;
        let mem = VirtualAlloc(std::ptr::null(), RING_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if mem.is_null() {
            return None;
        }
        let heap = match dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(mem) {
            Ok(h) => h,
            Err(_) => {
                let _ = VirtualFree(mem, 0, MEM_RELEASE);
                return None;
            }
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: RING_BYTES as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        };
        let mut res: Option<ID3D12Resource> = None;
        if dev
            .CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
            .is_err()
        {
            drop(heap);
            let _ = VirtualFree(mem, 0, MEM_RELEASE);
            return None;
        }
        let Some(res) = res else {
            drop(heap);
            let _ = VirtualFree(mem, 0, MEM_RELEASE);
            return None;
        };
        let _ = res.SetName(windows::core::w!("ucl submit markers ring"));
        let gpu_va = res.GetGPUVirtualAddress();
        Some(Self {
            dev: dev.as_raw() as usize,
            cpu: mem as usize,
            gpu_va,
            backing: RingBacking::OpenExistingHeap,
            _res: res,
            _heap: Some(heap),
            #[cfg(test)]
            os_mem: mem as usize,
        })
    }

    unsafe fn try_readback(dev: &ID3D12Device) -> Option<Self> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: RING_BYTES as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut res: Option<ID3D12Resource> = None;
        if let Err(e) = dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut res,
        ) {
            crate::xlog_warn!("D3D12.X: submit-markers: READBACK fallback allocation failed: {e}");
            return None;
        }
        let res = res?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if let Err(e) = res.Map(0, None, Some(&mut ptr)) {
            crate::xlog_warn!("D3D12.X: submit-markers: READBACK Map failed: {e}");
            return None;
        }
        if ptr.is_null() {
            return None;
        }
        std::ptr::write_bytes(ptr as *mut u8, 0, RING_BYTES);
        let _ = res.SetName(windows::core::w!("ucl submit markers ring"));
        let gpu_va = res.GetGPUVirtualAddress();
        Some(Self {
            dev: dev.as_raw() as usize,
            cpu: ptr as usize,
            gpu_va,
            backing: RingBacking::ReadbackFallback,
            _res: res,
            _heap: None,
            #[cfg(test)]
            os_mem: 0,
        })
    }

    #[cfg(test)]
    unsafe fn destroy(self) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        let mem = self.os_mem;
        let backing = self.backing;
        drop(self._res);
        drop(self._heap);
        if backing == RingBacking::OpenExistingHeap && mem != 0 {
            let start = Instant::now();
            let mut freed = VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
            while freed == 0 && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
                freed = VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }

    fn slot_gpu_vas(&self, serial: u32) -> (u64, u64) {
        let base = self.gpu_va + (slot_of(serial) * SLOT_BYTES) as u64;
        (base, base + 4)
    }

    fn slot_ei_ord_va(&self, serial: u32) -> u64 {
        self.gpu_va + (slot_of(serial) * SLOT_BYTES) as u64 + 8
    }

    /// Zero `(in_word, out_word, ei_ord, reserved)` on the CPU right before native
    /// `ExecuteCommandLists`.
    fn arm_slot(&self, serial: u32) {
        let off = slot_of(serial) * SLOT_BYTES;
        unsafe {
            let w0 = (self.cpu + off) as *const AtomicU64;
            let w1 = (self.cpu + off + 8) as *const AtomicU64;
            (*w0).store(0, Ordering::Release);
            (*w1).store(0, Ordering::Release);
        }
        fence(Ordering::Release);
    }

    /// Read `(in_word, out_word, ei_ord)` defensively through `ReadProcessMemory` (retrying
    /// briefly on transient failure under load) so post-removal reads never fault even if a
    /// driver unmapped a fallback READBACK page.
    fn read_slot_full_rpm(&self, serial: u32) -> Option<(u32, u32, u32)> {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let off = slot_of(serial) * SLOT_BYTES;
        let mut raw = [0u32; 4];
        for attempt in 0..3 {
            let mut got = 0usize;
            let ok = unsafe {
                ReadProcessMemory(
                    GetCurrentProcess(),
                    (self.cpu + off) as *const c_void,
                    raw.as_mut_ptr() as *mut c_void,
                    SLOT_BYTES,
                    &mut got,
                )
            };
            if ok != 0 && got == SLOT_BYTES {
                return Some((raw[0], raw[1], raw[2]));
            }
            if attempt < 2 {
                std::thread::yield_now();
            }
        }
        None
    }

    fn read_slot_rpm(&self, serial: u32) -> Option<(u32, u32)> {
        self.read_slot_full_rpm(serial).map(|(in_w, out_w, _)| (in_w, out_w))
    }
}

static RING: OnceLock<Option<MarkerRing>> = OnceLock::new();
static NEXT_SERIAL: AtomicU32 = AtomicU32::new(1);

fn alloc_serial() -> u32 {
    loop {
        let s = NEXT_SERIAL.fetch_add(1, Ordering::Relaxed);
        if s != 0 {
            return s;
        }
    }
}

unsafe fn device_of_list(list: *mut c_void) -> Option<ID3D12Device> {
    let raw = super::real::device_raw();
    if let Some(dev) = ID3D12Device::from_raw_borrowed(&raw) {
        return Some(dev.clone());
    }
    if list.is_null() {
        return None;
    }
    const PC_GET_DEVICE: usize = 7;
    type GetDevFn = unsafe extern "system" fn(*mut c_void, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: GetDevFn = std::mem::transmute(super::gpu_profile::pc_fn(list, PC_GET_DEVICE));
    let mut out: *mut c_void = std::ptr::null_mut();
    if f(list, &ID3D12Device::IID, &mut out) >= 0 && !out.is_null() {
        Some(ID3D12Device::from_raw(out))
    } else {
        None
    }
}

unsafe fn ring_for_device(dev: &ID3D12Device) -> Option<&'static MarkerRing> {
    let ring = RING.get_or_init(|| MarkerRing::create(dev, true)).as_ref()?;
    if ring.dev == dev.as_raw() as usize {
        Some(ring)
    } else {
        None
    }
}

unsafe fn ring_for_list(list: *mut c_void) -> Option<&'static MarkerRing> {
    if let Some(opt) = RING.get() {
        return opt.as_ref();
    }
    let dev = device_of_list(list)?;
    ring_for_device(&dev)
}

/// Compact per-title-EI summary recorded for compute / non-two-pass `ExecuteIndirect` calls
/// (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ComputeEiEntry {
    pub(super) ord: u32,
    pub(super) kind: &'static str,
    pub(super) pso: usize,
    pub(super) cs_hash: u64,
    pub(super) pieces: u32,
    pub(super) rounds: u32,
    pub(super) has_whole: bool,
    pub(super) max_count: u32,
    pub(super) has_count_buf: bool,
    pub(super) args_va: u64,
}

/// Input metadata passed to `stamp_compute_ei` before assigning the 1-based `ord`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ComputeEiMeta {
    pub(super) kind: &'static str,
    pub(super) pso: usize,
    pub(super) cs_hash: u64,
    pub(super) pieces: u32,
    pub(super) rounds: u32,
    pub(super) has_whole: bool,
    pub(super) max_count: u32,
    pub(super) has_count_buf: bool,
    pub(super) args_va: u64,
}

#[derive(Clone, Debug)]
struct Recording {
    summary: ListSummary,
    /// True once this recording has been submitted at least once (used to mark no-breadcrumb EI
    /// probes on any later execution as `ambiguous (earlier execution)`).
    ever_executed: bool,
    /// Distinct `(queue, highest_submit_seq)` pairs where this recording has a prior execution
    /// not yet proven retired (normally empty or length 1).
    unretired_execs: Vec<(usize, u64)>,
    /// Retained deduplicated probed EI notes (at most `MAX_EI_PROBES_PER_LIST`, preferring `k == 0`).
    ei_probes: Vec<Arc<super::dred::EiNote>>,
    /// Most recent distinct probe `seq` attached to this recording (O(1) fast path for adjacent
    /// compute/mesh notes sharing one probe `seq`).
    last_ei_probe_seq: u64,
    /// Total distinct probed EIs observed on this recording (`> ei_probes.len()` when tail dropped).
    ei_probes_total: u32,
    /// Bounded CPU summaries of compute / non-two-pass title EIs stamped on this recording
    /// (at most `MAX_COMPUTE_EIS_PER_LIST`, indexed by `ord - 1`).
    compute_eis: Vec<ComputeEiEntry>,
    /// Total compute / non-two-pass title EIs stamped on this recording.
    compute_eis_total: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FenceSignaller {
    /// Monotonic generation assigned when this fence pointer entered tracking (isolates reused
    /// addresses from earlier submits' `signals_after` entries).
    gen: u64,
    /// Queue that exclusively owns this fence (`0` = CPU / disqualified).
    owner_queue: usize,
    /// Highest signal value observed on `owner_queue` so far.
    max_value: u64,
    /// True while only `owner_queue` (never another queue or the CPU) has signalled this fence.
    /// An initial `Signal(F, 0)` or non-increasing signal on `owner_queue` is not attached as a
    /// proof, but keeps `exclusive = true` so later strictly higher signals remain sound proofs.
    exclusive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SubmitEntry {
    list: usize,
    serial: u32,
    overlapped_at_submit: bool,
    /// True when this recording had already been executed at least once before this submit.
    /// Re-arming clears only the list's IN/OUT words, not EI probe slots, so a no-breadcrumb EI
    /// verdict for a repeated execution must be treated as ambiguous.
    multi_exec: bool,
}

#[derive(Clone, Debug)]
struct SubmitRecord {
    submit_seq: u64,
    at: f64,
    thread: u32,
    entries: Vec<SubmitEntry>,
    /// Earliest exclusive `(fence_ptr, fence_gen, value)` signals seen on this queue after this
    /// submit (up to `MAX_SIGNALS_PER_SUBMIT`). FIFO propagation via `queue_completed_up_to`
    /// proves completion for earlier submits even if their own transient fences were evicted.
    signals_after: Vec<(usize, u64, u64)>,
}

#[derive(Default, Clone)]
struct QueueLog {
    next_seq: u64,
    /// Highest `submit_seq` on this queue already proven retired by an exclusive signal of this
    /// queue (monotonic FIFO watermark).
    retired_up_to: u64,
    submits: VecDeque<SubmitRecord>,
}

#[derive(Clone)]
struct Tracker {
    /// Current PC list raw pointer -> active recording serial.
    active: HashMap<usize, u32>,
    /// Metadata for live (`active`) and recent inactive recordings (`serial -> Recording`).
    recordings: HashMap<u32, Recording>,
    /// Inactive serials eligible for FIFO eviction once `recordings.len() > MAX_RECORDINGS`.
    evictable: VecDeque<u32>,
    /// Last recording `serial` armed/submitted into each ring slot.
    slot_owner: Vec<u32>,
    /// Next generation id for `fence_signallers`.
    next_fence_gen: u64,
    /// Bounded per-fence signaller exclusivity and monotonic-max tracking.
    fence_signallers: HashMap<usize, FenceSignaller>,
    /// Insertion order `(fence_ptr, gen)` for bounding `fence_signallers`.
    fence_signaller_order: VecDeque<(usize, u64)>,
    /// Per-queue native submit logs.
    queues: BTreeMap<usize, QueueLog>,
}

impl Default for Tracker {
    fn default() -> Self {
        Self {
            active: HashMap::new(),
            recordings: HashMap::new(),
            evictable: VecDeque::new(),
            slot_owner: vec![0u32; RING_SLOTS],
            next_fence_gen: 0,
            fence_signallers: HashMap::new(),
            fence_signaller_order: VecDeque::new(),
            queues: BTreeMap::new(),
        }
    }
}

impl Tracker {
    fn trim_evictable(&mut self) {
        // Serials are strictly monotonic and enter `evictable` only after leaving `active`.
        while self.recordings.len() > MAX_RECORDINGS {
            let Some(old) = self.evictable.pop_front() else { break };
            self.recordings.remove(&old);
        }
    }

    fn trim_fence_signallers(&mut self) {
        while self.fence_signallers.len() > MAX_FENCE_SIGNALLERS {
            let Some((old_ptr, old_gen)) = self.fence_signaller_order.pop_front() else { break };
            if self.fence_signallers.get(&old_ptr).is_some_and(|fs| fs.gen == old_gen) {
                self.fence_signallers.remove(&old_ptr);
            }
        }
        if self.fence_signaller_order.len() > MAX_FENCE_SIGNALLERS * 2 {
            self.fence_signaller_order.retain(|&(p, g)| {
                self.fence_signallers.get(&p).is_some_and(|fs| fs.gen == g)
            });
        }
    }

    fn alloc_fence_gen(&mut self) -> u64 {
        self.next_fence_gen = self.next_fence_gen.wrapping_add(1).max(1);
        self.next_fence_gen
    }

    fn begin_recording(
        &mut self,
        serial: u32,
        list: usize,
        ty: QueueKind,
        origin: Origin,
        counters: Arc<OpCounters>,
    ) {
        if let Some(prev) = self.active.insert(list, serial) {
            if prev != serial {
                self.evictable.push_back(prev);
            }
        }
        self.recordings.insert(
            serial,
            Recording {
                summary: ListSummary::new(ty, origin, counters),
                ever_executed: false,
                unretired_execs: Vec::new(),
                ei_probes: Vec::new(),
                last_ei_probe_seq: 0,
                ei_probes_total: 0,
                compute_eis: Vec::new(),
                compute_eis_total: 0,
            },
        );
        self.trim_evictable();
    }

    fn record_compute_ei(&mut self, list: usize, meta: ComputeEiMeta) -> Option<(u32, u32)> {
        let &serial = self.active.get(&list)?;
        let rec = self.recordings.get_mut(&serial)?;
        let ord = rec.compute_eis_total.saturating_add(1);
        rec.compute_eis_total = ord;
        if rec.compute_eis.len() < MAX_COMPUTE_EIS_PER_LIST {
            rec.compute_eis.push(ComputeEiEntry {
                ord,
                kind: meta.kind,
                pso: meta.pso,
                cs_hash: meta.cs_hash,
                pieces: meta.pieces,
                rounds: meta.rounds,
                has_whole: meta.has_whole,
                max_count: meta.max_count,
                has_count_buf: meta.has_count_buf,
                args_va: meta.args_va,
            });
        }
        Some((serial, ord))
    }

    fn attach_ei_probe(&mut self, list: usize, note: Arc<super::dred::EiNote>) {
        let Some(p) = note.probe else { return };
        let Some(&serial) = self.active.get(&list) else { return };
        let Some(rec) = self.recordings.get_mut(&serial) else { return };
        if rec.last_ei_probe_seq == p.seq {
            if let Some(last) = rec.ei_probes.last_mut() {
                if last.probe.is_some_and(|lp| lp.seq == p.seq) && last.k != 0 && note.k == 0 {
                    *last = note;
                }
            }
            return;
        }
        if let Some(existing) = rec
            .ei_probes
            .iter_mut()
            .find(|n| n.probe.is_some_and(|ep| ep.seq == p.seq))
        {
            if existing.k != 0 && note.k == 0 {
                *existing = note;
            }
            return;
        }
        rec.last_ei_probe_seq = p.seq;
        rec.ei_probes_total = rec.ei_probes_total.saturating_add(1);
        if rec.ei_probes.len() < MAX_EI_PROBES_PER_LIST {
            rec.ei_probes.push(note);
        }
    }

    fn set_marker_in(&mut self, serial: u32) {
        if let Some(rec) = self.recordings.get_mut(&serial) {
            rec.summary.marker_in_emitted = true;
        }
    }

    /// Return `Some(serial)` if `list` has an active recording whose `MARKER_OUT` has not yet
    /// been emitted, otherwise `None` (making `end_list` strictly idempotent).
    fn pending_end_serial(&self, list: usize) -> Option<u32> {
        let &serial = self.active.get(&list)?;
        let rec = self.recordings.get(&serial)?;
        (!rec.summary.marker_out_emitted).then_some(serial)
    }

    fn set_marker_out(&mut self, serial: u32) {
        if let Some(rec) = self.recordings.get_mut(&serial) {
            rec.summary.marker_out_emitted = true;
        }
    }

    fn forget_list(&mut self, list: usize) {
        if let Some(prev) = self.active.remove(&list) {
            self.evictable.push_back(prev);
            self.trim_evictable();
        }
    }

    fn forget_fence(&mut self, fence: usize) {
        self.fence_signallers.remove(&fence);
    }

    fn fence_is_live_exclusive(&self, queue: usize, fence: usize, sig_gen: u64) -> bool {
        self.fence_signallers
            .get(&fence)
            .is_some_and(|fs| fs.exclusive && fs.owner_queue == queue && fs.gen == sig_gen)
    }

    fn tag_completed_snapshot(&self, raw: &HashMap<usize, u64>) -> HashMap<(usize, u64), u64> {
        raw.iter()
            .filter_map(|(&f, &v)| self.fence_signallers.get(&f).map(|fs| ((f, fs.gen), v)))
            .collect()
    }

    fn fence_proves_queue(
        &self,
        queue: usize,
        fence: usize,
        sig_gen: u64,
        val: u64,
        completed: &HashMap<(usize, u64), u64>,
    ) -> bool {
        self.fence_is_live_exclusive(queue, fence, sig_gen)
            && completed.get(&(fence, sig_gen)).is_some_and(|&done| done >= val)
    }

    /// Highest `submit_seq` on `queue` proven complete by an exclusive, strictly rising signal of
    /// `queue` itself (or cached in `q.retired_up_to`). By D3D12 queue FIFO order, every submit
    /// with `submit_seq <= returned` on `queue` has also completed.
    fn queue_completed_up_to(&self, queue: usize, completed: &HashMap<(usize, u64), u64>) -> u64 {
        let Some(q) = self.queues.get(&queue) else { return 0 };
        for sub in q.submits.iter().rev() {
            if sub.submit_seq <= q.retired_up_to {
                break;
            }
            if sub
                .signals_after
                .iter()
                .any(|&(f, g, v)| self.fence_proves_queue(queue, f, g, v, completed))
            {
                return sub.submit_seq;
            }
        }
        q.retired_up_to
    }

    /// Collect exclusive `(fence, gen)` pairs needed to decide whether any resubmitted serial in
    /// `lists` still has an unretired prior execution. Inspects only the owning queue(s) recorded
    /// in each serial's `unretired_execs`, starting from that submit onward (O(1) offset).
    fn fences_to_check_for_resubmit(&self, lists: &[usize]) -> Vec<(usize, u64)> {
        let mut fences: HashSet<(usize, u64)> = HashSet::new();
        for &list in lists {
            let Some(&serial) = self.active.get(&list) else { continue };
            if serial == 0 {
                continue;
            }
            let Some(rec) = self.recordings.get(&serial).filter(|r| !r.unretired_execs.is_empty()) else {
                continue;
            };
            for &(qptr, target_seq) in &rec.unretired_execs {
                let Some(q) = self.queues.get(&qptr) else { continue };
                if target_seq <= q.retired_up_to {
                    continue;
                }
                let Some(first_seq) = q.submits.front().map(|s| s.submit_seq) else {
                    continue;
                };
                let pos = target_seq.saturating_sub(first_seq) as usize;
                for sub in q.submits.iter().skip(pos) {
                    for &(f, sig_gen, _) in &sub.signals_after {
                        if self.fence_is_live_exclusive(qptr, f, sig_gen) {
                            fences.insert((f, sig_gen));
                        }
                    }
                }
            }
        }
        fences.into_iter().collect()
    }

    /// Record one native `ExecuteCommandLists` before entering the driver, detect resubmission
    /// overlap using FIFO queue-exclusive fence proofs on only the owning queue(s), arm
    /// non-overlapped slots via `arm_slot`, and return the per-list serials.
    fn record_submit(
        &mut self,
        queue: usize,
        lists: &[usize],
        at: f64,
        thread: u32,
        completed: &HashMap<(usize, u64), u64>,
        mut arm_slot: impl FnMut(u32),
    ) -> Vec<u32> {
        let serials: Vec<u32> = lists
            .iter()
            .map(|&l| self.active.get(&l).copied().unwrap_or(0))
            .collect();

        // Check for duplicate non-zero serials inside this single ExecuteCommandLists batch.
        let mut batch_counts: HashMap<u32, usize> = HashMap::new();
        for &s in &serials {
            if s != 0 {
                *batch_counts.entry(s).or_default() += 1;
            }
        }

        let submit_seq = self.queues.get(&queue).map_or(1, |q| q.next_seq + 1);
        let mut done_up_to: HashMap<usize, u64> = HashMap::new();
        let mut entries = Vec::with_capacity(lists.len());

        for (&list, &serial) in lists.iter().zip(&serials) {
            if serial == 0 {
                entries.push(SubmitEntry {
                    list,
                    serial: 0,
                    overlapped_at_submit: false,
                    multi_exec: false,
                });
                continue;
            }
            let dup_in_batch = batch_counts.get(&serial).copied().unwrap_or(0) > 1;
            let Some((ever_executed, prior_execs)) = self
                .recordings
                .get(&serial)
                .map(|r| (r.ever_executed, r.unretired_execs.clone()))
            else {
                // Unknown / evicted recording metadata: treat history as unknown -> ambiguous,
                // never arming the slot under a possibly running execution.
                entries.push(SubmitEntry { list, serial, overlapped_at_submit: true, multi_exec: true });
                continue;
            };
            let multi_exec = ever_executed || dup_in_batch;
            let mut overlapped = dup_in_batch;
            let mut still_unretired: Vec<(usize, u64)> = Vec::new();

            for (qptr, target_seq) in prior_execs {
                let q_done = *done_up_to.entry(qptr).or_insert_with(|| {
                    let done = self.queue_completed_up_to(qptr, completed);
                    if let Some(q) = self.queues.get_mut(&qptr) {
                        q.retired_up_to = q.retired_up_to.max(done);
                    }
                    done
                });
                if target_seq <= q_done {
                    continue;
                }
                overlapped = true;
                still_unretired.push((qptr, target_seq));
                // Latch overlap on unfinished prior submits of `serial` on `qptr` only.
                if qptr != queue || target_seq < submit_seq {
                    if let Some(q) = self.queues.get_mut(&qptr) {
                        if let Some(first_seq) = q.submits.front().map(|s| s.submit_seq) {
                            if target_seq >= first_seq {
                                let end_idx = (target_seq - first_seq)
                                    .min((q.submits.len() - 1) as u64) as usize;
                                for sub in q.submits.range_mut(..=end_idx).rev() {
                                    if sub.submit_seq <= q_done {
                                        break;
                                    }
                                    for e in &mut sub.entries {
                                        if e.serial == serial {
                                            e.overlapped_at_submit = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if !overlapped {
                self.slot_owner[slot_of(serial)] = serial;
                arm_slot(serial);
            }
            if let Some(slot) = still_unretired.iter_mut().find(|(q, _)| *q == queue) {
                slot.1 = submit_seq;
            } else {
                still_unretired.push((queue, submit_seq));
            }
            if let Some(rec) = self.recordings.get_mut(&serial) {
                rec.ever_executed = true;
                rec.unretired_execs = still_unretired;
            }
            entries.push(SubmitEntry { list, serial, overlapped_at_submit: overlapped, multi_exec });
        }

        let q = self.queues.entry(queue).or_default();
        q.next_seq = submit_seq;
        q.submits.push_back(SubmitRecord {
            submit_seq,
            at,
            thread,
            entries,
            signals_after: Vec::new(),
        });
        while q.submits.len() > MAX_SUBMITS_PER_QUEUE {
            q.submits.pop_front();
        }
        serials
    }

    fn note_queue_signal(
        &mut self,
        queue: usize,
        fence: usize,
        value: u64,
        completed_now: Option<u64>,
    ) {
        if queue == 0 || fence == 0 {
            return;
        }
        let proof_gen = match self.fence_signallers.get_mut(&fence) {
            Some(fs) => {
                if fs.owner_queue != queue {
                    fs.exclusive = false;
                    None
                } else if fs.exclusive && value > fs.max_value {
                    fs.max_value = value;
                    Some(fs.gen)
                } else {
                    // Non-increasing signal on owner_queue (or already disqualified): do not
                    // attach as proof, but keep `exclusive` intact for later strictly higher
                    // values on `owner_queue`.
                    None
                }
            }
            None => {
                let gen = self.alloc_fence_gen();
                // Attach a fresh entry's first signal as proof only if `value` is strictly above
                // the fence's current live completed value (covers CreateFence(initial > 0) and
                // still-alive title fences re-entering after FENCES eviction or 8192 pruning).
                let (max_value, proves) = match completed_now {
                    Some(done) if done != u64::MAX => (value.max(done), value > done),
                    _ => (value, false),
                };
                self.fence_signallers.insert(
                    fence,
                    FenceSignaller { gen, owner_queue: queue, max_value, exclusive: true },
                );
                self.fence_signaller_order.push_back((fence, gen));
                self.trim_fence_signallers();
                proves.then_some(gen)
            }
        };
        let Some(sig_gen) = proof_gen else { return };
        let Some(q) = self.queues.get_mut(&queue) else { return };
        // `signals_after.len()` is monotonically non-decreasing moving backward through unretired
        // submits, so stopping at the first full submit bounds the walk without losing any room.
        for sub in q.submits.iter_mut().rev() {
            if sub.submit_seq <= q.retired_up_to
                || sub.signals_after.len() >= MAX_SIGNALS_PER_SUBMIT
                || sub.signals_after.iter().any(|&(f, g, _)| f == fence && g == sig_gen)
            {
                break;
            }
            sub.signals_after.push((fence, sig_gen, value));
        }
    }

    fn note_cpu_signal(&mut self, fence: usize, value: u64) {
        if fence == 0 {
            return;
        }
        if let Some(fs) = self.fence_signallers.get_mut(&fence) {
            fs.exclusive = false;
            return;
        }
        let gen = self.alloc_fence_gen();
        self.fence_signallers.insert(
            fence,
            FenceSignaller { gen, owner_queue: 0, max_value: value, exclusive: false },
        );
        self.fence_signaller_order.push_back((fence, gen));
        self.trim_fence_signallers();
    }
}

static STATE: Mutex<Option<Tracker>> = Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut Tracker) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Tracker::default))
}

fn snapshot_state() -> Option<Tracker> {
    let until = Instant::now() + Duration::from_millis(100);
    let g = loop {
        match STATE.try_lock() {
            Ok(g) => break g,
            Err(TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(TryLockError::WouldBlock) if Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TryLockError::WouldBlock) => return None,
        }
    };
    g.clone()
}

unsafe fn begin_list_inner(
    ring: &MarkerRing,
    list: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    origin: Origin,
) {
    if list.is_null() || ty == D3D12_COMMAND_LIST_TYPE_BUNDLE {
        return;
    }
    let serial = alloc_serial();
    let qkind = QueueKind::from_d3d(ty);
    let counters = Arc::new(OpCounters::default());
    set_active_counters(list as usize, Arc::clone(&counters));
    with_state(|st| st.begin_recording(serial, list as usize, qkind, origin, counters));
    let (in_va, _) = ring.slot_gpu_vas(serial);
    if super::list_x::write_marker_mode(list, in_va, serial, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN) {
        with_state(|st| st.set_marker_in(serial));
    }
}

/// Start tracking a newly created or reset title command list and emit its `MARKER_IN` write.
pub(super) unsafe fn begin_list(list: *mut c_void, ty: D3D12_COMMAND_LIST_TYPE, origin: Origin) {
    if !on() || list.is_null() || ty == D3D12_COMMAND_LIST_TYPE_BUNDLE {
        return;
    }
    let Some(ring) = ring_for_list(list) else { return };
    begin_list_inner(ring, list, ty, origin);
}

/// Start tracking a newly created UCL-internal command list and emit its `MARKER_IN` write.
pub(super) unsafe fn begin_ucl_list(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    tag: &'static str,
) {
    if !on() {
        return;
    }
    let Some(ring) = ring_for_device(dev) else { return };
    let ty = list.GetType();
    begin_list_inner(ring, list.as_raw(), ty, Origin::Ucl(tag));
}

/// Reset an UCL-internal command list (suppressing adopted title `cl_reset` hooks so it never
/// begins twice) and emit its single `MARKER_IN` write under `Origin::Ucl(tag)`.
pub(super) unsafe fn reset_ucl_list(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    alloc: &ID3D12CommandAllocator,
    tag: &'static str,
) -> windows::core::Result<()> {
    with_ucl_lifecycle(|| list.Reset(alloc, None))?;
    begin_ucl_list(dev, list, tag);
    Ok(())
}

/// Record the final op, emit `MARKER_OUT` once, and close an UCL-internal command list
/// (suppressing adopted title `cl_close` hooks).
pub(super) unsafe fn close_ucl_list(
    list: &ID3D12GraphicsCommandList,
    op: OpKind,
) -> windows::core::Result<()> {
    note_op(list.as_raw(), op);
    end_list(list.as_raw());
    with_ucl_lifecycle(|| list.Close())
}

/// Record one GPU operation in the active counters for `list`.
/// Hot path when switch is on: one thread-local pointer check and two relaxed atomic ops (no
/// global `STATE` mutex). Off: one cached `OnceLock` read.
pub(super) fn note_op(list: *mut c_void, kind: OpKind) {
    if !on() || list.is_null() {
        return;
    }
    let ptr = list as usize;
    let hit = LAST_COUNTERS.with(|c| {
        if let Some((cached, ref counters)) = *c.borrow() {
            if cached == ptr && counters.active.load(Ordering::Relaxed) {
                counters.note(kind);
                return true;
            }
        }
        false
    });
    if hit {
        return;
    }
    let Some(shards) = ACTIVE_COUNTERS.get() else { return };
    let found = shards[shard_idx(ptr)]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ptr)
        .cloned();
    if let Some(counters) = found {
        counters.note(kind);
        LAST_COUNTERS.with(|c| {
            *c.borrow_mut() = Some((ptr, counters));
        });
    }
}

/// Emit `MARKER_OUT` right before `Close` for a tracked command list (strictly idempotent).
pub(super) unsafe fn end_list(list: *mut c_void) {
    if !on() || list.is_null() {
        return;
    }
    remove_active_counters(list as usize);
    let Some(serial) = with_state(|st| st.pending_end_serial(list as usize)) else {
        return;
    };
    let Some(ring) = ring_for_list(list) else { return };
    // Clear an active title predicate right before Close so MARKER_OUT is never predicated off.
    if super::list_x::predicate_armed(list) {
        super::list_x::clear_predication_raw(list);
    }
    let (_, out_va) = ring.slot_gpu_vas(serial);
    if super::list_x::write_marker_mode(list, out_va, serial, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT) {
        with_state(|st| st.set_marker_out(serial));
    }
}

/// Attach a probed `EiNote` to the current recording of `list` for the no-breadcrumb removal
/// fallback (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`).
pub(super) fn attach_ei_probe(list: usize, note: Arc<super::dred::EiNote>) {
    if !on() || list == 0 {
        return;
    }
    with_state(|st| st.attach_ei_probe(list, note));
}

/// Assign a 1-based `ei_ord`, retain a compact CPU summary on `list`'s active recording, and emit
/// one `WriteBufferImmediate` (`MARKER_IN`) into the list's dedicated `ei_ord` ring word
/// (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1` only). Returns the assigned `ei_ord`, or `0` when
/// disabled / untracked (including bundles). Never holds `STATE` across driver calls.
pub(super) unsafe fn stamp_compute_ei(list: *mut c_void, meta: ComputeEiMeta) -> u32 {
    if !on() || !super::dred::dred_ei() || list.is_null() {
        return 0;
    }
    let Some(ring) = ring_for_list(list) else { return 0 };
    let Some((serial, ord)) = with_state(|st| st.record_compute_ei(list as usize, meta)) else {
        return 0;
    };
    let ei_va = ring.slot_ei_ord_va(serial);
    let _ = super::list_x::write_marker_mode(
        list,
        ei_va,
        ord,
        D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
    );
    ord
}

/// Drop the pointer-to-active-serial mapping when a list COM object is released (its `Recording`
/// summary moves to the evictable queue and stays retained for recent/in-flight submits).
pub(super) fn forget_list(list: *mut c_void) {
    if !on() || list.is_null() {
        return;
    }
    let ptr = list as usize;
    remove_active_counters(ptr);
    with_state(|st| st.forget_list(ptr));
}

fn execute_submit_with(
    state: &Mutex<Option<Tracker>>,
    queue: usize,
    lists: &[usize],
    at: f64,
    thread: u32,
    mut query_fence: impl FnMut(usize) -> Option<u64>,
    mut arm_slot: impl FnMut(u32),
) -> Vec<u32> {
    let fences = {
        let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.get_or_insert_with(Tracker::default);
        let fences = st.fences_to_check_for_resubmit(lists);
        if fences.is_empty() {
            let empty = HashMap::new();
            return st.record_submit(queue, lists, at, thread, &empty, &mut arm_slot);
        }
        fences
    };
    let mut completed = HashMap::new();
    for (f, g) in fences {
        if let Some(v) = query_fence(f) {
            completed.insert((f, g), v);
        }
    }
    let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
    let st = g.get_or_insert_with(Tracker::default);
    st.record_submit(queue, lists, at, thread, &completed, &mut arm_slot)
}

/// Called right before native `ID3D12CommandQueue::ExecuteCommandLists`: arms each non-overlapped
/// list's marker slot to `(0, 0)` on the CPU, records `(serial, submit_seq)` per list, and returns
/// the per-list serials for `gpu_history`. Takes `STATE` once unless a resubmitted recording has
/// an unretired prior execution whose fence must be queried unlocked.
pub(super) fn before_execute(queue: usize, lists: &[usize], at: f64, thread: u32) -> Vec<u32> {
    if !on() || lists.is_empty() {
        return Vec::new();
    }
    let ring = RING.get().and_then(|o| o.as_ref());
    execute_submit_with(
        &STATE,
        queue,
        lists,
        at,
        thread,
        super::gpu_history::fences::query_completed,
        |serial| {
            if let Some(r) = ring {
                r.arm_slot(serial);
            }
        },
    )
}

/// Called right before native `ID3D12CommandQueue::Signal`.
pub(super) fn note_queue_signal(queue: usize, fence: *mut c_void, value: u64) {
    if !on() || fence.is_null() {
        return;
    }
    // Read live completed value outside STATE so fresh entries (CreateFence(initial > 0) or
    // still-alive fences re-entering after FENCES eviction) only attach `value` as proof if
    // strictly above what the fence has already reached.
    let completed_now = unsafe {
        ID3D12Fence::from_raw_borrowed(&fence).map(|f| super::real::native_fence_completed(f))
    };
    with_state(|st| st.note_queue_signal(queue, fence as usize, value, completed_now));
}

/// Called right before native `ID3D12Fence::Signal` on the CPU (disqualifies the fence from
/// proving GPU queue FIFO completion).
pub(super) fn note_cpu_signal(fence: usize, value: u64) {
    if !on() || fence == 0 {
        return;
    }
    with_state(|st| st.note_cpu_signal(fence, value));
}

/// Drop per-fence signaller tracking when `gpu_history::fences` evicts a completed fence before
/// releasing its COM reference, so a future fence allocated at the same address starts fresh.
pub(super) fn forget_fence(fence: usize) {
    if !on() || fence == 0 {
        return;
    }
    with_state(|st| st.forget_fence(fence));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MarkerState {
    Unmarked,
    Ambiguous,
    RingUnavailable,
    SlotReused { by: u32 },
    Observed { in_seen: bool, out_seen: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuspectKind {
    InWithoutOut,
    NoInAfterDone,
}

impl SuspectKind {
    fn tag(self) -> &'static str {
        match self {
            SuspectKind::InWithoutOut => " <-- SUSPECT (IN without OUT)",
            SuspectKind::NoInAfterDone => " <-- SUSPECT (no IN after completed list)",
        }
    }
}

fn classify_entry(
    entry: &SubmitEntry,
    unfinished_counts: &HashMap<u32, usize>,
    slot_owner: &[u32],
    read_slot: &mut impl FnMut(u32) -> Option<(u32, u32)>,
) -> MarkerState {
    if entry.serial == 0 {
        return MarkerState::Unmarked;
    }
    if entry.overlapped_at_submit || unfinished_counts.get(&entry.serial).copied().unwrap_or(0) > 1 {
        return MarkerState::Ambiguous;
    }
    let owner = slot_owner.get(slot_of(entry.serial)).copied().unwrap_or(0);
    if owner != 0 && owner != entry.serial {
        return MarkerState::SlotReused { by: owner };
    }
    let Some((in_w, out_w)) = read_slot(entry.serial) else {
        return MarkerState::RingUnavailable;
    };
    if in_w != 0 && in_w != entry.serial {
        return MarkerState::SlotReused { by: in_w };
    }
    if out_w != 0 && out_w != entry.serial {
        return MarkerState::SlotReused { by: out_w };
    }
    MarkerState::Observed { in_seen: in_w == entry.serial, out_seen: out_w == entry.serial }
}

/// Choose the suspect list index within a queue's FIFO-ordered unfinished lists:
/// 1. First list with `IN=yes, OUT=no`.
/// 2. Otherwise, first list with `IN=no, OUT=no` immediately following a completed
///    (`IN=yes, OUT=yes`) list; any non-`Observed` entry (`RingUnavailable`, `Ambiguous`,
///    `SlotReused`, `Unmarked`) resets `saw_done` so a list queued behind an unknown entry is
///    never falsely blamed.
fn select_suspect(states: &[MarkerState]) -> Option<(usize, SuspectKind)> {
    if let Some(idx) = states
        .iter()
        .position(|&s| matches!(s, MarkerState::Observed { in_seen: true, out_seen: false }))
    {
        return Some((idx, SuspectKind::InWithoutOut));
    }
    let mut saw_done = false;
    for (idx, &s) in states.iter().enumerate() {
        match s {
            MarkerState::Observed { in_seen: true, out_seen: true } => saw_done = true,
            MarkerState::Observed { in_seen: false, out_seen: false } if saw_done => {
                return Some((idx, SuspectKind::NoInAfterDone));
            }
            _ => saw_done = false,
        }
    }
    None
}

fn format_summary_meta(summary: Option<&ListSummary>) -> String {
    match summary {
        Some(s) => {
            let (draws, dispatches, ei, copies, last_op) = s.counters.snapshot();
            let mut meta = format!(
                "{}, {}, draws={draws} dispatches={dispatches} ei={ei} copies={copies} last={}",
                s.origin.label(),
                s.queue_type.label(),
                last_op.label(),
            );
            if !s.marker_in_emitted || !s.marker_out_emitted {
                meta.push_str(&format!(
                    " (emitted in={} out={})",
                    if s.marker_in_emitted { "y" } else { "n" },
                    if s.marker_out_emitted { "y" } else { "n" },
                ));
            }
            meta
        }
        None => "summary evicted".to_string(),
    }
}

fn format_entry_line(
    idx: usize,
    entry: &SubmitEntry,
    summary: Option<&ListSummary>,
    state: MarkerState,
    suspect: Option<SuspectKind>,
) -> String {
    let tag = suspect.map_or("", SuspectKind::tag);
    match state {
        MarkerState::Unmarked => format!(
            "submit-markers:     [{idx}] list {:#x} unmarked (serial=0){tag}",
            entry.list,
        ),
        MarkerState::Ambiguous => format!(
            "submit-markers:     [{idx}] list {:#x} serial #{} ({}): ambiguous (re-armed while an earlier execution was in flight)",
            entry.list,
            entry.serial,
            format_summary_meta(summary),
        ),
        MarkerState::RingUnavailable => format!(
            "submit-markers:     [{idx}] list {:#x} serial #{} ({}): marker ring unreadable",
            entry.list,
            entry.serial,
            format_summary_meta(summary),
        ),
        MarkerState::SlotReused { by } => format!(
            "submit-markers:     [{idx}] list {:#x} serial #{} ({}): slot reused by #{by}",
            entry.list,
            entry.serial,
            format_summary_meta(summary),
        ),
        MarkerState::Observed { in_seen, out_seen } => format!(
            "submit-markers:     [{idx}] list {:#x} serial #{} ({}): IN={} OUT={}{tag}",
            entry.list,
            entry.serial,
            format_summary_meta(summary),
            if in_seen { "yes" } else { "no" },
            if out_seen { "yes" } else { "no" },
        ),
    }
}

/// Pure formatter for the device-removal dump over a `Tracker` snapshot, completed fence map,
/// and marker slot reader.
fn format_removal_report(
    tracker: &Tracker,
    fence_completed: &HashMap<usize, u64>,
    backing_label: &str,
    mut read_slot: impl FnMut(u32) -> Option<(u32, u32)>,
    cap_per_queue: usize,
) -> Vec<String> {
    let tagged_completed = tracker.tag_completed_snapshot(fence_completed);
    let done_up_to: HashMap<usize, u64> = tracker
        .queues
        .keys()
        .map(|&qptr| (qptr, tracker.queue_completed_up_to(qptr, &tagged_completed)))
        .collect();

    let mut unfinished_counts: HashMap<u32, usize> = HashMap::new();
    for (&qptr, q) in &tracker.queues {
        let q_done = done_up_to.get(&qptr).copied().unwrap_or(0);
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial != 0 {
                    *unfinished_counts.entry(e.serial).or_default() += 1;
                }
            }
        }
    }

    let mut lines = Vec::new();
    let mut any_unfinished = false;
    for (&queue, q) in &tracker.queues {
        let q_done = done_up_to.get(&queue).copied().unwrap_or(0);
        let unfinished: Vec<&SubmitRecord> = q
            .submits
            .iter()
            .filter(|sub| sub.submit_seq > q_done)
            .collect();
        if unfinished.is_empty() {
            continue;
        }
        any_unfinished = true;
        let mut flat: Vec<(&SubmitRecord, &SubmitEntry, MarkerState)> = Vec::new();
        for sub in &unfinished {
            for e in &sub.entries {
                let st = classify_entry(e, &unfinished_counts, &tracker.slot_owner, &mut read_slot);
                flat.push((sub, e, st));
            }
        }
        let states: Vec<MarkerState> = flat.iter().map(|&(_, _, s)| s).collect();
        let suspect = select_suspect(&states);
        lines.push(format!(
            "submit-markers: queue {queue:#x}: {} unfinished submit(s), {} list(s) (backing: {backing_label})",
            unfinished.len(),
            flat.len(),
        ));

        let shown = flat.len().min(cap_per_queue);
        let mut last_sub_seq: Option<u64> = None;
        for (idx, &(sub, e, st)) in flat.iter().take(shown).enumerate() {
            if last_sub_seq != Some(sub.submit_seq) {
                lines.push(format!(
                    "submit-markers:   submit #{} at {:.3}s (t{}, {} lists):",
                    sub.submit_seq,
                    sub.at,
                    sub.thread,
                    sub.entries.len(),
                ));
                last_sub_seq = Some(sub.submit_seq);
            }
            let summary = tracker.recordings.get(&e.serial).map(|r| &r.summary);
            let s_kind = suspect.filter(|&(si, _)| si == idx).map(|(_, k)| k);
            lines.push(format_entry_line(idx, e, summary, st, s_kind));
        }

        if flat.len() > shown {
            if let Some((si, sk)) = suspect {
                if si >= shown {
                    let (sub, e, st) = flat[si];
                    lines.push(format!(
                        "submit-markers:   ... {} list(s) omitted before suspect (cap {cap_per_queue}) ...",
                        si - shown,
                    ));
                    lines.push(format!(
                        "submit-markers:   submit #{} at {:.3}s (t{}, {} lists):",
                        sub.submit_seq,
                        sub.at,
                        sub.thread,
                        sub.entries.len(),
                    ));
                    let summary = tracker.recordings.get(&e.serial).map(|r| &r.summary);
                    lines.push(format_entry_line(si, e, summary, st, Some(sk)));
                }
            }
            let omitted = flat.len() - shown;
            lines.push(format!(
                "submit-markers:   ... {omitted} more unfinished list(s) on queue {queue:#x} omitted (cap {cap_per_queue})",
            ));
        }
    }

    if !any_unfinished {
        lines.push(format!(
            "submit-markers: no unfinished submits tracked across {} queue(s) (backing: {backing_label})",
            tracker.queues.len(),
        ));
    }
    lines
}

/// One probed `ExecuteIndirect` belonging to an unfinished submit, for the no-breadcrumb removal
/// report (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`).
#[derive(Clone, Debug)]
pub(super) struct UnfinishedEiProbe {
    pub(super) queue: usize,
    pub(super) submit_seq: u64,
    pub(super) list: usize,
    pub(super) serial: u32,
    pub(super) marker_state: MarkerState,
    pub(super) ambiguous: Option<&'static str>,
    pub(super) ordinal: usize,
    pub(super) total_in_list: usize,
    /// Total distinct probed EIs seen on this recording (`> total_in_list` if tail was dropped at
    /// `MAX_EI_PROBES_PER_LIST`).
    pub(super) probes_seen_in_list: usize,
    pub(super) note: Arc<super::dred::EiNote>,
}

fn dedup_recording_ei_probes(
    ei_probes: &[Arc<super::dred::EiNote>],
) -> Vec<Arc<super::dred::EiNote>> {
    let has_k0: HashSet<u64> = ei_probes
        .iter()
        .filter_map(|n| (n.k == 0).then_some(n.probe?.seq))
        .collect();
    let mut seen_seq: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    for note in ei_probes {
        let Some(p) = note.probe else { continue };
        if (note.k == 0 || !has_k0.contains(&p.seq)) && seen_seq.insert(p.seq) {
            out.push(Arc::clone(note));
        }
    }
    out
}

fn collect_unfinished_ei_probes(
    tracker: &Tracker,
    fence_completed: &HashMap<usize, u64>,
    mut read_slot: impl FnMut(u32) -> Option<(u32, u32)>,
    cap: usize,
) -> Vec<UnfinishedEiProbe> {
    let tagged_completed = tracker.tag_completed_snapshot(fence_completed);
    let done_up_to: HashMap<usize, u64> = tracker
        .queues
        .keys()
        .map(|&qptr| (qptr, tracker.queue_completed_up_to(qptr, &tagged_completed)))
        .collect();

    let mut unfinished_counts: HashMap<u32, usize> = HashMap::new();
    for (&qptr, q) in &tracker.queues {
        let q_done = done_up_to.get(&qptr).copied().unwrap_or(0);
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial != 0 {
                    *unfinished_counts.entry(e.serial).or_default() += 1;
                }
            }
        }
    }

    struct ListCandidate {
        queue: usize,
        submit_seq: u64,
        list: usize,
        serial: u32,
        marker_state: MarkerState,
        ambiguous: Option<&'static str>,
        probes_seen: usize,
        notes: Vec<Arc<super::dred::EiNote>>,
    }

    let mut suspect_lists = Vec::new();
    let mut other_lists = Vec::new();

    for (&queue, q) in &tracker.queues {
        let q_done = done_up_to.get(&queue).copied().unwrap_or(0);
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial == 0 {
                    continue;
                }
                let Some(rec) = tracker.recordings.get(&e.serial) else { continue };
                if rec.ei_probes.is_empty() {
                    continue;
                }
                let notes = dedup_recording_ei_probes(&rec.ei_probes);
                if notes.is_empty() {
                    continue;
                }
                let probes_seen = (rec.ei_probes_total as usize).max(notes.len());
                let marker_state =
                    classify_entry(e, &unfinished_counts, &tracker.slot_owner, &mut read_slot);
                let ambiguous = if e.overlapped_at_submit
                    || unfinished_counts.get(&e.serial).copied().unwrap_or(0) > 1
                {
                    Some("ambiguous (re-armed while an earlier execution was in flight)")
                } else if e.multi_exec {
                    Some("ambiguous (earlier execution)")
                } else {
                    None
                };
                let cand = ListCandidate {
                    queue,
                    submit_seq: sub.submit_seq,
                    list: e.list,
                    serial: e.serial,
                    marker_state,
                    ambiguous,
                    probes_seen,
                    notes,
                };
                if matches!(marker_state, MarkerState::Observed { in_seen: true, out_seen: false }) {
                    suspect_lists.push(cand);
                } else {
                    other_lists.push(cand);
                }
            }
        }
    }

    let mut out = Vec::new();
    // Uncapped for IN-without-OUT lists so every probed EI on the active suspect list is reported.
    for cand in suspect_lists {
        let total = cand.notes.len();
        for (idx, note) in cand.notes.into_iter().enumerate() {
            out.push(UnfinishedEiProbe {
                queue: cand.queue,
                submit_seq: cand.submit_seq,
                list: cand.list,
                serial: cand.serial,
                marker_state: cand.marker_state,
                ambiguous: cand.ambiguous,
                ordinal: idx + 1,
                total_in_list: total,
                probes_seen_in_list: cand.probes_seen,
                note,
            });
        }
    }
    // Non-suspect unfinished lists remain capped globally at `cap`.
    for cand in other_lists {
        if out.len() >= cap {
            break;
        }
        let total = cand.notes.len();
        for (idx, note) in cand.notes.into_iter().enumerate() {
            if out.len() >= cap {
                break;
            }
            out.push(UnfinishedEiProbe {
                queue: cand.queue,
                submit_seq: cand.submit_seq,
                list: cand.list,
                serial: cand.serial,
                marker_state: cand.marker_state,
                ambiguous: cand.ambiguous,
                ordinal: idx + 1,
                total_in_list: total,
                probes_seen_in_list: cand.probes_seen,
                note,
            });
        }
    }
    out
}

/// Snapshot probed EIs from unfinished submits for the no-breadcrumb DRED fallback.
pub(super) fn unfinished_ei_probes() -> Vec<UnfinishedEiProbe> {
    if !on() {
        return Vec::new();
    }
    let Some(snap) = snapshot_state() else {
        return Vec::new();
    };
    let fence_completed = super::gpu_history::fences::completed_snapshot();
    let ring = RING.get().and_then(|o| o.as_ref());
    collect_unfinished_ei_probes(
        &snap,
        &fence_completed,
        |serial| ring.and_then(|r| r.read_slot_rpm(serial)),
        MAX_UNFINISHED_EI_PROBES,
    )
}

/// Summary of compute / non-two-pass `ExecuteIndirect` progress on one `IN=yes OUT=no` list
/// (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct UnfinishedComputeEiList {
    pub(super) queue: usize,
    pub(super) submit_seq: u64,
    pub(super) list: usize,
    pub(super) serial: u32,
    /// Last 1-based `ei_ord` written by the GPU into this recording's ring slot (`0` if `IN` ran
    /// before any compute EI was stamped).
    pub(super) stamped_ord: u32,
    /// Total compute / non-two-pass EIs stamped on this recording.
    pub(super) total_recorded: u32,
    /// Number of entries retained in `compute_eis` (`<= MAX_COMPUTE_EIS_PER_LIST`).
    pub(super) retained_count: usize,
    /// Summary matching `stamped_ord` (when `1 <= stamped_ord <= retained_count`).
    pub(super) current: Option<ComputeEiEntry>,
    /// Summary matching `stamped_ord + 1` (or EI #1 when `stamped_ord == 0`).
    pub(super) next: Option<ComputeEiEntry>,
}

fn collect_unfinished_compute_eis(
    tracker: &Tracker,
    fence_completed: &HashMap<usize, u64>,
    mut read_slot_full: impl FnMut(u32) -> Option<(u32, u32, u32)>,
) -> Vec<UnfinishedComputeEiList> {
    let tagged_completed = tracker.tag_completed_snapshot(fence_completed);
    let done_up_to: HashMap<usize, u64> = tracker
        .queues
        .keys()
        .map(|&qptr| (qptr, tracker.queue_completed_up_to(qptr, &tagged_completed)))
        .collect();

    let mut unfinished_counts: HashMap<u32, usize> = HashMap::new();
    for (&qptr, q) in &tracker.queues {
        let q_done = done_up_to.get(&qptr).copied().unwrap_or(0);
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial != 0 {
                    *unfinished_counts.entry(e.serial).or_default() += 1;
                }
            }
        }
    }

    let mut out = Vec::new();
    for (&queue, q) in &tracker.queues {
        let q_done = done_up_to.get(&queue).copied().unwrap_or(0);
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial == 0 {
                    continue;
                }
                let Some(rec) = tracker.recordings.get(&e.serial) else { continue };
                if rec.compute_eis_total == 0 {
                    continue;
                }
                if e.overlapped_at_submit || unfinished_counts.get(&e.serial).copied().unwrap_or(0) > 1 {
                    continue;
                }
                let owner = tracker.slot_owner.get(slot_of(e.serial)).copied().unwrap_or(0);
                if owner != 0 && owner != e.serial {
                    continue;
                }
                let Some((in_w, out_w, ei_ord)) = read_slot_full(e.serial) else {
                    continue;
                };
                if in_w != e.serial || out_w != 0 {
                    continue;
                }
                let current = ei_ord
                    .checked_sub(1)
                    .and_then(|idx| rec.compute_eis.get(idx as usize).copied());
                let next = ei_ord
                    .checked_add(1)
                    .filter(|&n| n <= rec.compute_eis_total)
                    .and_then(|n| rec.compute_eis.get((n - 1) as usize).copied());
                out.push(UnfinishedComputeEiList {
                    queue,
                    submit_seq: sub.submit_seq,
                    list: e.list,
                    serial: e.serial,
                    stamped_ord: ei_ord,
                    total_recorded: rec.compute_eis_total,
                    retained_count: rec.compute_eis.len(),
                    current,
                    next,
                });
            }
        }
    }
    out
}

/// Snapshot compute / non-two-pass EI stamps for every `IN=yes OUT=no` unfinished list
/// (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`).
pub(super) fn unfinished_compute_eis() -> Vec<UnfinishedComputeEiList> {
    if !on() {
        return Vec::new();
    }
    let Some(snap) = snapshot_state() else {
        return Vec::new();
    };
    let fence_completed = super::gpu_history::fences::completed_snapshot();
    let ring = RING.get().and_then(|o| o.as_ref());
    collect_unfinished_compute_eis(
        &snap,
        &fence_completed,
        |serial| ring.and_then(|r| r.read_slot_full_rpm(serial)),
    )
}

/// One 50 ms sampler observation for a queue's oldest unfinished marked list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QueueProgressSample {
    pub(super) queue: usize,
    pub(super) submit_seq: u64,
    pub(super) serial: u32,
    pub(super) in_seen: bool,
    pub(super) ei_stamped: u32,
    pub(super) ei_total: u32,
    /// Distinct probed EIs seen on this recording (`> ei_total` if tail dropped past
    /// `MAX_EI_PROBES_PER_LIST`).
    pub(super) ei_seen_total: u32,
    pub(super) ei_ambiguous: bool,
}

struct QueueSamplerEntry {
    submit_seq: u64,
    entry: SubmitEntry,
    slot_owner: u32,
    unfinished_count: usize,
    probe_seqs: Vec<u64>,
    ei_seen_total: u32,
}

fn extract_sampler_candidates(
    tracker: &Tracker,
    fence_completed: &HashMap<usize, u64>,
) -> Vec<(usize, Vec<QueueSamplerEntry>)> {
    let tagged_completed = tracker.tag_completed_snapshot(fence_completed);
    let done_up_to: HashMap<usize, u64> = tracker
        .queues
        .keys()
        .map(|&qptr| (qptr, tracker.queue_completed_up_to(qptr, &tagged_completed)))
        .collect();

    let mut unfinished_counts: HashMap<u32, usize> = HashMap::new();
    for (&qptr, q) in &tracker.queues {
        let q_done = done_up_to.get(&qptr).copied().unwrap_or(0);
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial != 0 {
                    *unfinished_counts.entry(e.serial).or_default() += 1;
                }
            }
        }
    }

    let mut out = Vec::new();
    for (&queue, q) in &tracker.queues {
        let q_done = done_up_to.get(&queue).copied().unwrap_or(0);
        let mut entries = Vec::new();
        for sub in &q.submits {
            if sub.submit_seq <= q_done {
                continue;
            }
            for e in &sub.entries {
                if e.serial == 0 {
                    continue;
                }
                let slot_owner = tracker
                    .slot_owner
                    .get(slot_of(e.serial))
                    .copied()
                    .unwrap_or(0);
                let unfinished_count = unfinished_counts.get(&e.serial).copied().unwrap_or(0);
                let (probe_seqs, ei_seen_total) = tracker
                    .recordings
                    .get(&e.serial)
                    .map(|rec| {
                        let seqs: Vec<u64> = dedup_recording_ei_probes(&rec.ei_probes)
                            .into_iter()
                            .filter_map(|n| n.probe.map(|p| p.seq))
                            .collect();
                        let seen = rec.ei_probes_total.max(seqs.len() as u32);
                        (seqs, seen)
                    })
                    .unwrap_or_default();
                entries.push(QueueSamplerEntry {
                    submit_seq: sub.submit_seq,
                    entry: e.clone(),
                    slot_owner,
                    unfinished_count,
                    probe_seqs,
                    ei_seen_total,
                });
            }
        }
        if !entries.is_empty() {
            out.push((queue, entries));
        }
    }
    out
}

fn evaluate_sampler_candidates(
    candidates: Vec<(usize, Vec<QueueSamplerEntry>)>,
    mut read_marker: impl FnMut(u32) -> Option<(u32, u32)>,
    mut is_mesh_stamped: impl FnMut(u64) -> bool,
) -> Vec<QueueProgressSample> {
    let mut out = Vec::new();
    for (queue, entries) in candidates {
        // Mirror `select_suspect`: skip completed (`IN=yes OUT=yes`) and non-observable
        // (`Ambiguous` / `SlotReused` / `RingUnavailable`) entries so an active `IN=yes OUT=no`
        // list behind them on the same queue is still sampled; fall back to the first `IN=no OUT=no`
        // entry if no `IN=yes OUT=no` list exists on this queue.
        let mut first_unstarted: Option<QueueSamplerEntry> = None;
        let mut chosen: Option<(QueueSamplerEntry, bool)> = None;
        for cand in entries {
            let e = &cand.entry;
            let state = if e.overlapped_at_submit || cand.unfinished_count > 1 {
                MarkerState::Ambiguous
            } else if cand.slot_owner != 0 && cand.slot_owner != e.serial {
                MarkerState::SlotReused { by: cand.slot_owner }
            } else {
                match read_marker(e.serial) {
                    None => MarkerState::RingUnavailable,
                    Some((in_w, _)) if in_w != 0 && in_w != e.serial => {
                        MarkerState::SlotReused { by: in_w }
                    }
                    Some((_, out_w)) if out_w != 0 && out_w != e.serial => {
                        MarkerState::SlotReused { by: out_w }
                    }
                    Some((in_w, out_w)) => MarkerState::Observed {
                        in_seen: in_w == e.serial,
                        out_seen: out_w == e.serial,
                    },
                }
            };
            match state {
                MarkerState::Observed { in_seen: true, out_seen: false } => {
                    chosen = Some((cand, true));
                    break;
                }
                MarkerState::Observed { in_seen: false, out_seen: false } => {
                    if first_unstarted.is_none() {
                        first_unstarted = Some(cand);
                    }
                }
                MarkerState::Observed { in_seen: true, out_seen: true }
                | MarkerState::Observed { in_seen: false, out_seen: true }
                | MarkerState::Ambiguous
                | MarkerState::SlotReused { .. }
                | MarkerState::RingUnavailable
                | MarkerState::Unmarked => continue,
            }
        }
        let Some((cand, in_seen)) = chosen.or_else(|| first_unstarted.map(|c| (c, false))) else {
            continue;
        };
        let e = &cand.entry;
        let ei_ambiguous = e.overlapped_at_submit || cand.unfinished_count > 1 || e.multi_exec;
        let ei_total = cand.probe_seqs.len() as u32;
        let ei_stamped = if in_seen && !ei_ambiguous && ei_total > 0 {
            cand.probe_seqs
                .iter()
                .filter(|&&seq| is_mesh_stamped(seq))
                .count() as u32
        } else {
            0
        };
        out.push(QueueProgressSample {
            queue,
            submit_seq: cand.submit_seq,
            serial: e.serial,
            in_seen,
            ei_stamped,
            ei_total,
            ei_seen_total: cand.ei_seen_total.max(ei_total),
            ei_ambiguous,
        });
    }
    out
}

#[cfg(test)]
fn sample_oldest_unfinished_with(
    tracker: &Tracker,
    fence_completed: &HashMap<usize, u64>,
    read_marker: impl FnMut(u32) -> Option<(u32, u32)>,
    is_mesh_stamped: impl FnMut(u64) -> bool,
) -> Vec<QueueProgressSample> {
    let candidates = extract_sampler_candidates(tracker, fence_completed);
    evaluate_sampler_candidates(candidates, read_marker, is_mesh_stamped)
}

/// Non-blocking 50 ms sampler read of each queue's oldest unfinished marked list and its post-mesh
/// EI stamp count. Never holds `STATE` across `ReadProcessMemory`. Returns `None` when `STATE` is
/// busy (or the switch is off) so the caller skips the tick without clearing `in_seen_at` history.
pub(super) fn sample_oldest_unfinished(
    fence_completed: &HashMap<usize, u64>,
) -> Option<Vec<QueueProgressSample>> {
    if !on() {
        return None;
    }
    let candidates = {
        let Ok(g) = STATE.try_lock() else {
            return None;
        };
        let Some(tracker) = g.as_ref() else {
            return Some(Vec::new());
        };
        extract_sampler_candidates(tracker, fence_completed)
    };
    if candidates.is_empty() {
        return Some(Vec::new());
    }
    let ring = RING.get().and_then(|o| o.as_ref());
    Some(evaluate_sampler_candidates(
        candidates,
        |serial| ring.and_then(|r| r.read_slot_rpm(serial)),
        super::dred::probe::is_mesh_stamped,
    ))
}

/// Emit the per-queue unfinished submit marker dump into the log at device removal.
pub(super) fn log_removal_report() {
    log_progress_report("removal", MAX_LISTS_PER_QUEUE);
}

const WATCHDOG_LISTS_PER_QUEUE: usize = 8;

pub(super) fn log_wait_timeout_report() {
    log_progress_report("wait timeout", WATCHDOG_LISTS_PER_QUEUE);
}

fn log_progress_report(reason: &str, cap: usize) {
    if !on() {
        return;
    }
    let Some(snap) = snapshot_state() else {
        crate::xlog_error!("submit-markers: state lock busy at {reason}");
        return;
    };
    if cap == WATCHDOG_LISTS_PER_QUEUE {
        for &queue in snap.queues.keys() {
            let id = super::list_x::queue_id(queue);
            crate::xlog_error!("submit-markers: {reason} q{id} queue {queue:#x}");
        }
    }
    let fence_completed = super::gpu_history::fences::completed_snapshot();
    let ring = RING.get().and_then(|o| o.as_ref());
    let backing = ring.map_or("unavailable", |r| r.backing.label());
    let lines = format_removal_report(
        &snap,
        &fence_completed,
        backing,
        |serial| ring.and_then(|r| r.read_slot_rpm(serial)),
        cap,
    );
    for line in lines {
        crate::xlog_error!("{line}");
    }
}

#[cfg(test)]
mod tests;
