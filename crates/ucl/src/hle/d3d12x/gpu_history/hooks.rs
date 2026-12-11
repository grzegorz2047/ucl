//! The runtime's own methods that make heaps and resources, map tiles and submit, replaced in its
//! vtables (`install`): every caller comes by here, the title through UCL's
//! extended vtables as well as UCL's own work.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

use windows::core::{IUnknown, Interface};
use windows::Win32::Graphics::Direct3D::ID3DDestructionNotifier;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::core::GUID;

use super::super::layout::{self, Iface};
use super::*;

/// the images the runtime's methods are in (`install`)
static RUNTIME: [(AtomicUsize, AtomicUsize); 3] = [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 3];
/// the code addresses kept of a caller's stack, the runtime's own left out
const FRAMES: usize = 10;

fn in_runtime(a: usize) -> bool {
    RUNTIME.iter().any(|(from, to)| (from.load(Ordering::Relaxed)..to.load(Ordering::Relaxed)).contains(&a))
}

thread_local! {
    static NOT_FOLLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f`, a call of the runtime's from inside another of its methods that came by UCL's extended
/// vtable: what it makes is still being made, and must not be asked anything.
pub(in super::super) fn not_followed<R>(f: impl FnOnce() -> R) -> R {
    let was = NOT_FOLLOWED.replace(true);
    let r = f();
    NOT_FOLLOWED.set(was);
    r
}

/// The return addresses above the `skip` callers of this. `None`: the runtime itself called, from
/// inside another of its methods (a list's breadcrumb buffer comes so, see `not_followed`).
#[inline(never)]
fn callers(skip: u32) -> Option<Vec<usize>> {
    let mut all = [std::ptr::null_mut::<c_void>(); 24];
    let n = unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(skip + 1, all.len() as u32, all.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let all = &all[..n];
    if skip != 0 && all.first().is_some_and(|&a| in_runtime(a as usize)) {
        return None;
    }
    Some(all.iter().map(|&a| a as usize).filter(|&a| !in_runtime(a)).take(FRAMES).collect())
}

fn thread() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

pub(super) fn thread_id() -> u32 {
    thread()
}

/// Caller frames above `skip` for non-hook history events (`note_let_go`).
#[inline(never)]
pub(super) fn callers_for_event(skip: u32) -> Arc<[usize]> {
    callers(skip + 1).unwrap_or_default().into()
}

/// Note a long void queue call, begun at `t0`. The existing device watch detects a removal.
fn after_queue_call(call: &'static str, queue: *mut c_void, t0: f64) {
    let now = crate::log::uptime();
    let ms = ((now - t0) * 1000.0) as u32;
    if ms >= 20 {
        history().add(now, thread(), What::Slow(call, queue as usize, ms));
    }
}

/// After a method that makes an object: `heap` and `offset` for a placed one.
#[inline(never)]
unsafe fn made(call: &'static str, hr: i32, ppv: *mut *mut c_void, heap: usize, offset: u64) {
    note_result(hr, call);
    if hr < 0 || ppv.is_null() || (*ppv).is_null() || NOT_FOLLOWED.get() {
        return;
    }
    let Some(by) = callers(2) else { return };
    let Some(made) = IUnknown::from_raw_borrowed(&*ppv) else { return };
    let (what, va, size) = if let Ok(r) = made.cast::<ID3D12Resource>() {
        let d = r.GetDesc();
        let what = super::super::real::resource_text(&d);
        if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (what, r.GetGPUVirtualAddress(), d.Width)
        } else {
            (what, 0, 0)
        }
    } else if let Ok(h) = made.cast::<ID3D12Heap>() {
        let d = h.GetDesc();
        (super::super::real::heap_text(&d), 0, d.SizeInBytes)
    } else {
        return;
    };
    let Ok(object) = made.cast::<ID3D12Object>() else { return };
    let heap = history().id(heap as *mut c_void);
    let id = history().made(Object { id: 0, ptr: *ppv as usize, what: what.clone(), va: AtomicU64::new(va), size, heap, offset, at: crate::log::uptime(), thread: thread(), by: by.into() });
    // (what DRED's report calls it; later, more telling names replace it)
    let _ = object.SetName(&windows::core::HSTRING::from(format!("#{id} {what}")));
    static NOT_TOLD: Once = Once::new();
    let told = made.cast::<ID3DDestructionNotifier>().and_then(|n| n.RegisterDestructionCallback(Some(gone), id as *const c_void));
    if let Err(e) = told {
        NOT_TOLD.call_once(|| crate::xlog_warn!("D3D12: the history of GPU objects is not told when they go ({:#x})", e.code().0 as u32));
    }
}

/// The last reference to the object `id` was let go of.
unsafe extern "system" fn gone(id: *mut c_void) {
    let by = callers(0).unwrap_or_default();
    history().gone(id as u64, crate::log::uptime(), thread(), &by);
}

/// One of the device's methods that end in (REFIID riid, void** ppv): its hook, and the place of the
/// runtime's own function. `$heap`, `$offset`: where a placed resource is.
macro_rules! maker {
    ($name:ident, $method:literal, [$($a:ident),*], $heap:expr, $offset:expr) => {
        mod $name {
            use super::*;
            pub(super) static OWN: AtomicUsize = AtomicUsize::new(0);
            pub(super) unsafe extern "system" fn hook(this: *mut c_void, $($a: usize,)* riid: *const GUID, ppv: *mut *mut c_void) -> i32 {
                type F = unsafe extern "system" fn(*mut c_void, $(maker!(@usize $a),)* *const GUID, *mut *mut c_void) -> i32;
                let f: F = std::mem::transmute(OWN.load(Ordering::Relaxed));
                let hr = f(this, $($a,)* riid, ppv);
                made($method, hr, ppv, $heap, $offset as u64);
                hr
            }
        }
    };
    (@usize $a:ident) => { usize };
}

maker!(committed, "CreateCommittedResource", [a1, a2, a3, a4, a5], 0, 0);
maker!(committed1, "CreateCommittedResource1", [a1, a2, a3, a4, a5, a6], 0, 0);
maker!(committed2, "CreateCommittedResource2", [a1, a2, a3, a4, a5, a6], 0, 0);
maker!(committed3, "CreateCommittedResource3", [a1, a2, a3, a4, a5, a6, a7, a8], 0, 0);
maker!(placed, "CreatePlacedResource", [a1, a2, a3, a4, a5], a1, a2);
maker!(placed1, "CreatePlacedResource1", [a1, a2, a3, a4, a5], a1, a2);
maker!(placed2, "CreatePlacedResource2", [a1, a2, a3, a4, a5, a6, a7], a1, a2);
maker!(reserved, "CreateReservedResource", [a1, a2, a3], 0, 0);
maker!(reserved1, "CreateReservedResource1", [a1, a2, a3, a4], 0, 0);
maker!(reserved2, "CreateReservedResource2", [a1, a2, a3, a4, a5, a6], 0, 0);
maker!(heap, "CreateHeap", [a1], 0, 0);
maker!(heap1, "CreateHeap1", [a1, a2], 0, 0);
maker!(heap_at, "OpenExistingHeapFromAddress", [a1], 0, 0);
maker!(heap_at1, "OpenExistingHeapFromAddress1", [a1, a2], 0, 0);
maker!(heap_of_file, "OpenExistingHeapFromFileMapping", [a1], 0, 0);

static EXECUTE: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn execute(this: *mut c_void, n: u32, lists: *const *mut c_void) {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    let f: F = std::mem::transmute(EXECUTE.load(Ordering::Relaxed));
    let dred_on = super::super::dred::on();
    if n != 0 && !lists.is_null() {
        // (before it: the GPU may fault in it before it returns)
        let lists = std::slice::from_raw_parts(lists as *const usize, n as usize);
        let now = crate::log::uptime();
        let tid = thread();
        let serials = if super::super::submit_markers::on() {
            super::super::submit_markers::before_execute(this as usize, lists, now, tid)
        } else {
            Vec::new()
        };
        if dred_on {
            history().submit_with_serials(this as usize, lists, &serials, now, tid);
        }
    }
    let t0 = crate::log::uptime();
    f(this, n, lists);
    if dred_on {
        after_queue_call("ExecuteCommandLists", this, t0);
    }
}

/// Signal (`signal`) or Wait on a queue: noted before the call, which a removal may not return from.
unsafe fn fence_call(own: &AtomicUsize, call: &'static str, signal: bool, this: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 = std::mem::transmute(own.load(Ordering::Relaxed));
    if ENDING.load(Ordering::Acquire) {
        return f(this, fence, value);
    }
    let now = crate::log::uptime();
    if signal {
        super::fences::note_signal(this as usize, fence, value, now);
        if super::super::submit_markers::on() {
            super::super::submit_markers::note_queue_signal(this as usize, fence, value);
        }
    }
    let dred_on = super::super::dred::on();
    if dred_on {
        history().add(now, thread(), What::Fence(this as usize, signal, fence as usize, value));
    }
    let hr = f(this, fence, value);
    if dred_on {
        note_fence_result(hr, call);
    }
    hr
}

/// ID3D12Fence::Signal: the fence set on the CPU (UCL's own fallbacks and cycle breaks, the title's).
static CPU_SIGNAL: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn cpu_signal(this: *mut c_void, value: u64) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, u64) -> i32 = std::mem::transmute(CPU_SIGNAL.load(Ordering::Relaxed));
    if ENDING.load(Ordering::Acquire) {
        return f(this, value);
    }
    let now = crate::log::uptime();
    super::fences::note_signal(0, this, value, now);
    if super::super::submit_markers::on() {
        super::super::submit_markers::note_cpu_signal(this as usize, value);
    }
    let dred_on = super::super::dred::on();
    if dred_on {
        history().add(now, thread(), What::Fence(0, true, this as usize, value));
    }
    let hr = f(this, value);
    if dred_on {
        note_fence_result(hr, "fence Signal");
    }
    hr
}

pub(super) fn note_fence_result(hr: i32, call: &'static str) {
    if hr < 0 && !note_result(hr, call) {
        history().add(crate::log::uptime(), thread(), What::Failed(call, hr));
    }
}

#[cfg(test)]
pub(super) unsafe fn signal_from_queue_and_cpu_for_test(fence: *mut c_void) -> (i32, i32) {
    unsafe extern "system" fn queue(_: *mut c_void, _: *mut c_void, _: u64) -> i32 { 41 }
    unsafe extern "system" fn cpu(_: *mut c_void, _: u64) -> i32 { 42 }
    let own = AtomicUsize::new(queue as usize);
    CPU_SIGNAL.store(cpu as usize, Ordering::Relaxed);
    (fence_call(&own, "Signal", true, std::ptr::null_mut(), fence, 1), cpu_signal(fence, 2))
}

static SIGNAL: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn signal(this: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
    fence_call(&SIGNAL, "Signal", true, this, fence, value)
}

static WAIT: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn wait(this: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
    fence_call(&WAIT, "Wait", false, this, fence, value)
}

static MAP: AtomicUsize = AtomicUsize::new(0);
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn map(
    this: *mut c_void,
    res: *mut c_void,
    regions: u32,
    coords: *const D3D12_TILED_RESOURCE_COORDINATE,
    sizes: *const D3D12_TILE_REGION_SIZE,
    heap: *mut c_void,
    ranges: u32,
    range_flags: *const i32,
    starts: *const u32,
    counts: *const u32,
    flags: i32,
) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D12_TILED_RESOURCE_COORDINATE, *const D3D12_TILE_REGION_SIZE, *mut c_void, u32, *const i32, *const u32, *const u32, i32);
    let f: F = std::mem::transmute(MAP.load(Ordering::Relaxed));
    // (regions without sizes have one tile each; one region without either is the whole resource,
    // one range without a count all the tiles of the regions)
    let region = |i: usize| {
        let c = coords.as_ref().map_or((0, 0), |_| { let c = *coords.add(i); (c.Subresource, c.X) });
        let n = if !sizes.is_null() { (*sizes.add(i)).NumTiles } else if coords.is_null() { u32::MAX } else { 1 };
        (c.0, c.1, n)
    };
    let range = |i: usize| {
        let at = |p: *const u32, or: u32| if p.is_null() { or } else { *p.add(i) };
        (if range_flags.is_null() { 0 } else { *range_flags.add(i) }, at(starts, 0), at(counts, u32::MAX))
    };
    let regions_of = (0..regions as usize).map(region).collect();
    let ranges_of = (0..ranges as usize).map(range).collect();
    {
        let mut h = history();
        let mapping = Mapping { queue: this as usize, res: h.id(res), heap: h.id(heap), heap_ptr: heap as usize, regions: regions_of, ranges: ranges_of };
        h.add(crate::log::uptime(), thread(), What::Mapped(Arc::new(mapping)));
    }
    let t0 = crate::log::uptime();
    f(this, res, regions, coords, sizes, heap, ranges, range_flags, starts, counts, flags);
    after_queue_call("UpdateTileMappings", this, t0);
}

static COPY: AtomicUsize = AtomicUsize::new(0);
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn copy(
    this: *mut c_void,
    dst: *mut c_void,
    dst_at: *const D3D12_TILED_RESOURCE_COORDINATE,
    src: *mut c_void,
    src_at: *const D3D12_TILED_RESOURCE_COORDINATE,
    size: *const D3D12_TILE_REGION_SIZE,
    flags: i32,
) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_TILED_RESOURCE_COORDINATE, *mut c_void, *const D3D12_TILED_RESOURCE_COORDINATE, *const D3D12_TILE_REGION_SIZE, i32);
    let f: F = std::mem::transmute(COPY.load(Ordering::Relaxed));
    {
        let mut h = history();
        let what = What::Copied(this as usize, h.id(dst), h.id(src), size.as_ref().map_or(0, |s| s.NumTiles));
        h.add(crate::log::uptime(), thread(), what);
    }
    let t0 = crate::log::uptime();
    f(this, dst, dst_at, src, src_at, size, flags);
    after_queue_call("CopyTileMappings", this, t0);
}

unsafe fn residency(resident: bool, n: u32, objects: *const *mut c_void) {
    if n == 0 || objects.is_null() {
        return;
    }
    let objects = std::slice::from_raw_parts(objects, n as usize);
    let mut h = history();
    let ids = objects.iter().map(|&o| h.id(o)).collect();
    h.add(crate::log::uptime(), thread(), What::Resident(resident, ids));
}

static EVICT: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn evict(this: *mut c_void, n: u32, objects: *const *mut c_void) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) -> i32 = std::mem::transmute(EVICT.load(Ordering::Relaxed));
    residency(false, n, objects);
    f(this, n, objects)
}

static RESIDE: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn reside(this: *mut c_void, n: u32, objects: *const *mut c_void) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) -> i32 = std::mem::transmute(RESIDE.load(Ordering::Relaxed));
    let hr = f(this, n, objects);
    note_result(hr, "MakeResident");
    if hr >= 0 {
        residency(true, n, objects);
    }
    hr
}

static RESIDE_LATER: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn reside_later(this: *mut c_void, flags: i32, n: u32, objects: *const *mut c_void, fence: *mut c_void, value: u64) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, i32, u32, *const *mut c_void, *mut c_void, u64) -> i32 = std::mem::transmute(RESIDE_LATER.load(Ordering::Relaxed));
    let hr = f(this, flags, n, objects, fence, value);
    note_result(hr, "EnqueueMakeResident");
    if hr >= 0 {
        residency(true, n, objects);
    }
    hr
}

type Method = (&'static str, usize, &'static AtomicUsize);

fn device_methods() -> [Method; 18] {
    [
        ("CreateCommittedResource", committed::hook as usize, &committed::OWN),
        ("CreateCommittedResource1", committed1::hook as usize, &committed1::OWN),
        ("CreateCommittedResource2", committed2::hook as usize, &committed2::OWN),
        ("CreateCommittedResource3", committed3::hook as usize, &committed3::OWN),
        ("CreatePlacedResource", placed::hook as usize, &placed::OWN),
        ("CreatePlacedResource1", placed1::hook as usize, &placed1::OWN),
        ("CreatePlacedResource2", placed2::hook as usize, &placed2::OWN),
        ("CreateReservedResource", reserved::hook as usize, &reserved::OWN),
        ("CreateReservedResource1", reserved1::hook as usize, &reserved1::OWN),
        ("CreateReservedResource2", reserved2::hook as usize, &reserved2::OWN),
        ("CreateHeap", heap::hook as usize, &heap::OWN),
        ("CreateHeap1", heap1::hook as usize, &heap1::OWN),
        ("OpenExistingHeapFromAddress", heap_at::hook as usize, &heap_at::OWN),
        ("OpenExistingHeapFromAddress1", heap_at1::hook as usize, &heap_at1::OWN),
        ("OpenExistingHeapFromFileMapping", heap_of_file::hook as usize, &heap_of_file::OWN),
        ("Evict", evict as usize, &EVICT),
        ("MakeResident", reside as usize, &RESIDE),
        ("EnqueueMakeResident", reside_later as usize, &RESIDE_LATER),
    ]
}

fn fence_methods() -> [Method; 1] {
    [("Signal", cpu_signal as usize, &CPU_SIGNAL)]
}

fn queue_methods() -> [Method; 5] {
    [
        ("ExecuteCommandLists", execute as usize, &EXECUTE),
        ("Signal", signal as usize, &SIGNAL),
        ("Wait", wait as usize, &WAIT),
        ("UpdateTileMappings", map as usize, &MAP),
        ("CopyTileMappings", copy as usize, &COPY),
    ]
}

fn hooks_active() -> bool {
    super::super::dred::on() || super::super::submit_markers::on()
}

/// With `UCL_DRED` or `UCL_SUBMIT_MARKERS`: hooks go into the runtime vtables of `device`
/// (which is not adopted yet) and its queues/fences, and the background threads start.
pub(in super::super) unsafe fn install(device: &ID3D12Device) {
    use super::super::real::{interface_of, Kind};
    // (`UCL_TRACE_MEMORY`: its samples go into the history when there is one)
    super::super::memory_trace::start(hooks_active());
    if !hooks_active() {
        return;
    }
    let dred_on = super::super::dred::on();
    let raw = device.as_raw();
    let table = *(raw as *const *const usize);
    // (under the debug layer the device is that one's, and the runtime's calls come out of both)
    let module = |name| unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(name) } as usize;
    let images = [super::super::real::module_of(*table), module(windows_sys::w!("D3D12Core.dll")), module(windows_sys::w!("d3d12SDKLayers.dll"))];
    for (image, (from, to)) in images.into_iter().zip(&RUNTIME) {
        let (base, end) = extent(image);
        from.store(base, Ordering::Relaxed);
        to.store(end, Ordering::Relaxed);
    }
    if dred_on {
        let iface = interface_of(raw, Kind::Device);
        for m in device_methods() {
            replace(table, iface, m);
        }
    }
    match device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) {
        Ok(queue) => {
            let iface = interface_of(queue.as_raw(), Kind::CommandQueue);
            let qtable = *(queue.as_raw() as *const *const usize);
            let methods = queue_methods();
            let count = if dred_on { methods.len() } else { 2 };
            for &m in &methods[..count] {
                replace(qtable, iface, m);
            }
        }
        Err(e) => crate::xlog_warn!("D3D12: the history of GPU objects has no submits and tile mappings ({:#x})", e.code().0 as u32),
    }
    match device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
        Ok(fence) => {
            let iface = interface_of(fence.as_raw(), Kind::Fence);
            for m in fence_methods() {
                replace(*(fence.as_raw() as *const *const usize), iface, m);
            }
        }
        Err(e) => crate::xlog_warn!("D3D12: the history of GPU objects has no fence signals on the CPU ({:#x})", e.code().0 as u32),
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        if dred_on {
            let _ = std::thread::Builder::new().name("ucl-gpu-history".into()).spawn(worker);
        }
        let _ = std::thread::Builder::new().name("ucl-gpu-fence-sampler".into()).spawn(fence_sampler);
    });
}

/// The runtime's function behind a vtable slot's `method`, if that is a hook of these.
pub(in super::super) fn runtimes_own(method: usize) -> usize {
    if !hooks_active() {
        return method;
    }
    device_methods().into_iter().chain(queue_methods()).chain(fence_methods()).find(|m| m.1 == method).map_or(method, |m| m.2.load(Ordering::Acquire))
}

/// `method` of `table` becomes `hook`; `own` gets the function that was there. A second table with
/// another function there is left as it is (`own` is one).
unsafe fn replace(table: *const usize, iface: &Iface, (method, hook, own): Method) {
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_READWRITE};
    let Some(slot) = layout::slot(iface, method) else { return };
    let at = table.add(slot) as *mut usize;
    let was = *at;
    if was == hook {
        return;
    }
    let mut old = 0;
    let ours = own.compare_exchange(0, was, Ordering::AcqRel, Ordering::Acquire).map_or_else(|first| first == was, |_| true);
    if !ours || VirtualProtect(at as *const c_void, 8, PAGE_READWRITE, &mut old) == 0 {
        crate::xlog_warn!("D3D12: the history of GPU objects does not see {method} of a vtable at {table:p}");
        return;
    }
    AtomicUsize::from_ptr(at).store(hook, Ordering::Release);
    VirtualProtect(at as *const c_void, 8, old, &mut old);
}

/// An image from its first byte to the one past its last (0: none).
unsafe fn extent(base: usize) -> (usize, usize) {
    if base == 0 {
        return (0, 0);
    }
    let nt = base + *((base + 0x3c) as *const u32) as usize;
    (base, base + *((nt + 0x50) as *const u32) as usize)
}
