use super::super::{device_x, list_x, pso_async, real, title_list};
use super::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::mpsc;
use std::time::Duration;

#[cfg(feature = "t-d3d12x-bind-pso")]
mod buffer_reclaim;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod deferred_draws;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod direct_queues;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod dispatches;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod indirect_probe;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod indirect;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod indirect_feedback;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod list_states;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod pipelines;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod shared_gate;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod shared_gpu;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod shared_records;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod two_pass;
#[cfg(feature = "t-d3d12x-bind-pso")]
mod two_pass_holders;

/// Minimal RTS0 v2 root signature blob with one 4-constant parameter.
fn test_rts0_blob() -> Vec<u8> {
    let words: [u32; 12] = [
        2, 1, 24, 0, 0, 0, // version=2, num_params=1, params_offset=24
        1, 0, 36,          // param 0: type=Constants(1), visibility=0, payload_offset=36
        0, 0, 4,           // shader_reg=0, reg_space=0, num_32bit_values=4
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[repr(C)]
struct ResolutionPso {
    vtable: *const usize,
    refs: AtomicUsize,
}

unsafe extern "system" fn resolution_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut ResolutionPso)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
}

unsafe extern "system" fn resolution_release(this: *mut c_void) -> u32 {
    (*(this as *mut ResolutionPso)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
}

#[repr(C)]
struct FakeAdoptedList {
    vt: *const usize,
    refs: AtomicUsize,
    dispatch_calls: AtomicUsize,
    set_compute_rs_calls: AtomicUsize,
    set_compute_uav_calls: AtomicUsize,
    set_pso_calls: AtomicUsize,
    last_pso: AtomicUsize,
    execute_indirect_calls: AtomicUsize,
}
static FAKE_PIN_COUNT_AT_SET: AtomicUsize = AtomicUsize::new(0);
unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
    (*(this as *const FakeAdoptedList)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
}

unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
    (*(this as *const FakeAdoptedList)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
}

unsafe extern "system" fn fake_dispatch(this: *mut c_void, _x: u32, _y: u32, _z: u32) {
    (*(this as *const FakeAdoptedList)).dispatch_calls.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "system" fn fake_set_pso(this: *mut c_void, pso: *mut c_void) {
    let list = &*(this as *const FakeAdoptedList);
    FAKE_PIN_COUNT_AT_SET.store(list_x::native_generation_count_for_test(this as usize), Ordering::Release);
    list.set_pso_calls.fetch_add(1, Ordering::Relaxed);
    list.last_pso.store(pso as usize, Ordering::Release);
}
unsafe extern "system" fn fake_set_compute_rs(this: *mut c_void, _rs: *mut c_void) {
    (*(this as *const FakeAdoptedList)).set_compute_rs_calls.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "system" fn fake_set_compute_uav(this: *mut c_void, _slot: u32, _va: u64) {
    (*(this as *const FakeAdoptedList)).set_compute_uav_calls.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "system" fn fake_execute_indirect(
    this: *mut c_void,
    _sig: usize,
    _max: u32,
    _args: usize,
    _args_off: u64,
    _count_buf: usize,
    _count_off: u64,
) {
    (*(this as *const FakeAdoptedList)).execute_indirect_calls.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "system" fn fake_noop_ptr(_this: *mut c_void, _p: *mut c_void) {}

/// A GPU call with the state it runs with: the call, the pipeline, and the root signature and
/// root views of its side (compute for a Dispatch or an ExecuteIndirect of a companion
/// Dispatch signature – `0xD0` / `0xE0`.. in `snap` – graphics otherwise).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Call {
    call: Cmd,
    pso: usize,
    rs: usize,
    views: std::collections::BTreeMap<u32, u64>,
}

/// The calls of `cmds` with the state each runs with (a root signature that changes drops
/// the root views, as D3D12 does).
fn calls(cmds: &[Cmd]) -> Vec<Call> {
    use std::collections::BTreeMap;
    let (mut crs, mut grs, mut pso) = (0, 0, 0);
    let (mut cv, mut gv) = (BTreeMap::new(), BTreeMap::new());
    let mut out = Vec::new();
    for c in cmds {
        match c {
            Cmd::ComputeRs(r) => {
                let r = *r;
                if r != crs {
                    cv.clear();
                }
                crs = r;
            }
            Cmd::GraphicsRs(r) => {
                let r = *r;
                if r != grs {
                    gv.clear();
                }
                grs = r;
            }
            Cmd::Pso(p) => pso = *p,
            Cmd::ComputeView(s, va) => {
                cv.insert(*s, *va);
            }
            Cmd::GraphicsView(s, va) => {
                gv.insert(*s, *va);
            }
            Cmd::Dispatch(_) | Cmd::Indirect { graphics: false, .. } => out.push(Call { call: c.clone(), pso, rs: crs, views: cv.clone() }),
            Cmd::DispatchMesh(_) | Cmd::Indirect { graphics: true, .. } => out.push(Call { call: c.clone(), pso, rs: grs, views: gv.clone() }),
            // (the title's pipeline set, with what it sets: as a call of its own, in order)
            Cmd::Bind(p) => {
                pso = *p;
                out.push(Call { call: c.clone(), pso, rs: 0, views: BTreeMap::new() });
            }
            Cmd::StencilRef(_)
            | Cmd::Topology(_)
            | Cmd::Scissors(_)
            | Cmd::Viewports(_)
            | Cmd::BlendFactor(_)
            | Cmd::DepthBounds(..)
            | Cmd::DepthBias(..) => {
                out.push(Call { call: c.clone(), pso, rs: 0, views: BTreeMap::new() });
            }
            Cmd::Barriers { .. } | Cmd::TimesBegin(_) | Cmd::TimesEnd => {}
        }
    }
    out
}

#[cfg(test)]
fn make_test_fence(initial: u64) -> (ID3D12Fence, Arc<AtomicU64>) {
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::AtomicU32;
    #[repr(C)]
    struct TestFence {
        vtable: *const usize,
        refs: AtomicU32,
        value: Arc<AtomicU64>,
    }
    unsafe extern "system" fn qi(_: *mut c_void, _: *const windows::core::GUID, out: *mut *mut c_void) -> windows::core::HRESULT {
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*this.cast::<TestFence>()).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*this.cast::<TestFence>();
        let left = f.refs.fetch_sub(1, Ordering::Release) - 1;
        if left == 0 {
            std::sync::atomic::fence(Ordering::Acquire);
            drop(Box::from_raw(this.cast::<TestFence>()));
        }
        left
    }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        (*this.cast::<TestFence>()).value.load(Ordering::Acquire)
    }
    extern "system" fn unexpected() {
        std::process::abort();
    }
    static VTABLE: std::sync::OnceLock<&'static [usize]> = std::sync::OnceLock::new();
    let vt = *VTABLE.get_or_init(|| {
        const SLOT: usize = size_of::<usize>();
        let mut v = vec![unexpected as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
        v[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.QueryInterface) / SLOT] = qi as usize;
        v[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
        v[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
        v[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
        Box::leak(v.into_boxed_slice())
    });
    let value = Arc::new(AtomicU64::new(initial));
    let ptr = Box::into_raw(Box::new(TestFence { vtable: vt.as_ptr(), refs: AtomicU32::new(1), value: Arc::clone(&value) }));
    let fence = unsafe { ID3D12Fence::from_raw(ptr.cast()) };
    (fence, value)
}

#[cfg(test)]
pub(super) fn lock_warp_tests() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
fn warp_device_for_test() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Dxgi::*};
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return None;
        }
        dev
    }
}

thread_local! {
    /// Runs on this thread before it puts buffers into `FREE_RES`.
    pub(super) static BEFORE_FREE: std::cell::RefCell<Option<Box<dyn Fn()>>> = const { std::cell::RefCell::new(None) };
}

thread_local! {
    static FENCED_PUBLISH_OBSERVATION: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

pub(super) fn observe_fenced_batch_publication() {
    FENCED_PUBLISH_OBSERVATION.with(|observed| {
        if observed.get().is_some() {
            observed.set(Some(matches!(FENCED_RES.try_lock(), Err(std::sync::TryLockError::WouldBlock))));
        }
    });
}

struct LaterFenceCompletion {
    oldest: ID3D12Fence,
    later_value: Arc<AtomicU64>,
    now: std::time::Instant,
    /// another thread reclaims the batch before the one that waits looks again
    taken_by_another: bool,
}

thread_local! {
    // Complete only the fences this test has registered, once allocation actually waits.
    static FENCES_TO_SIGNAL_ON_WAIT: std::cell::RefCell<Vec<(ID3D12Fence, Arc<AtomicU64>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static LATER_FENCE_COMPLETION: std::cell::RefCell<Option<LaterFenceCompletion>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn fence_wait_now() -> std::time::Instant {
    LATER_FENCE_COMPLETION.with_borrow(|schedule| {
        schedule.as_ref().map_or_else(std::time::Instant::now, |s| s.now)
    })
}

pub(super) fn signal_fence_on_wait(fence: &ID3D12Fence, polls: u32) {
    LATER_FENCE_COMPLETION.with_borrow_mut(|schedule| {
        if let Some(schedule) = schedule {
            if polls >= FENCE_WAIT_YIELD_POLLS {
                schedule.now += FENCE_WAIT_SLEEP;
            }
            if polls == FENCE_WAIT_YIELD_POLLS + 8 && schedule.oldest.as_raw() == fence.as_raw() {
                schedule.later_value.store(1, Ordering::Release);
                if schedule.taken_by_another {
                    std::thread::spawn(reclaim_fenced).join().unwrap();
                }
            }
        }
    });
    FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(|signals| {
        if let Some(index) = signals.iter().position(|(test, _)| test.as_raw() == fence.as_raw()) {
            let (_, value) = signals.swap_remove(index);
            value.store(1, Ordering::Release);
        }
    });
}

struct TestQueue(ID3D12CommandQueue);

impl TestQueue {
    unsafe fn new(dev: &ID3D12Device) -> Self {
        let q: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let raw = q.as_raw() as usize;
        // Drop any stale per-queue fence cached by an earlier unadopted test queue that freed this address.
        super::super::alloc_pool::forget_queue(super::super::present::QueueId::for_test(raw));
        Self(q)
    }
}

impl std::ops::Deref for TestQueue {
    type Target = ID3D12CommandQueue;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for TestQueue {
    fn drop(&mut self) {
        let raw = self.0.as_raw() as usize;
        super::super::alloc_pool::forget_queue(super::super::present::QueueId::for_test(raw));
        forget_two_pass_queue_log(raw);
    }
}

unsafe fn make_warp_copy_buf(dev: &ID3D12Device, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        state,
        None,
        &mut r,
    )
    .unwrap();
    r.unwrap()
}

unsafe fn write_buf_u32(buf: &ID3D12Resource, val: u32) {
    let mut p = std::ptr::null_mut();
    buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)).unwrap();
    *p.cast::<u32>() = val;
    buf.Unmap(0, None);
}

unsafe fn drain_queue(dev: &ID3D12Device, q: &ID3D12CommandQueue) {
    let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
    super::super::real::native_queue_signal(q, &f, 1).unwrap();
    crate::gpu::fence::wait(&f, 1, dev, None, 10_000).unwrap();
}

unsafe fn record_shared_copy_list(
    dev: &ID3D12Device,
    tag: u32,
    share_after: u32,
) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12Resource, ID3D12Resource, Arc<Shared>) {
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let list: ID3D12GraphicsCommandList =
        dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
    let raw = list.as_raw();
    super::super::list_x::on_create(raw, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
    reset(raw, alloc.as_raw() as usize, 0);
    let (rec, _va, cap, layout) = shared_records_for_with(
        raw,
        64 << 10,
        64 << 10,
        true,
        false,
        true,
        || u64::MAX,
        share_after,
        || Some(dev.clone()),
    )
    .expect("list should take shared record buffer");
    assert_eq!(cap, INDIRECT_RECORDS);
    assert_eq!(layout, Records::Whole);
    let (sh, has_res_buf) = with(raw, |s| (s.shared.clone(), s.res_buf.is_some()));
    let sh = sh.expect("State::shared must be populated");
    assert!(!has_res_buf, "shared recording must not allocate a private res_buf");

    let upload = make_warp_copy_buf(dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let readback = make_warp_copy_buf(dev, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    write_buf_u32(&upload, tag);
    write_buf_u32(&readback, 0);
    list.CopyBufferRegion(&rec, 0, &upload, 0, 4);
    emit_transition(&list, &rec, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list.CopyBufferRegion(&readback, 0, &rec, 0, 4);
    emit_transition(&list, &rec, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    list.Close().unwrap();
    (alloc, list, upload, readback, sh)
}

unsafe fn cleanup_test_list(list: &ID3D12GraphicsCommandList, alloc: &ID3D12CommandAllocator) {
    let raw = list.as_raw();
    forget(raw);
    super::super::list_x::on_release(raw as usize);
    super::super::alloc_pool::remove_for_test(alloc.as_raw() as usize);
}

struct FakeDeviceListHandle {
    _orig_vt: Box<[usize; 16]>,
    _ext_vt: Box<[usize; 17]>,
    obj: Box<FakeDeviceList>,
}

#[repr(C)]
struct FakeDeviceList {
    vt: *const usize,
    dev: ID3D12Device,
}

unsafe extern "system" fn fake_device_list_get_device(
    this: *mut c_void,
    _iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let f = &*(this as *const FakeDeviceList);
    *out = f.dev.clone().into_raw();
    0
}

impl FakeDeviceListHandle {
    unsafe fn new(dev: &ID3D12Device, alloc: usize) -> Self {
        let mut orig_vt = Box::new([0usize; 16]);
        orig_vt[7] = fake_device_list_get_device as *const () as usize;
        let mut ext_vt = Box::new([0usize; 17]);
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt[..]);
        let obj = Box::new(FakeDeviceList { vt: ext_vt.as_ptr().add(1), dev: dev.clone() });
        let raw = &*obj as *const FakeDeviceList as *mut c_void;
        super::super::list_x::on_create(raw, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw, alloc, 0);
        Self { _orig_vt: orig_vt, _ext_vt: ext_vt, obj }
    }

    fn ptr(&self) -> *mut c_void {
        &*self.obj as *const FakeDeviceList as *mut c_void
    }
}

impl Drop for FakeDeviceListHandle {
    fn drop(&mut self) {
        let raw = self.ptr();
        forget(raw);
        super::super::list_x::on_release(raw as usize);
    }
}

struct DirectQueuesOverride(Option<u32>);

impl DirectQueuesOverride {
    fn set(n: u32) -> Self {
        let prev = DIRECT_QUEUES_OVERRIDE.with(|c| c.replace(Some(n)));
        Self(prev)
    }
}

impl Drop for DirectQueuesOverride {
    fn drop(&mut self) {
        DIRECT_QUEUES_OVERRIDE.with(|c| c.set(self.0));
    }
}

struct TwoPassCapOverride(Option<u64>);

impl TwoPassCapOverride {
    fn set(cap: u64) -> Self {
        let prev = TWO_PASS_CAP_OVERRIDE.with(|c| c.replace(Some(cap)));
        Self(prev)
    }
}

impl Drop for TwoPassCapOverride {
    fn drop(&mut self) {
        TWO_PASS_CAP_OVERRIDE.with(|c| c.set(self.0));
    }
}

unsafe fn read_buf_u32(buf: &ID3D12Resource) -> u32 {
    let mut p = std::ptr::null_mut();
    buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut p)).unwrap();
    let v = *p.cast::<u32>();
    buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    v
}
