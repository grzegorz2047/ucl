use super::*;

#[cfg(feature = "t-d3d12x-sparse")]
mod chunk_hashes;
#[cfg(feature = "t-d3d12x-sparse")]
mod commit_recovery;
#[cfg(feature = "t-d3d12x-sparse")]
mod coordination;
#[cfg(feature = "t-d3d12x-sparse")]
mod cpu_views;
#[cfg(feature = "t-d3d12x-sparse")]
mod early_commits;
#[cfg(feature = "t-d3d12x-sparse")]
mod gpu_views;
#[cfg(feature = "t-d3d12x-sparse")]
mod holes;
#[cfg(feature = "t-d3d12x-sparse")]
mod immediates;
#[cfg(feature = "t-d3d12x-sparse")]
mod late_readbacks;
#[cfg(feature = "t-d3d12x-sparse")]
mod lazy_tiles;
#[cfg(feature = "t-d3d12x-sparse")]
mod memory_release;
#[cfg(feature = "t-d3d12x-sparse")]
mod metrics;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_view_drops;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_view_making;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_view_reclaim;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_view_states;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_view_walk;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_view_writes;
#[cfg(feature = "t-d3d12x-sparse")]
mod view_parts;
#[cfg(feature = "t-d3d12x-sparse")]
mod pool_compaction;
#[cfg(feature = "t-d3d12x-sparse")]
mod quarantine;
#[cfg(feature = "t-d3d12x-sparse")]
mod readback_order;
#[cfg(feature = "t-d3d12x-sparse")]
mod readbacks;
#[cfg(feature = "t-d3d12x-sparse")]
mod sparse_windows;
#[cfg(feature = "t-d3d12x-sparse")]
mod state_lock;
#[cfg(feature = "t-d3d12x-sparse")]
mod tile_homes;
#[cfg(feature = "t-d3d12x-sparse")]
mod tile_reuse;
#[cfg(feature = "t-d3d12x-sparse")]
mod upload_ring;
#[cfg(feature = "t-d3d12x-sparse")]
mod upload_slots;

thread_local! {
    /// The VirtualQuery calls `source_holes` made on this thread.
    pub(super) static VIRTUAL_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Run by `take_asks` on this thread between the look up of the asked tiles' pairs and
    /// their link (once)
    pub(super) static BEFORE_LINK: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
    /// Run by `remap_mirrors` on this thread between `tile_shows` and `link_mirror` (once).
    pub(super) static BEFORE_REMAP_LINK: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
    /// Run by `copy_and_move_in` on this thread right before waiting for `STATE` (once).
    pub(super) static BEFORE_COPY_AND_MOVE_STATE: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
    /// Run by `forget_mirrors` on this thread between dropping the queued asks and the asked
    /// set's tiles (once)
    pub(super) static BETWEEN_FORGETS: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
    /// The asks `forget_ask` counted on this thread (`MIRROR_FORGOTTEN` is every test's)
    pub(super) static ASKS_FORGOTTEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// `lazy_commits` for the test on this thread (`LazyCommits`; None: as the environment
    /// says). A thread's own: the other tests' states run beside it in this process.
    pub(super) static LAZY_COMMITS_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// `take_tile` finds no video memory on this thread
    pub(super) static NO_TILES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Next `n` `CreateHeap` calls in `take_tile` on this thread fail with `E_OUTOFMEMORY`
    /// (exercising `take_tile`'s recovery path, unlike `NO_TILES` which returns at the top).
    pub(super) static FAIL_HEAPS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Per-thread queue completion snapshot override for quarantine/retirement tests so no
    /// other test waits for a queue in `Preparing`.
    pub(super) static TEST_COMPLETION_SNAPSHOT: std::cell::RefCell<Option<Box<dyn FnMut() -> super::super::present::QueueCompletionTry>>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread override for `State::reclaim_views_under_state` in unit tests.
    pub(super) static RECLAIM_UNDER_STATE_HOOK: std::cell::RefCell<Option<Box<dyn FnMut() -> bool>>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread override for `sparse::reclaim_views` (redirects callers such as
    /// `vram::reclaim_under_pressure` to an isolated `State` + `ViewDropCoord`).
    pub(super) static RECLAIM_VIEWS_OVERRIDE: std::cell::RefCell<Option<Box<dyn FnMut(std::time::Duration) -> bool>>> =
        const { std::cell::RefCell::new(None) };
    /// Per-thread timed override for `sparse::reclaim_views_timed` (preserves pre-`STATE` wait
    /// accounting and remaining wall-cap forwarding for error-limit loop tests).
    pub(super) static RECLAIM_VIEWS_TIMED_OVERRIDE: std::cell::RefCell<
        Option<Box<dyn FnMut(std::time::Duration, std::time::Duration) -> (bool, std::time::Duration)>>,
    > = const { std::cell::RefCell::new(None) };
    /// Forces `start_global_view_worker()` to simulate a thread-spawn failure on this thread.
    pub(super) static FAIL_VIEW_WORKER_SPAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Forces the next `n` `State::signal()` calls on this thread to skip signaling and return `false`.
    pub(super) static FAIL_NEXT_SIGNALS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Per-thread override for `null_tiles_read_zero()` so Tier-1 zero-heap paths can be tested
    /// on Tier-2+ hardware.
    pub(super) static NULL_TILES_READ_ZERO_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Per-thread override for submit step-5 batch size (default `MAX_BATCH = 256`).
    pub(super) static STEP5_BATCH_SIZE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `show_pages_with_uma`'s per-pass wait limit (default 250 ms).
    pub(super) static VIEW_WAIT_LIMIT_OVERRIDE: std::cell::Cell<Option<std::time::Duration>> =
        const { std::cell::Cell::new(None) };
}

pub(super) struct ReclaimViewsOverrideGuard;
impl Drop for ReclaimViewsOverrideGuard {
    fn drop(&mut self) {
        RECLAIM_VIEWS_OVERRIDE.with(|h| *h.borrow_mut() = None);
    }
}

pub(super) fn set_reclaim_views_override(
    f: impl FnMut(std::time::Duration) -> bool + 'static,
) -> ReclaimViewsOverrideGuard {
    RECLAIM_VIEWS_OVERRIDE.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    ReclaimViewsOverrideGuard
}

pub(super) struct ReclaimViewsTimedOverrideGuard;
impl Drop for ReclaimViewsTimedOverrideGuard {
    fn drop(&mut self) {
        RECLAIM_VIEWS_TIMED_OVERRIDE.with(|h| *h.borrow_mut() = None);
    }
}

pub(super) fn set_reclaim_views_timed_override(
    f: impl FnMut(std::time::Duration, std::time::Duration) -> (bool, std::time::Duration) + 'static,
) -> ReclaimViewsTimedOverrideGuard {
    RECLAIM_VIEWS_TIMED_OVERRIDE.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    ReclaimViewsTimedOverrideGuard
}

pub(super) struct CompletionSnapshotGuard;
impl Drop for CompletionSnapshotGuard {
    fn drop(&mut self) {
        TEST_COMPLETION_SNAPSHOT.with(|h| *h.borrow_mut() = None);
    }
}

pub(super) fn set_test_completion_snapshot(
    f: impl FnMut() -> super::super::present::QueueCompletionTry + 'static,
) -> CompletionSnapshotGuard {
    TEST_COMPLETION_SNAPSHOT.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    CompletionSnapshotGuard
}

static GLOBAL_TEST_COMPLETION_SNAPSHOT_FAILED: AtomicBool = AtomicBool::new(false);

pub(super) fn take_test_completion_snapshot_try() -> Option<super::super::present::QueueCompletionTry> {
    if let Some(snap) = TEST_COMPLETION_SNAPSHOT.with(|h| h.borrow_mut().as_mut().map(|f| f())) {
        return Some(snap);
    }
    if GLOBAL_TEST_COMPLETION_SNAPSHOT_FAILED.load(Ordering::Acquire) {
        return Some(super::super::present::QueueCompletionTry::Failed);
    }
    None
}

/// The runs of the tiles mapped, made from all of them (but those over a CPU view: their
/// own addresses are no CPU memory).
fn runs_of(s: &State) -> BTreeMap<usize, usize> {
    let mut tiles: Vec<usize> = s.mapped.iter().filter(|(_, e)| e.src == 0).map(|(&t, _)| t).collect();
    tiles.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for t in tiles {
        match runs.last_mut() {
            Some(last) if last.1 == t => last.1 = t + TILE,
            _ => runs.push((t, t + TILE)),
        }
    }
    runs.into_iter().collect()
}

/// A device of the test's own (a software one without a GPU).
pub(in crate::hle::d3d12x) unsafe fn test_device() -> ID3D12Device {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
    let mut dev: Option<ID3D12Device> = None;
    if std::env::var_os("UCL_TEST_WARP").is_some() || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
    }
    dev.expect("D3D12 device")
}

/// Whether `dev` is a software device (WARP, or the Microsoft Basic Render Driver CI runs on,
/// which is the default adapter there and need not carry DXGI_ADAPTER_FLAG_SOFTWARE).
pub(in crate::hle::d3d12x) unsafe fn software(dev: &ID3D12Device) -> bool {
    use windows::Win32::Graphics::Dxgi::*;
    let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else { return false };
    let adapter: windows::core::Result<IDXGIAdapter1> = factory.EnumAdapterByLuid(dev.GetAdapterLuid());
    adapter.and_then(|a| a.GetDesc1()).is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || (d.VendorId, d.DeviceId) == (0x1414, 0x8c))
}

/// `f` on another thread while this one holds the sparse state (as `before_execute` does
/// around its D3D12 calls, which can wait for that thread): did `f` finish without waiting
/// for the state? The thread runs before the state is taken, so its start is not timed.
fn returns_while_the_state_is_held(f: impl FnOnce() + Send + 'static) -> bool {
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        let _ = ready_tx.send(());
        let _ = go_rx.recv();
        f();
        let _ = tx.send(());
    });
    ready_rx.recv().unwrap();
    let held = STATE.lock().unwrap();
    go_tx.send(()).unwrap();
    let done = rx.recv_timeout(std::time::Duration::from_secs(5));
    drop(held);
    let joined = t.join();
    assert!(joined.is_ok(), "the thread panicked: {joined:?}");
    done.is_ok()
}

/// Wait until the GPU is through with the queues of a state that goes away, before they and the
/// memory they name do. (The process's own state stays to the end; a test's does not, and work still
/// queued then can take the device with it, or leave `send_tile_mapping`'s fence without its signal,
/// and with that all other tests' mappings waiting for good.) On a fence of its own, as a test may
/// have put another in the state's place; a queue that a test holds is given up on after a while.
pub(super) fn finish_queues(s: &State) {
    let left = |t0: std::time::Instant| t0.elapsed() < std::time::Duration::from_secs(5);
    unsafe {
        for queue in std::iter::once(&s.queue).chain(s.rbq.as_ref().map(|(q, _)| q)) {
            let Ok(fence) = s.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { return };
            if super::super::real::native_queue_signal(queue, &fence, 1).is_err() {
                continue;
            }
            let t0 = std::time::Instant::now();
            while super::super::real::fence_completed(&fence) < 1 && left(t0) {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            if super::super::real::fence_completed(&fence) < 1 {
                eprintln!("sparse tests: a state went away with its queue held");
            }
        }
    }
}

struct SignalOnDrop(ID3D12Fence, u64);

impl Drop for SignalOnDrop {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.Signal(self.1);
        }
    }
}

unsafe fn test_state_with_reserved(tiles: usize) -> (usize, State) {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;

    let dev = test_device();
    let base = VirtualAlloc(std::ptr::null(), tiles * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
    assert!(base != 0 && base % TILE == 0);
    let mut reserved: Option<ID3D12Resource> = None;
    dev.CreateReservedResource(&buffer_desc((tiles * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
        .expect("CreateReservedResource");
    let reserved = reserved.expect("reserved buffer");
    let s = new_state(&dev, vec![(base, reserved)]).expect("state");
    (base, s)
}

/// `UCL_SPARSE_LAZY` on (or off) for this thread while it lives, and `take_tile` finding no
/// video memory while `no_tiles` is set.
struct Lazy;
impl Lazy {
    fn on(on: bool) -> Lazy {
        LAZY_COMMITS_FOR_TEST.with(|c| c.set(Some(on)));
        Lazy
    }
    fn no_tiles(&self, none: bool) {
        NO_TILES.with(|c| c.set(none));
    }
}
impl Drop for Lazy {
    fn drop(&mut self) {
        LAZY_COMMITS_FOR_TEST.with(|c| c.set(None));
        NO_TILES.with(|c| c.set(false));
    }
}

/// The tiles `flush_parked` quarantined, once the sparse queue and the title queues are past
/// them (`drain_quarantined`), waited for up to 5 s.
unsafe fn settle_quarantined(s: &mut State) {
    s.wait_for(s.value);
    let start = std::time::Instant::now();
    while !s.quarantined.is_empty() && start.elapsed() < std::time::Duration::from_secs(5) {
        if !s.drain_quarantined() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// xorshift64*: the same sequence on every run
fn next(x: &mut u64) -> u64 {
    *x ^= *x >> 12;
    *x ^= *x << 25;
    *x ^= *x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// A sparse window of the test's own over a GPU view, and the CPU view the view shows, paired
/// by `kernelx::mirrors` as a retail title's are (`tiles` tiles each, a size no other test
/// pairs: pairs are made by size). The window's address space (4 GiB, a window's) is reserved
/// with no access: a CPU touch of it faults the test. The CPU view is reserved, and committed
/// where the test says. The window's buffer has `tiles` tiles.
struct Views {
    s: State,
    dev: ID3D12Device,
    buf: ID3D12Resource,
    /// the title's queue its submits go to
    title: ID3D12CommandQueue,
    w: usize,
    c: usize,
}

impl Views {
    /// None: the device has no reserved buffers
    unsafe fn new(tiles: usize) -> Option<Views> {
        use windows_sys::Win32::System::Memory::MEM_RESERVE;
        let dev = test_device();
        let mut buf: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buffer_desc((tiles * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).ok()?;
        let buf = buf?;
        let w = VirtualAlloc(std::ptr::null(), crate::gpu::uma::WINDOW, MEM_RESERVE, PAGE_NOACCESS) as usize;
        let c = VirtualAlloc(std::ptr::null(), tiles * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(w != 0 && c != 0 && w % TILE == 0 && c % TILE == 0);
        crate::hle::kernelx::mirrors::reserved(c, tiles * TILE, 0x2040_2000, PAGE_READWRITE);
        crate::hle::kernelx::mirrors::reserved(w, tiles * TILE, 0x2040_2000, 0x801);
        assert_eq!(cpu_of(w + 0x1_2345), c + 0x1_2345, "the views are paired");
        let title: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let mut s = new_state(&dev, vec![(w, buf.clone())]).expect("state");
        // (what its decommits are told of is the test's own)
        s.sources = Box::leak(Box::default());
        Some(Views { s, dev, buf, title, w, c })
    }

    /// Commit tiles `k..k + n` of the CPU view.
    unsafe fn commit(&self, k: usize, n: usize) {
        assert!(!VirtualAlloc((self.c + k * TILE) as *const c_void, n * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
    }

    /// Write tiles `k..k + n` of the CPU view with bytes made from `seed`.
    unsafe fn write(&self, k: usize, n: usize, seed: u64) {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for i in 0..n * TILE / 8 {
            *((self.c + k * TILE) as *mut u64).add(i) = next(&mut x);
        }
    }

    /// The bytes of tile `k` of the CPU view.
    unsafe fn cpu_tile(&self, k: usize) -> Vec<u8> {
        std::slice::from_raw_parts((self.c + k * TILE) as *const u8, TILE).to_vec()
    }

    /// Tiles `0..n` of the GPU view asked for (`map_mirror`), taken by the test's state as a
    /// submit takes them (other tests' asks stay queued).
    fn ask(&mut self, n: usize) {
        let (lo, hi) = (self.w, self.w + n * TILE);
        map_mirror(lo, hi - lo);
        MIRROR_ASKS.lock().unwrap().retain(|&t| t < lo || t >= hi);
        self.s.asks.extend((lo..hi).step_by(TILE));
    }

    /// The tiles of `0..n` queued by `remapped`, taken by the test's state as a submit takes
    /// them (other tests' stay queued).
    fn take_remaps(&mut self, n: usize) {
        let (lo, hi) = (self.w, self.w + n * TILE);
        let mut q = REMAPS.lock().unwrap();
        self.s.remaps.extend(q.iter().copied().filter(|&t| t >= lo && t < hi));
        q.retain(|&t| t < lo || t >= hi);
    }

    /// A submit of the title, with the CPU pages `dirty` written since the last.
    /// Uses a generous 10 s show-wait override when the caller has not installed a shorter
    /// `VIEW_WAIT_LIMIT_OVERRIDE`, avoiding spurious Late fallbacks under parallel test load.
    unsafe fn submit(&mut self, dirty: &[usize]) {
        struct RestoreWaitLimit(Option<std::time::Duration>, bool);
        impl Drop for RestoreWaitLimit {
            fn drop(&mut self) {
                if self.1 {
                    VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(self.0));
                }
            }
        }
        let prev = VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.get());
        let _restore = if prev.is_none() {
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(Some(std::time::Duration::from_secs(10))));
            RestoreWaitLimit(prev, true)
        } else {
            RestoreWaitLimit(prev, false)
        };
        let title = self.title.clone();
        let _ = self.s.before_execute_on(&title, dirty, PAGE);
    }

    /// `len` bytes at `off` of `res` as the GPU has them, after what was sent to it.
    unsafe fn gpu_bytes(&mut self, res: &ID3D12Resource, off: usize, len: usize) -> Vec<u8> {
        let mut d = buffer_desc(len as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut back: Option<ID3D12Resource> = None;
        self.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back).expect("readback buffer");
        let back = back.expect("readback buffer");
        let alloc: ID3D12CommandAllocator = self.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = self.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&back, 0, res, off as u64, len as u64);
        list.Close().expect("Close");
        self.s.flush_pending();
        let cmd: ID3D12CommandList = list.cast().expect("list");
        super::super::real::native_queue_execute(&self.s.queue, &cmd);
        self.s.signal();
        self.s.wait_for(self.s.value);
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("Map");
        let out = std::slice::from_raw_parts(p as *const u8, len).to_vec();
        back.Unmap(0, None);
        out
    }
}

impl Drop for Views {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::MEM_RELEASE;
        unsafe {
            self.s.wait_for(self.s.value);
            crate::hle::kernelx::mirrors::released(self.c);
            crate::hle::kernelx::mirrors::released(self.w);
            VirtualFree(self.c as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(self.w as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

/// `n` physical pages of the title mapped at their home, one after the other (a pool for the
/// queue's page mappings whose pages a tile may show): (the pages, the home). None: no unified
/// memory.
unsafe fn home_pages(n: usize) -> Option<(Vec<usize>, usize)> {
    use crate::hle::kernelx::{AllocateTitlePhysicalPages, MapTitlePhysicalPages};
    crate::gpu::uma::get()?;
    let (mut k, mut pages) = (n, vec![0usize; n]);
    assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut k, pages.as_mut_ptr()), 1);
    let home = MapTitlePhysicalPages(std::ptr::null_mut(), n, 0, 4, pages.as_mut_ptr()) as usize;
    assert!(home != 0 && home % TILE == 0);
    Some((pages, home))
}

/// One call of the queue's page-mapping method: `ranges` (kind, start, count) from GPU-view
/// address `dest` on, in the pool of `pages` pages at `pool`.
unsafe fn map_pages_at(dest: usize, ranges: &[[u32; 3]], pool: usize, pages: u32) {
    // (a batch: the first destination, the number of ranges, a pointer to them)
    let batch = [dest as u64, ranges.len() as u64, ranges.as_ptr() as u64];
    assert!(crate::hle::kernelx::mirrors::apply_batches(1, batch.as_ptr() as usize, pool, pages).is_some());
}

struct SendQueue(ID3D12CommandQueue);
unsafe impl Send for SendQueue {}

struct IsolatedAsyncState {
    dev: ID3D12Device,
    base: usize,
    gen: u32,
    state: Arc<Mutex<Option<State>>>,
    rb: Arc<SharedReadbacks>,
    rb_submit: Arc<Mutex<RbSubmit>>,
}

impl IsolatedAsyncState {
    unsafe fn new() -> Self {
        let (base, mut s) = test_state_with_reserved(1);
        assert!(!VirtualAlloc(base as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        s.commit_range(base, TILE);
        s.flush_pending();
        std::ptr::write_bytes(base as *mut u8, 0, TILE);
        let dev = s.dev.clone();
        let gen = s.mapped[&base].gen;
        let rb = Arc::clone(&s.readbacks);
        let rb_submit = Arc::clone(&s.rb_submit);
        assert!(s.rbq.is_some(), "async readback queue required");
        Self { dev, base, gen, state: Arc::new(Mutex::new(Some(s))), rb, rb_submit }
    }

    unsafe fn make_job(&self, byte: u8, len: usize, title_f: ID3D12Fence, done_f: ID3D12Fence, rb_v: u64, done_v: u64) -> RbJob {
        let mut job = take_or_alloc_rb_job(&self.dev, &self.rb, len, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("readback job");
        std::ptr::write_bytes(job.ptr, byte, len);
        job.copies.clear();
        job.copies.push((self.base, 0, len, self.gen, true));
        job.rb_v = rb_v;
        job.done_v = done_v;
        job.fences = Some((title_f, done_f));
        job
    }
}

impl Drop for IsolatedAsyncState {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::MEM_RELEASE;
        let mut old = self.state.lock().unwrap().take();
        if let Some(s) = old.as_mut() {
            unsafe {
                s.wait_for(s.value);
            }
        }
        drop(old);
        unsafe {
            let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

unsafe fn read_global_res_u32(s: &mut State, res: &ID3D12Resource, offset: u64) -> u32 {
    let mut d = buffer_desc(4);
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    let mut back: Option<ID3D12Resource> = None;
    s.dev
        .CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &d,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut back,
        )
        .expect("readback buffer");
    let back = back.expect("readback buffer");
    let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
    let list: ID3D12GraphicsCommandList = s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
    list.CopyBufferRegion(&back, 0, res, offset, 4);
    list.Close().expect("Close");
    s.flush_pending();
    // (the caller holds `STATE`: as a title's submission this would look at the title's memory
    // first, which takes `STATE` again)
    super::super::title_textures::own_work(|| s.queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]));
    s.signal();
    s.wait_for(s.value);
    let mut p = std::ptr::null_mut();
    back.Map(0, None, Some(&mut p)).expect("Map");
    let val = std::ptr::read(p as *const u32);
    back.Unmap(0, None);
    val
}

unsafe fn write_global_res_u32(s: &mut State, res: &ID3D12Resource, offset: u64, value: u32) {
    let mut d = buffer_desc(4);
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    let mut up: Option<ID3D12Resource> = None;
    s.dev
        .CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &d,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up,
        )
        .expect("upload buffer");
    let up = up.expect("upload buffer");
    let mut p = std::ptr::null_mut();
    up.Map(0, None, Some(&mut p)).expect("Map");
    std::ptr::write(p as *mut u32, value);
    up.Unmap(0, None);
    let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
    let list: ID3D12GraphicsCommandList = s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
    list.CopyBufferRegion(res, offset, &up, 0, 4);
    list.Close().expect("Close");
    s.flush_pending();
    super::super::title_textures::own_work(|| s.queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]));
    s.signal();
    s.wait_for(s.value);
}

thread_local! {
    /// `no_source` finds no address space.
    pub(super) static NO_SOURCE_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `NO_TILES` until then.
    pub(super) static NO_TILES_UNTIL: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

struct NoTilesGuard;
impl NoTilesGuard {
    fn on() -> Self {
        NO_TILES.with(|c| c.set(true));
        Self
    }
}
impl Drop for NoTilesGuard {
    fn drop(&mut self) {
        NO_TILES.with(|c| c.set(false));
    }
}

struct IsolatedViews {
    state: Arc<Mutex<Option<State>>>,
    rb: Arc<SharedReadbacks>,
    dev: ID3D12Device,
    buf: ID3D12Resource,
    title: ID3D12CommandQueue,
    w: usize,
    c: usize,
}

impl IsolatedViews {
    unsafe fn new(tiles: usize) -> Option<Self> {
        use windows_sys::Win32::System::Memory::MEM_RESERVE;
        let dev = test_device();
        let mut buf: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buffer_desc((tiles * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).ok()?;
        let buf = buf?;
        let w = VirtualAlloc(std::ptr::null(), crate::gpu::uma::WINDOW, MEM_RESERVE, PAGE_NOACCESS) as usize;
        let c = VirtualAlloc(std::ptr::null(), tiles * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(w != 0 && c != 0 && w % TILE == 0 && c % TILE == 0);
        crate::hle::kernelx::mirrors::reserved(c, tiles * TILE, 0x2040_2000, PAGE_READWRITE);
        crate::hle::kernelx::mirrors::reserved(w, tiles * TILE, 0x2040_2000, 0x801);
        let title: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let mut s = new_state(&dev, vec![(w, buf.clone())]).expect("state");
        s.sources = Box::leak(Box::default());
        let rb = Arc::clone(&s.readbacks);
        Some(Self {
            state: Arc::new(Mutex::new(Some(s))),
            rb,
            dev,
            buf,
            title,
            w,
            c,
        })
    }

    unsafe fn commit(&self, k: usize, n: usize) {
        assert!(!VirtualAlloc((self.c + k * TILE) as *const c_void, n * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
    }

    unsafe fn write(&self, k: usize, n: usize, seed: u64) {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for i in 0..n * TILE / 8 {
            *((self.c + k * TILE) as *mut u64).add(i) = next(&mut x);
        }
    }
}

impl Drop for IsolatedViews {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::MEM_RELEASE;
        let q_raw = self.title.as_raw() as usize;
        let mut old = self.state.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(s) = old.as_mut() {
            unsafe {
                s.wait_for(s.value);
            }
        }
        drop(old);
        RAN_BEHIND.lock().unwrap().remove(&q_raw);
        super::super::queue_submit::release(q_raw, || 0);
        unsafe {
            crate::hle::kernelx::mirrors::released(self.c);
            crate::hle::kernelx::mirrors::released(self.w);
            VirtualFree(self.c as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(self.w as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

thread_local! {
    static FAIL_RB_CLOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static BEFORE_LATE_READBACK_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> = const { std::cell::RefCell::new(None) };
    static BEFORE_WAIT_FOR_DURATION_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn take_fail_rb_close() -> bool {
    FAIL_RB_CLOSE.with(|c| c.replace(false))
}

pub(super) fn run_before_wait_for_duration_hook() {
    let mut hook = BEFORE_WAIT_FOR_DURATION_HOOK.with(|cell| cell.borrow_mut().take());
    if let Some(ref mut f) = hook {
        f();
    }
    BEFORE_WAIT_FOR_DURATION_HOOK.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = hook;
        }
    });
}

pub(super) fn run_before_late_readback_hook() {
    let mut hook = BEFORE_LATE_READBACK_HOOK.with(|cell| cell.borrow_mut().take());
    if let Some(ref mut f) = hook {
        f();
    }
    BEFORE_LATE_READBACK_HOOK.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = hook;
        }
    });
}

impl Views {
    fn attach_fake(&mut self) -> super::super::page_view::fake::FakeViewControl {
        let (maker, ctrl) = super::super::page_view::fake::FakeViewMaker::new();
        assert!(unsafe { self.s.enable_page_views(Box::new(maker)) }, "enable_page_views failed");
        ctrl
    }

    unsafe fn attach_fake_gpu(&mut self) -> super::super::page_view::fake::FakeViewControl {
        let va = self.buf.GetGPUVirtualAddress();
        let size = self.s.window_sizes[0] as u64;
        let (maker, ctrl) = super::super::page_view::fake::FakeViewMaker::with_gpu(
            self.dev.clone(),
            vec![(va, size, self.buf.clone())],
        );
        assert!(self.s.enable_page_views(Box::new(maker)), "enable_page_views failed");
        ctrl
    }

    unsafe fn gpu_va(&self, w: usize) -> u64 {
        self.buf.GetGPUVirtualAddress() + (w - self.w) as u64
    }

    /// Link `w -> c`, map a page view through the attached `ViewMaker`, and install it in `live`.
    unsafe fn insert_live_view(&mut self, w: usize, c: usize) -> (u64, i64) {
        if self.s.mirror_src.get(&w) != Some(&c) {
            self.s.unlink_kept(w);
            self.s.link_mirror(w, c);
        }
        let at = self.gpu_va(w);
        let req = super::super::page_view::MapReq { cpu: c, at, bytes: TILE };
        let mut offs = Vec::new();
        self.s
            .page_views
            .as_mut()
            .expect("attach_fake must be called first")
            .maker
            .map(&[req], &mut offs)
            .expect("fake map call");
        assert_eq!(offs.len(), 1);
        assert!(offs[0].made(), "expected a view, got {:?}", offs[0]);
        let cur_epoch = self.s.mirror_link_epoch.get(&w).copied().unwrap_or(0);
        let pv = self.s.page_views.as_mut().unwrap();
        pv.again.remove(&w);
        pv.emptied.remove(&w);
        pv.live.insert(w, View { c, at, shown: offs[0], refusals: 0, epoch: cur_epoch });
        self.s.views_are_apart();
        (at, offs[0].offset)
    }

    /// Copy `bytes` into `self.buf` at `off` on `queue` and wait for completion.
    unsafe fn gpu_fill(&self, queue: &ID3D12CommandQueue, off: usize, bytes: &[u8]) {
        let mut d = buffer_desc(bytes.len() as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut up: Option<ID3D12Resource> = None;
        self.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = self.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            self.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&self.buf, off as u64, &up, 0, bytes.len() as u64);
        list.Close().expect("Close");
        let cmd: ID3D12CommandList = list.cast().expect("cmd");
        super::super::real::native_queue_execute(queue, &cmd);
        let fence: ID3D12Fence = self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        super::super::real::native_queue_signal(queue, &fence, 1).expect("signal");
        let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(1, ev).expect("SetEventOnCompletion");
        let _ = windows::Win32::System::Threading::WaitForSingleObject(ev, 5000);
        let _ = windows::Win32::Foundation::CloseHandle(ev);
    }

    /// Move this `Views`'s `State` into an isolated `TestViewWorker` while retaining cleanup
    /// ownership of the CPU/GPU view reservations until after the worker thread joins.
    fn into_worker(
        self,
        snapshot: Arc<Mutex<Box<dyn FnMut() -> super::super::present::QueueCompletionTry + Send>>>,
    ) -> TestViewWorker {
        self.into_worker_opts(snapshot, false, 25)
    }

    fn into_worker_opts(
        self,
        snapshot: Arc<Mutex<Box<dyn FnMut() -> super::super::present::QueueCompletionTry + Send>>>,
        only_on_request: bool,
        stage2_delay_ms: u64,
    ) -> TestViewWorker {
        let md = std::mem::ManuallyDrop::new(self);
        let (s, dev, buf, title, w, c) = unsafe {
            (
                std::ptr::read(&md.s),
                std::ptr::read(&md.dev),
                std::ptr::read(&md.buf),
                std::ptr::read(&md.title),
                md.w,
                md.c,
            )
        };
        TestViewWorker::spawn_with_views_opts(s, dev, buf, title, w, c, snapshot, only_on_request, stage2_delay_ms)
    }
}

type TestSnapshotFn = Arc<Mutex<Box<dyn FnMut() -> super::super::present::QueueCompletionTry + Send>>>;

struct TestViewWorker {
    state: Arc<Mutex<Option<State>>>,
    coord: Arc<ViewDropCoord>,
    handle: Option<std::thread::JoinHandle<()>>,
    dev: ID3D12Device,
    buf: ID3D12Resource,
    title: ID3D12CommandQueue,
    w: usize,
    c: usize,
}

impl TestViewWorker {
    #[allow(clippy::too_many_arguments)]
    fn spawn_with_views_opts(
        s: State,
        dev: ID3D12Device,
        buf: ID3D12Resource,
        title: ID3D12CommandQueue,
        w: usize,
        c: usize,
        snapshot: TestSnapshotFn,
        only_on_request: bool,
        stage2_delay_ms: u64,
    ) -> Self {
        let state = Arc::new(Mutex::new(Some(s)));
        let coord = Arc::new(ViewDropCoord::new());
        coord.only_on_request.store(only_on_request, Ordering::Release);
        coord.stage2_delay_ms.store(stage2_delay_ms, Ordering::Release);
        let st_t = Arc::clone(&state);
        let co_t = Arc::clone(&coord);
        let handle = std::thread::Builder::new()
            .name("test-view-drops".into())
            .spawn(move || {
                let _snap = set_test_completion_snapshot(move || (snapshot.lock().unwrap())());
                run_view_drop_worker(&st_t, &co_t);
            })
            .expect("spawn test view worker");
        Self { state, coord, handle: Some(handle), dev, buf, title, w, c }
    }

    fn reclaim(&self, limit: std::time::Duration) -> bool {
        reclaim_views_in(&self.state, &self.coord, limit)
    }

    fn wake(&self) {
        self.coord.wake();
    }

    fn wait_until(&self, pred: impl Fn(&State) -> bool, msg: &str) {
        let start = std::time::Instant::now();
        loop {
            {
                let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = g.as_ref() {
                    if pred(s) {
                        return;
                    }
                }
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(5), "timed out waiting: {msg}");
            self.coord.wake();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
}

impl Drop for TestViewWorker {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::MEM_RELEASE;
        self.coord.stop.store(true, Ordering::Release);
        self.coord.wake();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        unsafe {
            if let Some(s) = self.state.lock().unwrap_or_else(|e| e.into_inner()).take() {
                s.wait_for(s.value);
                drop(s);
            }
            super::super::queue_submit::release(self.title.as_raw() as usize, || 0);
            let _ = &self.buf;
            let _ = &self.dev;
            crate::hle::kernelx::mirrors::released(self.c);
            crate::hle::kernelx::mirrors::released(self.w);
            VirtualFree(self.c as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(self.w as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

fn ready_snapshot_for(queues: Vec<ID3D12CommandQueue>) -> TestSnapshotFn {
    Arc::new(Mutex::new(Box::new(move || super::super::present::QueueCompletionTry::Ready {
        active: queues.clone(),
        retiring: Vec::new(),
    })))
}

#[test]
fn sparse_w10_v1_proactive_direct_l0_and_pressure_drain_floor() {
    assert_eq!(SPARSE_DRAIN_FREE_PCT_DEFAULT, 75);
    assert_eq!(SPARSE_DRAIN_FREE_PCT_PRESSURE, 40);
    assert_eq!(effective_sparse_drain_free_pct(None, false), 75);
    assert_eq!(effective_sparse_drain_free_pct(None, true), 40);
    assert_eq!(effective_sparse_drain_free_pct(Some(60), true), 60);
    assert_eq!(effective_sparse_drain_free_pct(Some(60), false), 60);
    assert_eq!(parse_sparse_drain_free_pct_override(None), None);
    assert_eq!(parse_sparse_drain_free_pct_override(Some("0")), None);
    assert_eq!(parse_sparse_drain_free_pct_override(Some("bad")), None);
    assert_eq!(parse_sparse_drain_free_pct_override(Some("55")), Some(55));
    assert_eq!(parse_sparse_drain_free_pct_override(Some("120")), Some(99));

    const TWO_GIB: u64 = 2 << 30;
    let mut headroom_calls = 0usize;
    let mut check = |wait, on, asked, pressure, usage, pinned, allow| {
        let before = headroom_calls;
        let got = should_try_direct_l0_mirror(wait, on, asked, pressure, usage, pinned, || {
            headroom_calls += 1;
            allow
        });
        (got, headroom_calls - before)
    };

    // Every cheap rejection must short-circuit without calling `host_headroom_ok`.
    assert_eq!(check(false, true, true, false, Some(TWO_GIB - 1), false, true), (false, 0));
    assert_eq!(check(true, true, true, true, Some(TWO_GIB), false, true), (false, 0));
    assert_eq!(check(false, false, true, true, Some(TWO_GIB), false, true), (false, 0));
    assert_eq!(check(false, true, false, true, Some(TWO_GIB), false, true), (false, 0));
    assert_eq!(check(false, true, true, true, Some(TWO_GIB), true, true), (false, 0));

    // Only eligible candidates invoke `host_headroom_ok` exactly once.
    assert_eq!(check(false, true, true, false, Some(TWO_GIB), false, true), (true, 1));
    assert_eq!(check(false, true, true, true, None, false, true), (true, 1));
    assert_eq!(check(false, true, true, true, Some(TWO_GIB), false, false), (false, 1));
}
