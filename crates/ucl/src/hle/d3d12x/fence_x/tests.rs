#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

/// The cell follows the fence: CPU signals at once, queue signals when the GPU is there –
/// also one queued before the address was asked for.
#[test]
fn the_cell_follows_the_fence() {
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(5, D3D12_FENCE_FLAG_NONE).unwrap();
        let p = fence.as_raw();
        let wait = |cell: *const u64, v: u64| {
            let t = std::time::Instant::now();
            while (*(cell as *const AtomicU64)).load(Ordering::Acquire) != v {
                assert!(t.elapsed().as_secs() < 5, "cell never became {v}");
                std::thread::yield_now();
            }
        };
        queue.Signal(&fence, 6).unwrap();
        note_queue_signal(p as usize, 6);
        let cell = completed_value_address(p);
        assert_eq!(cell, completed_value_address(p));
        wait(cell, 6);
        queue.Signal(&fence, 7).unwrap();
        note_queue_signal(p as usize, 7);
        wait(cell, 7);
        fence.Signal(9).unwrap();
        note_cpu_signal(p as usize);
        assert_eq!(*cell, 9);
        std::mem::forget(fence); // the map keeps its address
    }
}

struct Gate {
    entered: Arc<std::sync::Barrier>,
    release: Arc<std::sync::Barrier>,
}

#[repr(C)]
struct MockFence {
    vtable: *const usize,
    val: AtomicU64,
    calls: std::sync::atomic::AtomicUsize,
    gate: Mutex<Option<Gate>>,
}
unsafe impl Send for MockFence {}
unsafe impl Sync for MockFence {}

impl MockFence {
    fn new(val: u64) -> Box<Self> {
        use std::mem::{offset_of, size_of};
        unsafe extern "system" fn get_val(this: *mut c_void) -> u64 {
            let f = &*this.cast::<MockFence>();
            f.calls.fetch_add(1, Ordering::AcqRel);
            let v = f.val.load(Ordering::Acquire);
            if let Some(g) = f.gate.lock().unwrap().take() {
                g.entered.wait();
                g.release.wait();
            }
            v
        }
        extern "system" fn unexpected() { std::process::abort(); }
        const SLOT: usize = size_of::<usize>();
        const LEN: usize = size_of::<ID3D12Fence_Vtbl>() / SLOT;
        static VT: OnceLock<[usize; LEN]> = OnceLock::new();
        let vt = VT.get_or_init(|| {
            let mut t = [unexpected as usize; LEN];
            t[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = get_val as usize;
            t
        });
        Box::new(Self { vtable: vt.as_ptr(), val: AtomicU64::new(val), calls: Default::default(), gate: Mutex::new(None) })
    }
    fn as_ptr(&self) -> *mut c_void { std::ptr::from_ref(self) as *mut c_void }
    fn arm_gate(&self) -> (Arc<std::sync::Barrier>, Arc<std::sync::Barrier>) {
        let (e, r) = (Arc::new(std::sync::Barrier::new(2)), Arc::new(std::sync::Barrier::new(2)));
        *self.gate.lock().unwrap() = Some(Gate { entered: e.clone(), release: r.clone() });
        (e, r)
    }
}

#[test]
fn refresh_and_pending_summary_do_not_block_concurrent_queue_and_cpu_signals() {
    let table = Arc::new(FenceTable::new());
    let (a, b) = (MockFence::new(1), MockFence::new(2));
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let _cell_a = table.completed_value_address_with(pa, |_, _| {});
    let cell_b = table.completed_value_address_with(pb, |_, _| {});
    assert!(table.note_queue_signal(pa as usize, 10));

    // 1. refresh() must not hold global lock across GetCompletedValue().
    let (entered, release) = a.arm_gate();
    let t1 = Arc::clone(&table);
    let h1 = std::thread::spawn(move || t1.refresh());
    entered.wait();
    b.val.store(4, Ordering::Release);
    assert!(table.note_queue_signal(pb as usize, 4));
    table.note_queue_wait(pb as usize, 4);
    table.note_cpu_signal(pb as usize);
    assert_eq!(unsafe { (*(cell_b as *const AtomicU64)).load(Ordering::Acquire) }, 4);
    release.wait();
    h1.join().unwrap();

    // 2. pending_summary() must not hold global lock across GetCompletedValue().
    let (entered, release) = a.arm_gate();
    let t2 = Arc::clone(&table);
    let h2 = std::thread::spawn(move || t2.pending_summary());
    entered.wait();
    b.val.store(7, Ordering::Release);
    assert!(table.note_queue_signal(pb as usize, 7));
    table.note_queue_wait(pb as usize, 7);
    table.note_cpu_signal(pb as usize);
    assert_eq!(unsafe { (*(cell_b as *const AtomicU64)).load(Ordering::Acquire) }, 7);
    release.wait();
    let summary = h2.join().unwrap();
    assert!(summary.contains("done=0x1/sig=0xa/"), "unexpected summary: {summary}");
}

#[test]
fn pending_summary_keeps_non_cell_fence_live_until_forget_returns() {
    let table = Arc::new(FenceTable::new());
    let fence = MockFence::new(1);
    let p = fence.as_ptr() as usize;
    assert!(!table.note_queue_signal(p, 2), "the fence must not have a cell");
    let (entered, release) = fence.arm_gate();
    let summary_table = Arc::clone(&table);
    let summary = std::thread::spawn(move || summary_table.pending_summary());
    entered.wait();

    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let forget_table = Arc::clone(&table);
    let forget = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        forget_table.forget_fence(p);
        done_tx.send(()).unwrap();
    });
    started_rx.recv().unwrap();
    assert!(matches!(table.summary_lifetime.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
    assert!(matches!(done_rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)), "forget returned during the raw COM query");

    release.wait();
    assert!(summary.join().unwrap().contains("done=0x1/sig=0x2/"));
    forget.join().unwrap();
    done_rx.recv().unwrap();
    drop(fence);
}

#[test]
fn note_cpu_signal_and_refresh_avoid_unrelated_and_non_cell_fences() {
    let table = FenceTable::new();
    let (a, b) = (MockFence::new(3), MockFence::new(5));
    let non_cells: Vec<Box<MockFence>> = (0..64).map(|i| MockFence::new(i)).collect();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let _ = table.completed_value_address_with(pa, |_, _| {});
    let _ = table.completed_value_address_with(pb, |_, _| {});
    for f in &non_cells {
        assert!(!table.note_queue_signal(f.as_ptr() as usize, 10));
        table.note_queue_wait(f.as_ptr() as usize, 10);
    }
    a.calls.store(0, Ordering::Release);
    b.calls.store(0, Ordering::Release);
    table.note_cpu_signal(pb as usize);
    assert_eq!((a.calls.load(Ordering::Acquire), b.calls.load(Ordering::Acquire)), (0, 1));
    assert!(non_cells.iter().all(|f| f.calls.load(Ordering::Acquire) == 0));

    a.calls.store(0, Ordering::Release);
    b.calls.store(0, Ordering::Release);
    table.refresh();
    assert_eq!((a.calls.load(Ordering::Acquire), b.calls.load(Ordering::Acquire)), (1, 1));
    assert!(non_cells.iter().all(|f| f.calls.load(Ordering::Acquire) == 0));

    table.forget_fence(pa as usize);
    a.calls.store(0, Ordering::Release);
    b.calls.store(0, Ordering::Release);
    table.refresh();
    assert_eq!((a.calls.load(Ordering::Acquire), b.calls.load(Ordering::Acquire)), (0, 1));
}

#[test]
fn per_cell_lock_prevents_stale_refresh_overwrite() {
    let table = Arc::new(FenceTable::new());
    let a = MockFence::new(10);
    let pa = a.as_ptr();
    let cell = table.completed_value_address_with(pa, |_, _| {});
    a.calls.store(0, Ordering::Release);

    let (entered, release) = a.arm_gate();
    let t1 = Arc::clone(&table);
    let h1 = std::thread::spawn(move || t1.refresh());
    entered.wait();
    a.val.store(11, Ordering::Release);
    let t2 = Arc::clone(&table);
    let pa_addr = pa as usize;
    let h2 = std::thread::spawn(move || t2.note_cpu_signal(pa_addr));
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert_eq!(a.calls.load(Ordering::Acquire), 1, "note_cpu_signal must serialize behind in-flight refresh_lock");
    release.wait();
    h1.join().unwrap();
    h2.join().unwrap();
    assert_eq!(a.calls.load(Ordering::Acquire), 2);
    assert_eq!(unsafe { (*(cell as *const AtomicU64)).load(Ordering::Acquire) }, 11);
}
