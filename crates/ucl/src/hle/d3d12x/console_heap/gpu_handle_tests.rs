#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// A console heap entry at a fake address far above user-mode space (UMA is reserved below
/// 1 TiB), so no real heap and no 32-bit console handle can fall into it; it is never
/// dereferenced on these paths. Removed by `obj` on drop - never through `unregister`,
/// which would free `shadow` as UMA memory. Other tests only look heaps up by their own
/// obj / address, so this entry is invisible to them.
struct FakeHeap(usize);

impl FakeHeap {
    fn push(obj: usize, shadow: usize, n: u32, pc_gpu: u64, inc: u32, sampler: bool, pages: Vec<u32>) -> Self {
        HEAPS.write().unwrap().push(Heap {
            generation: 0,
            obj,
            shadow,
            n,
            pc_cpu: 0x10_0000,
            pc_gpu,
            inc,
            sampler,
            pages,
            own: Vec::new(), visible: pc_gpu != 0,
            memory: Memory::Uma,
        });
        FakeHeap(obj)
    }
}

impl Drop for FakeHeap {
    fn drop(&mut self) {
        HEAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|h| h.obj != self.0);
    }
}

/// A heap registered in unified memory, unregistered on drop.
struct Registered(usize);

impl Drop for Registered {
    fn drop(&mut self) {
        unregister(self.0);
    }
}

#[test]
fn pc_gpu_handle_of_null_is_none() {
    assert_eq!(pc_gpu_handle(0), None);
}

#[test]
fn pc_gpu_handle_of_a_view_slot_is_its_srv_in_the_heaps_own_shader_visible_heap() {
    const SHADOW: usize = 0x00AB_0022_0000_0000;
    // no pages: the heap is not in the shared heap
    let _h = FakeHeap::push(0x00AB_0022_0000_00A1, SHADOW, 4, 0x5000, 32, false, Vec::new());
    let at = |k: u64| SHADOW as u64 + k * SLOT as u64;
    // 2 PC descriptors per view slot: the SRV at 2k (the UAV at 2k + 1)
    assert_eq!(pc_gpu_handle(at(0)), Some(0x5000));
    assert_eq!(pc_gpu_handle(at(1)), Some(0x5000 + 2 * 32));
    assert_eq!(pc_gpu_handle(at(3)), Some(0x5000 + 6 * 32));
    assert_eq!(pc_gpu_handle(at(1) + 8), Some(0x5000 + 2 * 32), "an address inside a slot is that slot");
    assert_eq!(pc_gpu_handle(at(4)), None, "past the heap's last slot");
}

#[test]
fn pc_gpu_handle_of_a_sampler_slot_is_one_descriptor_per_slot() {
    const SHADOW: usize = 0x00AB_0022_0001_0000;
    let _h = FakeHeap::push(0x00AB_0022_0000_00A2, SHADOW, 2, 0x9000, 16, true, Vec::new());
    let at = |k: u64| SHADOW as u64 + k * SAMPLER_SLOT as u64;
    assert_eq!(pc_gpu_handle(at(0)), Some(0x9000));
    assert_eq!(pc_gpu_handle(at(1)), Some(0x9000 + 16));
    assert_eq!(pc_gpu_handle(at(2)), None, "past the last sampler slot");
}

#[test]
fn pc_gpu_handle_is_none_for_cpu_only_heaps_and_unknown_addresses() {
    const VIEWS: usize = 0x00AB_0022_0002_0000;
    const SAMPLERS: usize = 0x00AB_0022_0003_0000;
    let _v = FakeHeap::push(0x00AB_0022_0000_00A3, VIEWS, 4, 0, 32, false, Vec::new());
    let _s = FakeHeap::push(0x00AB_0022_0000_00A4, SAMPLERS, 4, 0, 16, true, Vec::new());
    assert_eq!(pc_gpu_handle(VIEWS as u64 + SLOT as u64), None, "a CPU-only view heap");
    assert_eq!(pc_gpu_handle(SAMPLERS as u64), None, "a CPU-only sampler heap");
    assert_eq!(pc_gpu_handle(0x00AB_0022_00FF_0000), None, "no console heap there");
}

#[test]
fn pc_gpu_handle_takes_32_bit_console_addresses_relative_to_unified_memory() {
    // same precondition as `tests::slots_copy_and_release`
    let Some(u) = crate::gpu::uma::get() else { return };
    let obj = 0x00AB_0022_0000_00A5;
    assert!(register(obj, 4, 0x1000, 0x5000, 32, false, false, true));
    let _r = Registered(obj);
    let v = start(obj).unwrap();
    let rel = v - u.base() as u64;
    assert!(rel + 4 * SLOT as u64 <= 1 << 32, "view heap must live in window 0");
    let slot2 = 2 * SLOT as u64;
    assert_eq!(pc_gpu_handle(rel + slot2), Some(0x5000 + 4 * 32));
    assert_eq!(pc_gpu_handle(rel + slot2), pc_gpu_handle(v + slot2), "the 32-bit and the full address agree");
}

#[test]
fn pc_gpu_handle_of_a_view_in_the_shared_heap_is_its_place_there() {
    const CHILD: &str = "UCL_TEST_TRINITYXSX_PC_GPU_HANDLE_SHARED_CHILD";
    // GLOBAL is process-wide: it is set only in a child process running this test alone
    // (the env var goes to the child only, as in `tests::window_views_do_not_hold_global_during_device_calls`)
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::console_heap::gpu_handle_tests::pc_gpu_handle_of_a_view_in_the_shared_heap_is_its_place_there",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    #[repr(C)]
    struct Object {
        vt: *const usize,
    }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    let mut vt = [0usize; 4];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut heap = Object { vt: vt.as_ptr() };
    const SHADOW: usize = 0x00AB_0022_0004_0000;
    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap as *mut _ as *mut c_void),
            cpu: 0x1000,
            gpu: 0x2000,
            inc: 32,
            cap: 1024,
            next: 64,
            free: Vec::new(),
            retired: VecDeque::new(),
            nulls: None,
            leases: PublishLeases::default(),
        });
    }
    {
        // the heap also has its own shader-visible PC heap (0x5000): the shared heap wins
        let _h = FakeHeap::push(0x00AB_0022_0000_00A6, SHADOW, 4, 0x5000, 32, false, vec![UNMAPPED]);
        // the page gets its place at the shared heap's cursor (64): slot k's SRV is 64 + 2k
        assert_eq!(pc_gpu_handle(SHADOW as u64), Some(0x2000 + 64 * 32));
        assert_eq!(pc_gpu_handle((SHADOW + 2 * SLOT as usize) as u64), Some(0x2000 + 68 * 32));
    }
    *GLOBAL.lock().unwrap() = None;
}

#[test]
fn global_sweep_active_skips_incremental_drain_while_blocking_drain_still_reclaims() {
    const CHILD: &str = "UCL_TEST_TRINITYXSX_GLOBAL_SWEEP_ACTIVE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::console_heap::gpu_handle_tests::global_sweep_active_skips_incremental_drain_while_blocking_drain_still_reclaims",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use std::ffi::c_void;
    #[repr(C)]
    struct Object {
        vt: *const usize,
    }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    let mut dev_obj = Object { vt: vt.as_ptr() };
    let mut heap_obj = Object { vt: vt.as_ptr() };
    let mut null_obj = Object { vt: vt.as_ptr() };

    let base = 64u32;
    let range = 2 * PAGE_SLOTS;
    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw(&mut dev_obj as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap_obj as *mut _ as *mut c_void),
            cpu: 0x10_0000,
            gpu: 0x20_0000,
            inc: 32,
            cap: base + range,
            next: base + range,
            free: Vec::new(),
            retired: VecDeque::from([RetiredRange {
                first: base,
                count: range,
                marks: Some(Vec::new()),
            }]),
            nulls: Some((ID3D12DescriptorHeap::from_raw(&mut null_obj as *mut _ as *mut c_void), 0x90_0000)),
            leases: PublishLeases::default(),
        });
    }
    GLOBAL_RETIRED.store(true, Release);

    // While `GLOBAL_SWEEP_ACTIVE` is held, non-blocking incremental sweep skips immediately.
    let busy_guard = SweepGuard::try_acquire(&GLOBAL_SWEEP_ACTIVE)
        .expect("GLOBAL_SWEEP_ACTIVE must start idle in isolated child");
    let seq_before = GLOBAL_DRAIN_SEQ.load(Acquire);
    assert!(
        !try_drain_global_retired_incremental(),
        "try_drain_global_retired_incremental must return false immediately while GLOBAL_SWEEP_ACTIVE is held"
    );
    assert!(GLOBAL_RETIRED.load(Acquire), "busy skip must leave GLOBAL_RETIRED set");
    assert_eq!(GLOBAL_DRAIN_SEQ.load(Acquire), seq_before);
    assert_eq!(reserve_global(range), None, "busy skip must not reclaim retired range");

    // Blocking full drain bypasses `GLOBAL_SWEEP_ACTIVE` and still reclaims the ready range.
    let mut nulled_ranges = Vec::new();
    assert!(
        drain_global_retired_with(seq_before, |_, _, _, _, ready| {
            nulled_ranges.extend_from_slice(ready);
        }),
        "blocking drain_global_retired_with must still drain while GLOBAL_SWEEP_ACTIVE is held"
    );
    assert_eq!(nulled_ranges, vec![(base, range)]);
    assert!(!GLOBAL_RETIRED.load(Acquire), "blocking drain must clear GLOBAL_RETIRED once empty");
    assert_ne!(GLOBAL_DRAIN_SEQ.load(Acquire), seq_before);
    assert_eq!(reserve_global(range), Some(base), "reclaimed range must be allocatable");

    drop(busy_guard);
    assert!(!GLOBAL_SWEEP_ACTIVE.load(Acquire), "SweepGuard drop must clear GLOBAL_SWEEP_ACTIVE");
    *GLOBAL.lock().unwrap() = None;
}

#[test]
fn publish_range_drains_retired_descriptors_and_retries_on_page_of_exhaustion() {
    const CHILD: &str = "UCL_TEST_TRINITYXSX_PUBLISH_RANGE_DRAIN_RETRY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::console_heap::gpu_handle_tests::publish_range_drains_retired_descriptors_and_retries_on_page_of_exhaustion",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use std::ffi::c_void;

    static LOCKS_FREE: AtomicBool = AtomicBool::new(true);
    static CALLS: Mutex<Vec<(u32, u64, u64, i32)>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct Object {
        vt: *const usize,
    }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        LOCKS_FREE.fetch_and(
            GLOBAL.try_lock().is_ok() && GLOBAL_SAMPLER.try_lock().is_ok() && HEAPS.try_write().is_ok(),
            Relaxed,
        );
        CALLS.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64, ty.0));
    }

    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[24] = copy_simple as usize;

    let mut dev_obj = Object { vt: vt.as_ptr() };
    let mut view_heap = Object { vt: vt.as_ptr() };
    let mut null_heap = Object { vt: vt.as_ptr() };
    let mut source260 = Object { vt: vt.as_ptr() };
    let view260 = vec![0u8; (260 * SLOT) as usize];

    const SHARED_CPU: u64 = 0x10_0000;
    const NULLS_CPU: u64 = 0x90_0000;
    const SRC_CPU: u64 = 0x50_0000;
    const INC: u32 = 32;
    const PAGE0_BASE: u32 = 64;
    const PAGE1_BASE: u32 = PAGE0_BASE + 2 * PAGE_SLOTS; // 576
    const PAGE1_DESCS: u32 = 8; // 2 * (260 - 256)

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw(&mut dev_obj as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut view_heap as *mut _ as *mut c_void),
            cpu: SHARED_CPU,
            gpu: 0x18_0000,
            inc: INC,
            cap: PAGE1_BASE + PAGE1_DESCS,
            next: PAGE1_BASE + PAGE1_DESCS,
            free: Vec::new(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw(&mut null_heap as *mut _ as *mut c_void), NULLS_CPU)),
            leases: PublishLeases::default(),
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 1,
            obj: &mut source260 as *mut Object as usize,
            shadow: view260.as_ptr() as usize,
            n: 260,
            pc_cpu: SRC_CPU,
            pc_gpu: 0,
            inc: INC,
            sampler: false,
            pages: vec![PAGE0_BASE, UNMAPPED],
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        });

        // Page 0 is already mapped, so `slot(250)` resolves without allocating page 1.
        let v250 = slot(view260.as_ptr() as u64 + (250 * SLOT) as u64).unwrap();
        assert_eq!(v250.index, PAGE0_BASE + 500);
        assert_eq!(v250.shared_srv, SHARED_CPU + (PAGE0_BASE as u64 + 500) * INC as u64);

        // 1. Exhausted `GLOBAL` with a ready retired range: `publish_range` crossing onto unmapped
        //    page 1 must drop `HEAPS`, drain `GLOBAL.retired`, retry `page_of`, and copy both runs.
        {
            let mut g = GLOBAL.lock().unwrap();
            let gs = g.as_mut().unwrap();
            gs.retired.push_back(RetiredRange {
                first: PAGE1_BASE,
                count: PAGE1_DESCS,
                marks: Some(Vec::new()),
            });
            GLOBAL_RETIRED.store(true, Release);
        }
        publish_range(&v250, 10, &CopySources::empty());
        assert_eq!(HEAPS.read().unwrap()[0].pages, vec![PAGE0_BASE, PAGE1_BASE]);
        assert!(!GLOBAL_RETIRED.load(Acquire));
        assert!(LOCKS_FREE.load(Relaxed), "null fill and descriptor copies must run without allocator locks");
        assert_eq!(
            *CALLS.lock().unwrap(),
            vec![
                (PAGE1_DESCS, SHARED_CPU + PAGE1_BASE as u64 * INC as u64, NULLS_CPU, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
                (12, SHARED_CPU + (PAGE0_BASE as u64 + 500) * INC as u64, SRC_CPU + 500 * INC as u64, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
                (PAGE1_DESCS, SHARED_CPU + PAGE1_BASE as u64 * INC as u64, SRC_CPU + 512 * INC as u64, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
            ],
            "publish_range must drain retired range (nulling it first) and then copy both page runs"
        );

        // 2. Concurrent in-flight drain holding `GLOBAL_DRAIN` during `on_nulls`: `publish_range`
        //    must drop `HEAPS`, wait on `drain_global_retired_since`, retry, and publish both runs.
        CALLS.lock().unwrap().clear();
        HEAPS.write().unwrap()[0].pages[1] = UNMAPPED;
        {
            let mut g = GLOBAL.lock().unwrap();
            let gs = g.as_mut().unwrap();
            gs.free.clear();
            gs.retired.push_back(RetiredRange {
                first: PAGE1_BASE,
                count: PAGE1_DESCS,
                marks: Some(Vec::new()),
            });
            GLOBAL_RETIRED.store(true, Release);
        }
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let before_seq = GLOBAL_DRAIN_SEQ.load(Acquire);
        let drainer = std::thread::spawn(move || {
            drain_global_retired_with(before_seq, |_, _, _, _, _| {
                entered_tx.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(80));
            })
        });
        entered_rx.recv().unwrap();
        publish_range(&v250, 10, &CopySources::empty());
        assert!(drainer.join().unwrap());
        assert_eq!(HEAPS.read().unwrap()[0].pages, vec![PAGE0_BASE, PAGE1_BASE]);
        assert!(!GLOBAL_RETIRED.load(Acquire));
        assert!(LOCKS_FREE.load(Relaxed));
        assert_eq!(
            *CALLS.lock().unwrap(),
            vec![
                (12, SHARED_CPU + (PAGE0_BASE as u64 + 500) * INC as u64, SRC_CPU + 500 * INC as u64, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
                (PAGE1_DESCS, SHARED_CPU + PAGE1_BASE as u64 * INC as u64, SRC_CPU + 512 * INC as u64, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
            ],
            "publish_range must wait for in-flight drain and publish both page runs on retry"
        );

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
}
