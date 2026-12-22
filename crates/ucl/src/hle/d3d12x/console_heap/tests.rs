#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// Every T# index the translated shaders accept, and its UAV at `tw0 + 1`, is inside the
/// shared heap this GPU gets: an index past the heap's end hangs NVIDIA GPUs (whose heap is
/// 1 000 000, while the shaders accepted indices up to 2^21 - 2).
#[test]
fn the_shaders_t_sharp_index_bound_fits_the_shared_heap() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    let cap = unsafe { global_cap(&dev.unwrap()) };
    let bound = crate::gpu::dxil::lower_image::VIEW_HEAP_MAX_SRV;
    // accepted: tw0 < bound, so the highest UAV index is bound - 1 + 1 = bound
    assert!(bound < cap, "shaders accept indices up to {bound}, the shared heap holds {cap}");
}

/// The title's memory holds a heap only when committed and all in window 0: where a Series X
/// run's view heap was (0xf2e00000 into window 0), not where a Series S run's was (window 1,
/// 0x1400000 in), nor across the end of window 0, nor outside unified memory.
#[test]
fn title_memory_holds_a_heap_only_in_window_0() {
    use crate::gpu::uma::{Uma, WINDOW};
    let u = Uma::for_runtime_windows(16 << 20, 512 << 20, 16).expect("16-window aperture");
    let b = u.base();
    let view_heap = (1_245_184 * SLOT) as usize; // 0x2600000
    assert!(title_memory_fits(&u, b + 0xf2e0_0000, view_heap, true));
    assert!(!title_memory_fits(&u, b + 0xf2e0_0000, view_heap, false), "not committed");
    assert!(!title_memory_fits(&u, b + WINDOW + 0x140_0000, view_heap, true));
    assert!(!title_memory_fits(&u, b + WINDOW - 0x1_0000, view_heap, true), "into window 1");
    assert!(title_memory_fits(&u, b + WINDOW - view_heap, view_heap, true), "the end of window 0");
    // the coherent window, a view window, plain memory
    for p in [b + 3 * WINDOW, b + 4 * WINDOW, 0xf2e0_0000] {
        assert!(!title_memory_fits(&u, p, 0x1_0000, true), "{p:#x}");
    }
    assert!(!title_memory_fits(&u, b + 0x2001_0000, 0, true));
}

/// Ranges of the shared heap: released ones first (first fit, split), then new ones, and
/// none past its size.
#[test]
fn shared_heap_ranges() {
    let (mut free, mut next) = (Vec::new(), 0u32);
    assert_eq!(take_range(&mut free, &mut next, 100, 40), Some(0));
    assert_eq!(take_range(&mut free, &mut next, 100, 40), Some(40));
    assert_eq!(take_range(&mut free, &mut next, 100, 40), None, "20 left");
    free.push((0, 40));
    assert_eq!(take_range(&mut free, &mut next, 100, 30), Some(0));
    assert_eq!(free, vec![(30, 10)]);
    assert_eq!(take_range(&mut free, &mut next, 100, 20), Some(80));
    assert_eq!(take_range(&mut free, &mut next, 100, 10), Some(30));
    assert!(free.is_empty());
}

/// How full the shared heap is: descriptors below the cursor but the released ones, and the
/// marks (50, 75, 90 %) that use is past.
#[test]
fn shared_heap_use_and_the_marks_it_passes() {
    assert_eq!(in_use(100, &[]), 100);
    assert_eq!(in_use(100, &[(20, 10), (50, 6)]), 84);
    for (used, marks) in [(0, 0), (500, 0), (501, 1), (750, 1), (751, 2), (900, 2), (901, 3), (1000, 3)] {
        assert_eq!(marks_passed(used, 1000), marks, "{used} of 1000");
    }
    assert_eq!(marks_passed(1 << 21, 1 << 21), 3, "no overflow at the largest heap");
}

#[test]
fn exact_view_slot_lease_survives_detach_and_rejects_address_reuse() {
    const CHILD: &str = "UCL_TEST_VIEW_SLOT_LEASE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::exact_view_slot_lease_survives_detach_and_rejects_address_reuse", "--nocapture"])
            .env(CHILD, "1").env("UCL_TEXTURE_BUDGET_EVICT", "1").output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static RELEASE_REENTERED: AtomicBool = AtomicBool::new(false);
    #[repr(C)]
    struct Object { vt: *const usize, refs: AtomicU32 }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *mut Object)).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        RELEASE_REENTERED.fetch_or(HEAP_LIFETIMES.try_lock().is_ok(), Ordering::Relaxed);
        (*(this as *mut Object)).refs.fetch_sub(1, Ordering::Relaxed) - 1
    }
    unsafe extern "system" fn get_device(_this: *mut c_void, _iid: *const windows::core::GUID, _out: *mut *mut c_void) -> windows::core::HRESULT {
        windows::core::HRESULT(0x8000_4002u32 as i32)
    }
    let mut vt = [0usize; 8];
    vt[1] = add_ref as usize;
    vt[2] = release as usize;
    vt[7] = get_device as usize;
    let mut device = Object { vt: vt.as_ptr(), refs: AtomicU32::new(1) };
    let mut global_heap = Object { vt: vt.as_ptr(), refs: AtomicU32::new(1) };
    let mut source_heap = Object { vt: vt.as_ptr(), refs: AtomicU32::new(1) };
    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut device as *mut Object).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut Object).cast()),
            cpu: 0x10_0000, gpu: 0x20_0000, inc: 32, cap: 128, next: 80,
            free: Vec::new(), leases: PublishLeases::default(),
            nulls: None,
            retired: VecDeque::new(),
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 70, obj: &mut source_heap as *mut Object as usize, shadow: 0x5000,
            n: 4, pc_cpu: 0x30_0000, pc_gpu: 0, inc: 32, sampler: false,
            pages: vec![64], own: Vec::new(), visible: true, memory: Memory::Uma,
        });
        let lease = lease_view_slot(70, 2, 0x30_0080, 0x10_0880, 68).expect("exact slot");
        assert_eq!((source_heap.refs.load(Ordering::Relaxed), global_heap.refs.load(Ordering::Relaxed), device.refs.load(Ordering::Relaxed)), (2, 2, 2));
        assert!(lease_view_slot(70, 4, 0x30_0100, 0, 0).is_none(), "slot bound");
        assert!(lease_view_slot(70, 2, 0x30_0080, 0x10_0880, 69).is_none(), "shared index");

        let lifetime = lock_lifetime();
        let Taken(old) = take_after_release(&mut source_heap as *mut Object as usize, Some(70), lifetime.as_ref()).unwrap();
        drop(lifetime);
        HEAPS.write().unwrap().push(Heap { generation: 71, pc_cpu: 0x40_0000, pages: vec![80], ..old });
        assert!(lease_view_slot(70, 2, 0x30_0080, 0x10_0880, 68).is_none(), "old generation at reused object address");
        let lifetime = lock_lifetime();
        assert!(take_after_release(&mut source_heap as *mut Object as usize, Some(70), lifetime.as_ref()).is_none());
        drop(lifetime);
        assert!(HEAPS.read().unwrap().iter().any(|heap| heap.generation == 71), "late cleanup must keep the replacement");
        assert_eq!((lease.pc_srv, lease.shared_srv, lease.index), (0x30_0080, 0x10_0880, 68));
        drop(lease);
        assert_eq!((source_heap.refs.load(Ordering::Relaxed), global_heap.refs.load(Ordering::Relaxed), device.refs.load(Ordering::Relaxed)), (1, 1, 1));
        HEAPS.write().unwrap().clear();
        HEAPS.write().unwrap().push(Heap {
            generation: 72, obj: &mut source_heap as *mut Object as usize, shadow: 0x6000,
            n: 1, pc_cpu: 0x50_0000, pc_gpu: 0, inc: 32, sampler: false,
            pages: Vec::new(), own: Vec::new(), visible: true, memory: Memory::Uma,
        });
        RELEASE_REENTERED.store(false, Ordering::Relaxed);
        assert!(lease_view_slot(72, 0, 0x50_0000, 0, 0).is_none(), "GetDevice fails");
        assert!(RELEASE_REENTERED.load(Ordering::Relaxed), "failed lease must drop its owner outside the lifetime gate");
        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
}

#[test]
fn a_freed_range_at_the_cursor_continues_into_the_never_used_tail() {
    // the false-full shape: four freed slots end at the cursor and four more were never
    // used; a request for eight is contiguous across the cursor, not exhaustion
    let (mut free, mut next) = (vec![(8u32, 4u32)], 12u32);
    assert_eq!(take_range(&mut free, &mut next, 16, 8), Some(8), "freed range plus tail is one run");
    assert_eq!(next, 16);
    assert!(free.is_empty());
}

#[test]
fn released_ranges_touching_one_another_merge_into_one() {
    let mut free = vec![(0u32, 4), (16, 4)];
    merge_release(&mut free, 4, 8);
    assert_eq!(free, vec![(0, 12), (16, 4)]);
    merge_release(&mut free, 12, 4);
    assert_eq!(free, vec![(0, 20)], "the merge chains across the whole run");
    merge_release(&mut free, 30, 2);
    assert_eq!(free, vec![(0, 20), (30, 2)]);
}

#[test]
fn window_views_do_not_hold_global_during_device_calls() {
    const CHILD: &str = "UCL_TEST_WINDOW_VIEWS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::window_views_do_not_hold_global_during_device_calls", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static UNLOCKED: AtomicBool = AtomicBool::new(true);
    static CALLS: AtomicU32 = AtomicU32::new(0);
    // slot k (bit k) got a null resource
    static NULLS: AtomicU32 = AtomicU32::new(0);
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn create_uav(_this: *mut c_void, resource: *mut c_void, _counter: *mut c_void, _desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        // The adopted device hook can re-enter descriptor bookkeeping.
        UNLOCKED.fetch_and(GLOBAL.try_lock().is_ok(), Ordering::Relaxed);
        CALLS.fetch_add(1, Ordering::Relaxed);
        if resource.is_null() {
            let k = (at.ptr - 0x1000) / 32 - crate::gpu::recomp::MEM_HEAP_BASE as usize;
            NULLS.fetch_or(1 << k, Ordering::Relaxed);
        }
    }
    let mut vt = [0usize; 20];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[19] = create_uav as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut heap = Object { vt: vt.as_ptr() };
    let mut resource = Object { vt: vt.as_ptr() };
    unsafe {
        let dev = ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void);
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: dev.clone(),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap as *mut _ as *mut c_void),
            cpu: 0x1000, gpu: 0x2000, inc: 32, cap: 1024,
            next: crate::gpu::recomp::MEM_HEAP_BASE + crate::gpu::uma::MAX_HEAP_WINDOWS as u32, free: Vec::new(), retired: VecDeque::new(), nulls: None, leases: PublishLeases::default(),
        });
        let window = (&mut resource as *mut _ as usize, 0x10000);
        // the root-UAV slots past the windows there are: null views, not window 0 again
        assert!(set_window_views(&dev, &[window]));
        assert_eq!(CALLS.swap(0, Ordering::Relaxed), crate::gpu::uma::MAX_WINDOWS as u32);
        assert_eq!(NULLS.swap(0, Ordering::Relaxed), 0b1110);
        let mut windows = [window; crate::gpu::uma::MAX_HEAP_WINDOWS];
        assert!(set_window_views(&dev, &windows));
        assert_eq!(CALLS.swap(0, Ordering::Relaxed), windows.len() as u32);
        assert_eq!(NULLS.swap(0, Ordering::Relaxed), 0);
        // A window without memory `(0, 0)` (16 windows: the ones after the views) gets a null
        // view; an active window that failed to open `(0, bytes > 0)` is rejected.
        windows[7] = (0, 0);
        windows[15] = (0, 0);
        assert!(set_window_views(&dev, &windows));
        assert_eq!(CALLS.swap(0, Ordering::Relaxed), windows.len() as u32);
        assert_eq!(NULLS.swap(0, Ordering::Relaxed), 1 << 7 | 1 << 15);
        windows[7] = (0, 0x10000);
        assert!(!set_window_views(&dev, &windows));
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        // Updating a single materialized window slot writes only that descriptor without holding GLOBAL.
        assert!(set_window_view(7, window.0, window.1));
        assert_eq!(CALLS.swap(0, Ordering::Relaxed), 1);
        assert_eq!(NULLS.load(Ordering::Relaxed), 0);
        assert!(!set_window_view(crate::gpu::uma::MAX_HEAP_WINDOWS, window.0, window.1));
        assert!(!set_window_view(7, 0, window.1));
        assert!(!set_window_view(7, window.0, 0));
        assert!(UNLOCKED.load(Ordering::Relaxed), "device callback ran while GLOBAL was locked");
        *GLOBAL.lock().unwrap() = None;
    }
}

/// A T# of zeros (an empty slot) names descriptors 0 (SRV) and 1 (UAV): those must be
/// null views, never a memory window's raw buffer UAV (a texture read of that hangs the GPU).
#[test]
fn zero_tsharp_does_not_reach_window_views() {
    use std::ffi::c_void;
    use std::sync::Mutex as M;
    static SEEN: M<Vec<(bool, usize, usize)>> = M::new(Vec::new());
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn srv(_this: *mut c_void, r: *mut c_void, _d: *const D3D12_SHADER_RESOURCE_VIEW_DESC, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        SEEN.lock().unwrap().push((false, r as usize, at.ptr));
    }
    unsafe extern "system" fn uav(_this: *mut c_void, r: *mut c_void, _c: *mut c_void, _d: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        SEEN.lock().unwrap().push((true, r as usize, at.ptr));
    }
    let base = crate::gpu::recomp::MEM_HEAP_BASE;
    assert!(base >= 2, "window views overlap the SRV / UAV pair of a zero T#");
    assert_eq!(base % 2, 0, "window views must not split a console slot's SRV / UAV pair");
    let mut vt = [0usize; 20];
    vt[18] = srv as usize;
    vt[19] = uav as usize;
    let mut device = Object { vt: vt.as_ptr() };
    unsafe {
        let dev = std::mem::ManuallyDrop::new(ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void));
        null_views(&dev, 0x1000, 32);
    }
    let seen = SEEN.lock().unwrap().clone();
    assert_eq!(seen.len(), base as usize);
    for (k, &(is_uav, r, at)) in seen.iter().enumerate() {
        assert_eq!((is_uav, r, at), (k % 2 == 1, 0, 0x1000 + 32 * k), "descriptor {k}");
    }
}

/// A shader-visible sampler heap has a PC sampler at every index a translated shader forms
/// (S# word 3 & 0x7FF), whatever the title asked for (a retail title: 128); a CPU-only one
/// as many as its slots. D3D12 makes a shader-visible sampler heap of that size.
#[test]
fn every_sampler_index_a_shader_forms_is_in_the_pc_heap() {
    for n in [1, 16, 128, 1024, 2047, 2048] {
        assert_eq!(pc_samplers(n, true), 2048, "{n} slots");
        assert!(u32::MAX & 0x7FF < pc_samplers(n, true), "{n} slots: the highest index a shader forms");
        assert_eq!(pc_samplers(n, false), n * 2, "{n} slots, CPU/mirror (std + cmp halves)");
        assert_eq!(sampler_cmp_stride(n, true), GLOBAL_SAMPLER_HALF, "{n} slots, unhosted visible stride");
        assert_eq!(sampler_cmp_stride(n, false), n, "{n} slots, CPU/mirror stride");
    }
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let dev = unsafe {
        let mut dev: Option<ID3D12Device> = None;
        match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
            Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_ok() => dev.unwrap(),
            _ => return crate::gpu::recomp::runner::skip_test("no WARP device"),
        }
    };
    let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, NumDescriptors: pc_samplers(128, true), Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
    let made = unsafe { dev.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&d) };
    assert!(made.is_ok(), "a shader-visible sampler heap of {}: {made:?}", d.NumDescriptors);
}

#[test]
fn unhosted_visible_sampler_heap_over_1024_never_overlaps_or_goes_oob() {
    // Pure range & zero-split invariants across small, boundary, partial-overlap, and full 2048 sizes.
    assert_eq!(sampler_cmp_range(128, true), (0, 128));
    assert_eq!(sampler_zero_split(128, true), 1024);
    assert_eq!(sampler_cmp_range(1024, true), (0, 1024));
    assert_eq!(sampler_zero_split(1024, true), 1024);
    assert_eq!(sampler_cmp_range(1536, true), (512, 1024));
    assert_eq!(sampler_zero_split(1536, true), 1536);
    assert_eq!(sampler_cmp_range(2048, true), (1024, 1024));
    assert_eq!(sampler_zero_split(2048, true), 2048);
    assert_eq!(sampler_cmp_range(1536, false), (0, 1536));
    assert_eq!(sampler_zero_split(1536, false), 1536);

    // Verify `own_cmp_cpu` and `sampler_cmp_copy_span` on synthetic unhosted visible heaps with n = 1536 & 2048:
    // every returned `pc_uav` MUST be strictly >= `pc_cpu + n * inc` (never clobbering any live
    // standard slot `[0..n)`) and strictly `< pc_cpu + pc_n * inc` (never out of bounds).
    let inc = 32u32;
    let pc_cpu = 0x100_0000u64;
    for n in [128u32, 1024, 1536, 2048] {
        let pc_n = pc_samplers(n, true);
        let h = Heap {
            generation: 7000 + n as u64,
            obj: 0xDEAD_0000 + n as usize,
            shadow: 0x200_0000,
            n,
            pc_cpu,
            pc_gpu: 0x300_0000, // unhosted shader-visible
            inc,
            sampler: true,
            pages: Vec::new(),
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        };
        let std_end = pc_cpu + n as u64 * inc as u64;
        let heap_end = pc_cpu + pc_n as u64 * inc as u64;
        for k in 0..n {
            let std_h = h.own_cpu(k);
            let cmp_h = h.own_cmp_cpu(k);
            assert!(std_h >= pc_cpu && std_h < std_end, "n={n} k={k}: std handle out of range");
            if cmp_h != 0 {
                assert!(
                    cmp_h >= std_end,
                    "n={n} k={k}: comparison mirror {cmp_h:#x} overlaps live standard range [{pc_cpu:#x}, {std_end:#x})"
                );
                assert!(
                    cmp_h < heap_end,
                    "n={n} k={k}: comparison mirror {cmp_h:#x} exceeds PC heap end {heap_end:#x}"
                );
                assert_eq!(cmp_h, std_h + GLOBAL_SAMPLER_HALF as u64 * inc as u64);
            }
        }
        // For n=2048, zero comparison mirror handles may be emitted.
        if n == 2048 {
            assert!((0..n).all(|k| h.own_cmp_cpu(k) == 0));
        }
        // For n=1536, only k in 512..1024 mirror into [1536..2048).
        if n == 1536 {
            for k in 0..512 {
                assert_eq!(h.own_cmp_cpu(k), 0, "n=1536 k={k} would overwrite standard slot {}", k + 1024);
            }
            for k in 512..1024 {
                assert_eq!(h.own_cmp_cpu(k), pc_cpu + (k + 1024) as u64 * inc as u64);
            }
            for k in 1024..1536 {
                assert_eq!(h.own_cmp_cpu(k), 0, "n=1536 k={k} would write out of bounds {}", k + 1024);
            }
        }
    }

    // Verify `sampler_cmp_copy_span` clips a range copy from CPU-only (n=1536) into unhosted
    // visible (n=1536) strictly to sub-offsets 512..1024 (mirroring into [1536..2048)).
    let gen_src = 9101u64;
    let gen_dst = 9102u64;
    {
        let mut heaps = HEAPS.write().unwrap();
        heaps.push(Heap {
            generation: gen_src,
            obj: 0xBEEF_1,
            shadow: 0x400_0000,
            n: 1536,
            pc_cpu: 0x500_0000,
            pc_gpu: 0,
            inc,
            sampler: true,
            pages: Vec::new(),
            own: Vec::new(),
            visible: false,
            memory: Memory::Uma,
        });
        heaps.push(Heap {
            generation: gen_dst,
            obj: 0xBEEF_2,
            shadow: 0x600_0000,
            n: 1536,
            pc_cpu: 0x700_0000,
            pc_gpu: 0x800_0000,
            inc,
            sampler: true,
            pages: Vec::new(),
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        });
    }
    let s0 = Slot {
        generation: gen_src,
        at: 0x400_0000,
        index: 0,
        pc_srv: 0x500_0000,
        pc_uav: 0x500_0000 + 1536 * inc as u64,
        pc_gpu_uav: 0,
        sampler: true,
        shared_srv: 0,
        k: 0,
        remaining: 1536,
    };
    let d0 = Slot {
        generation: gen_dst,
        at: 0x600_0000,
        index: 0,
        pc_srv: 0x700_0000,
        pc_uav: 0,
        pc_gpu_uav: 0,
        sampler: true,
        shared_srv: 0,
        k: 0,
        remaining: 1536,
    };
    let span = sampler_cmp_copy_span(&d0, &s0, 1536);
    assert_eq!(
        span,
        Some((
            512,
            0x700_0000 + (512 + 1024) as u64 * inc as u64,
            0x500_0000 + (512 + 1536) as u64 * inc as u64,
        )),
        "copy into n=1536 unhosted visible heap must only copy non-overlapping in-bounds mirrors [512..1024)"
    );
    // Cleanup synthetic entries.
    HEAPS.write().unwrap().retain(|h| h.generation != gen_src && h.generation != gen_dst);
}

#[test]
fn comparison_sampler_desc_forces_comparison_reduction_and_validates_func() {
    let cases = [
        (D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT),
        (D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR),
        (D3D12_FILTER_ANISOTROPIC, D3D12_FILTER_COMPARISON_ANISOTROPIC),
        (D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR),
        (D3D12_FILTER_MAXIMUM_ANISOTROPIC, D3D12_FILTER_COMPARISON_ANISOTROPIC),
        (D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT, D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT),
    ];
    for (src_filter, want_filter) in cases {
        let src = D3D12_SAMPLER_DESC {
            Filter: src_filter,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            MipLODBias: -0.5,
            MaxAnisotropy: 8,
            ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            BorderColor: [1.0, 1.0, 1.0, 1.0],
            MinLOD: 1.0,
            MaxLOD: 9.0,
        };
        let cmp = comparison_sampler_desc(&src);
        assert_eq!(cmp.Filter, want_filter, "filter {src_filter:?}");
        assert_eq!((cmp.AddressU, cmp.AddressV, cmp.AddressW), (src.AddressU, src.AddressV, src.AddressW));
        assert_eq!(cmp.MipLODBias, src.MipLODBias);
        assert_eq!(cmp.MaxAnisotropy, src.MaxAnisotropy);
        assert_eq!(cmp.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
        assert_eq!(cmp.BorderColor, src.BorderColor);
        assert_eq!((cmp.MinLOD, cmp.MaxLOD), (src.MinLOD, src.MaxLOD));
    }
    // Invalid ComparisonFunc (0 or > 8) falls back to NEVER (1).
    for bad in [0, 9, -1] {
        let src = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            ComparisonFunc: D3D12_COMPARISON_FUNC(bad),
            ..Default::default()
        };
        assert_eq!(comparison_sampler_desc(&src).ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER, "bad func {bad}");
    }
}

/// Every descriptor of a range that is not handed out gets a null view, an SRV at even and a
/// UAV at odd indices (a range starting at an odd one too), a block at a time.
#[test]
fn free_ranges_of_the_shared_heap_get_null_views() {
    use std::ffi::c_void;
    use std::sync::Mutex as M;
    static COPIES: M<Vec<(u32, usize, usize)>> = M::new(Vec::new());
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn copy(_this: *mut c_void, n: u32, dst: D3D12_CPU_DESCRIPTOR_HANDLE, src: D3D12_CPU_DESCRIPTOR_HANDLE, ty: D3D12_DESCRIPTOR_HEAP_TYPE) {
        assert_eq!(ty, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        COPIES.lock().unwrap().push((n, dst.ptr, src.ptr));
    }
    let mut vt = [0usize; 25];
    vt[24] = copy as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let (heap, nulls, inc) = (0x10_0000u64, 0x90_0000u64, 32u32);
    for (from, to) in [(16u32, 3 * NULL_BLOCK + 5), (7, 9), (2 * NULL_BLOCK - 1, 2 * NULL_BLOCK + 1)] {
        COPIES.lock().unwrap().clear();
        unsafe {
            let dev = std::mem::ManuallyDrop::new(ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void));
            fill_nulls(&dev, heap, inc, from, to, nulls);
        }
        let mut at = from;
        for &(n, dst, src) in COPIES.lock().unwrap().iter() {
            assert_eq!(dst as u64, heap + at as u64 * inc as u64, "{from}..{to}: contiguous");
            let k = (src as u64 - nulls) / inc as u64;
            assert_eq!(k % 2, at as u64 % 2, "{from}..{to}: an SRV over an SRV, a UAV over a UAV");
            assert!(k + n as u64 <= NULL_BLOCK as u64, "{from}..{to}: within the null block");
            at += n;
        }
        assert_eq!(at, to, "{from}..{to}: all of it");
    }
}

/// What each index of the shared heap names: a destroyed resource's views (also copies of
/// them) are claimed for null views, an index overwritten since by another resource's view
/// is not, and a resource that never had a view costs one lookup and claims nothing.
#[test]
fn a_destroyed_resources_views_are_claimed_and_no_other() {
    let (a, b, c) = (0xA000usize, 0xB000usize, 0xC000usize);
    let n = Names::new(64);
    n.note(4, a); // SRV of slot 2
    n.note(5, a); // its UAV
    n.note(8, a);
    n.note(8, b); // overwritten by a view of b
    // a copy of slot 2 to slot 6 (`names_of` of the source, then `publish_range`)
    let (srv, uav) = (n.name(4), n.name(5));
    n.note(12, srv);
    n.note(13, uav);
    n.note(20, a);
    n.clear(20, 22); // a released range: null views there already
    assert!(n.candidates(c).is_none(), "a resource without views");
    let mut claimed: Vec<u32> = n.candidates(a).unwrap().into_iter().filter(|&i| n.claim(i, a)).collect();
    claimed.sort_unstable();
    assert_eq!(claimed, vec![4, 5, 12, 13], "a's views and their copies; not 8 (b's now), not 20 (nulled)");
    assert_eq!((n.name(4), n.name(8), n.name(12)), (GONE, b, GONE));
    assert!(n.candidates(a).is_none(), "forgotten");
    // b goes: its one view
    let claimed: Vec<u32> = n.candidates(b).unwrap().into_iter().filter(|&i| n.claim(i, b)).collect();
    assert_eq!(claimed, vec![8]);
}

/// A resource whose views are made again and again into the same few slots keeps a list of
/// those slots, not one entry for each view.
#[test]
fn views_made_again_do_not_grow_a_resources_list() {
    let (a, b) = (0xA000usize, 0xB000usize);
    let n = Names::new(64);
    for k in 0..10_000u32 {
        n.note(k % 4, a);
        n.note(k % 4, b);
    }
    n.note(1, a);
    let v = n.candidates(a).unwrap();
    assert!(v.len() < 128, "{} entries", v.len());
    assert_eq!(v.iter().filter(|&&i| n.claim(i, a)).count(), 1, "only slot 1 is a's now");
    assert!(n.candidates(b).unwrap().len() < 128);
}

#[test]
fn slots_copy_and_release() {
    let Some(u) = crate::gpu::uma::get() else { return };
    let rel = |p: u64| (p as usize - u.base()) as u32;
    // views: 4 slots over a PC heap at 0x1000 (increment 32, GPU 0x5000); samplers: 2 at 0x9000
    assert!(register(0xA1, 4, 0x1000, 0x5000, 32, false, false, true));
    assert!(register(0xA2, 2, 0x9000, 0, 16, true, false, true));
    let (v, sm) = (start(0xA1).unwrap(), start(0xA2).unwrap());
    assert_eq!(u.window_of(v as usize), Some(0), "view heap must live in window 0 (32-bit table addressing)");
    assert_eq!(u.window_of(sm as usize), Some(0), "sampler heap must live in window 0");
    assert!(u.is_sparse(v as usize) && u.is_sparse(sm as usize), "descriptor heaps backed by sparse VRAM");
    let s1 = slot(v + 32).unwrap();
    assert_eq!((s1.index, s1.pc_srv, s1.pc_uav, s1.pc_gpu_uav), (2, 0x1040, 0x1060, 0x5060));
    // a 2D T# from slot 1 to slot 3: word 0 = the destination's SRV index
    write(&s1, &[2, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0]);
    let s3 = slot(v + 96).unwrap();
    copy_words(&s1, &s3);
    assert_eq!(words_at(rel(v + 96)).unwrap()[..4], [6, 0x0470_0000, 0, 9 << 28]);
    // a buffer V# keeps its address
    write(&s1, &[0x1234, 0, 64, 0x3101_6FAC, 0, 0, 0, 0]);
    copy_words(&s1, &s3);
    assert_eq!(words_at(rel(v + 96)).unwrap()[0], 0x1234);
    // a raytracing BVH SRSRC keeps its base address and box-sort flag verbatim
    let bvh = crate::gpu::desc::bvh_words(0x12_3456_7800, true);
    write(&s1, &[bvh[0], bvh[1], bvh[2], bvh[3], 0, 0, 0, 0]);
    copy_words(&s1, &s3);
    assert_eq!(words_at(rel(v + 96)).unwrap()[..4], bvh);
    // samplers: 16-byte slots, S# word 3 [11:0] = sampler index
    let (q0, q1) = (slot(sm).unwrap(), slot(sm + 16).unwrap());
    assert!(q1.sampler && q1.index == 1 && q1.pc_srv == 0x9010);
    write(&q0, &[1, 2, 3, 0xABC0_0000]);
    copy_words(&q0, &q1);
    assert_eq!(words_at(rel(sm + 16)).unwrap()[..4], [1, 2, 3, 0xABC0_0001]);
    assert!(slot(sm + 32).is_none(), "past the last sampler slot");
    unregister(0xA1);
    unregister(0xA2);
    assert!(start(0xA1).is_none() && slot(v).is_none() && slot(sm).is_none());
}

/// The shared heap full: the slots of a page that finds no place there name the null views
/// at 0 / 1, never 2k (in the shared heap, the only view heap lists bind, that is another
/// heap's view, a memory window's raw UAV for k from 2 to 9, or past its end); a T# copied
/// there too. A page placed before keeps its place, and one placed once room is free again
/// gets its own. Every page that found no room is counted.
#[test]
fn a_slot_whose_page_finds_no_room_names_the_null_views() {
    const CHILD: &str = "UCL_TEST_SHARED_HEAP_FULL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::a_slot_whose_page_finds_no_room_names_the_null_views", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    use std::ffi::c_void;
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn noop_srv(
        _this: *mut c_void,
        _res: *mut c_void,
        _desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        _at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {}
    unsafe extern "system" fn noop_uav(
        _this: *mut c_void,
        _res: *mut c_void,
        _counter: *mut c_void,
        _desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        _at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {}
    let mut vt = [0usize; 20];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[18] = noop_srv as usize;
    vt[19] = noop_uav as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut heap = Object { vt: vt.as_ptr() };
    // room for one page of 256 slots past the null views and the memory windows
    let base = crate::gpu::recomp::MEM_HEAP_BASE + crate::gpu::uma::MAX_HEAP_WINDOWS as u32;
    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap as *mut _ as *mut c_void),
            cpu: 0x10_0000, gpu: 0x20_0000, inc: 32, cap: base + 2 * PAGE_SLOTS,
            next: base, free: Vec::new(), retired: VecDeque::new(), nulls: None,
            leases: PublishLeases::default(),
        });
    }
    let rel = |p: u64| (p as usize - u.base()) as u32;
    assert!(register(0xC1, 2 * PAGE_SLOTS, 0x30_0000, 0, 32, false, true, true));
    assert!(register(0xC2, 16, 0x40_0000, 0, 32, false, true, true));
    let (a, b) = (start(0xC1).unwrap(), start(0xC2).unwrap());
    let placed = slot(a + 2 * SLOT as u64).unwrap();
    assert_eq!(placed.index, base + 4, "page 0 of the first heap takes the room there is");
    assert_ne!(placed.shared_srv, 0);
    let k = PAGE_SLOTS + 2;
    let s = slot(a + (k * SLOT) as u64).unwrap();
    assert_eq!((s.index, s.shared_srv, s.pc_gpu_uav), (0, 0, 0), "slot {k} of the first heap: its page found no room");
    assert_eq!(s.pc_srv, 0x30_0000 + (2 * k * 32) as u64, "views are still made in the title's heap");
    for k in 0..16 {
        let s = slot(b + (k * SLOT) as u64).unwrap();
        assert_eq!((s.index, s.shared_srv), (0, 0), "slot {k} of the second heap: no room for its page");
    }
    assert_eq!(NO_ROOM.load(Relaxed), 17, "every page that found no room, each time");
    assert_eq!((PAGES_PLACED.load(Relaxed), FILL_SAID.load(Relaxed)), (1, FILL_MARKS.len()), "one page placed; the heap is past every mark");
    // a 2D T# copied into a slot without a place names the null views
    write(&placed, &[base + 4, 0x0470_0000, 0, 9 << 28, 0, 0, 0, 0]);
    copy_words(&placed, &s);
    assert_eq!(words_at(rel(a + (k * SLOT) as u64)).unwrap()[..4], [0, 0x0470_0000, 0, 9 << 28]);
    assert_eq!(slot(a + 2 * SLOT as u64).unwrap().index, base + 4, "a placed page keeps its place");
    // the first heap goes: the second heap's page gets the room it left
    unregister(0xC1);
    let s = slot(b + 2 * SLOT as u64).unwrap();
    assert_eq!(s.index, base + 4);
    assert_ne!(s.shared_srv, 0);
    assert_eq!(PAGES_PLACED.load(Relaxed), 1, "the first heap's page went with it");
    unregister(0xC2);
    assert_eq!(PAGES_PLACED.load(Relaxed), 0);
    *GLOBAL.lock().unwrap() = None;
}

/// Game A's view heaps: eight of 73 727 slots, 147 454 PC descriptors each – more in all
/// than an NVIDIA shared heap holds (1 000 000). Each gets a place there for the pages it
/// uses; before, the seventh and eighth got none and their views were lost (flicker).
#[test]
fn large_heaps_get_shared_pages_as_used() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    if crate::gpu::uma::get().is_none() {
        return;
    }
    let dev = unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        dev.expect("D3D12 device")
    };
    assert!(unsafe { shared_heap(&dev) });
    const N: u32 = 73_727;
    let objs: Vec<usize> = (0..8).map(|i| 0xB000 + i).collect();
    for &o in &objs {
        assert!(register(o, N, 0x10_0000, 0, 32, false, true, true));
        assert!(in_global(o));
    }
    let mut seen = Vec::new();
    for &o in &objs {
        let v = start(o).unwrap();
        // slot 0, the last of page 0, the first of page 1 and the heap's last slot
        let s: Vec<Slot> = [0, PAGE_SLOTS - 1, PAGE_SLOTS, N - 1].iter().map(|&k| slot(v + (k * SLOT) as u64).unwrap()).collect();
        assert!(s.iter().all(|x| x.shared_srv != 0), "heap {o:#x}: a slot without a place in the shared heap");
        assert_eq!(s[1].index, s[0].index + 2 * (PAGE_SLOTS - 1), "a page is contiguous");
        assert_eq!(s[0].pc_srv, 0x10_0000, "views are still made in the title's heap");
        assert_eq!(s[3].pc_srv, 0x10_0000 + (2 * (N - 1) * 32) as u64);
        for x in &s {
            assert!(!seen.contains(&x.index), "two slots share the PC index {}", x.index);
            seen.push(x.index);
        }
        // the same slot again: the same place
        assert_eq!(slot(v).unwrap().index, s[0].index);
    }
    for &o in &objs {
        unregister(o);
    }
    // a heap smaller than a page takes 2 descriptors per slot, as it did when a heap's
    // whole range was reserved (a title with many small heaps must not fill the shared heap)
    assert_eq!((page_descriptors(4, 0), page_descriptors(N, 0), page_descriptors(N, N / PAGE_SLOTS)), (8, 2 * PAGE_SLOTS, 2 * (N % PAGE_SLOTS)));
    assert!(register(0xB100, 4, 0x10_0000, 0, 32, false, true, true) && register(0xB101, 4, 0x20_0000, 0, 32, false, true, true));
    let (a, b) = (slot(start(0xB100).unwrap()).unwrap(), slot(start(0xB101).unwrap()).unwrap());
    assert!(a.shared_srv != 0 && b.shared_srv != 0);
    assert_eq!(a.index.abs_diff(b.index), 8, "two heaps of 4 slots lie 8 descriptors apart");
    unregister(0xB100);
    unregister(0xB101);
}

#[test]
fn shared_sampler_pages_preserve_zero_slot_and_clamp_tails() {
    assert_eq!(sampler_page_descriptors(8, 0), 8);
    assert_eq!(sampler_page_descriptors(SAMPLER_PAGE_SLOTS, 0), SAMPLER_PAGE_SLOTS);
    assert_eq!(sampler_page_descriptors(SAMPLER_PAGE_SLOTS + 5, 0), SAMPLER_PAGE_SLOTS);
    assert_eq!(sampler_page_descriptors(SAMPLER_PAGE_SLOTS + 5, 1), 5);
    // Simulate GLOBAL_SAMPLER reserving slot 0 for the immutable zero sampler.
    let (mut free, mut next) = (Vec::new(), 1u32);
    let a = take_range(&mut free, &mut next, GLOBAL_SAMPLER_MAX, sampler_page_descriptors(64, 0)).unwrap();
    let b = take_range(&mut free, &mut next, GLOBAL_SAMPLER_MAX, sampler_page_descriptors(64, 1)).unwrap();
    assert_eq!(a, 1);
    assert_eq!(b, 1 + SAMPLER_PAGE_SLOTS);
    assert!(b + SAMPLER_PAGE_SLOTS <= GLOBAL_SAMPLER_MAX);
    // Exhaustion fallback: hosted sampler heaps map overflowed slots to reserved slot 0; unhosted keep local k.
    assert_eq!(sampler_unmapped_index(true, 42), 0);
    assert_eq!(sampler_unmapped_index(false, 42), 42);
}

#[test]
fn release_global_sampler_merges_adjacent_ranges_and_ignores_zero_count() {
    const CHILD: &str = "UCL_TEST_RELEASE_GLOBAL_SAMPLER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::release_global_sampler_merges_adjacent_ranges_and_ignores_zero_count", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn noop_srv(
        _this: *mut c_void,
        _res: *mut c_void,
        _desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        _at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {}
    unsafe extern "system" fn noop_uav(
        _this: *mut c_void,
        _res: *mut c_void,
        _counter: *mut c_void,
        _desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        _at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {}
    let mut vt = [0usize; 20];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[18] = noop_srv as usize;
    vt[19] = noop_uav as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut heap = Object { vt: vt.as_ptr() };
    unsafe {
        *GLOBAL_SAMPLER.lock().unwrap() = Some(GlobalSampler {
            dev: ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap as *mut _ as *mut c_void),
            cpu: 0x1000, inc: 32, cap: 17, next: 1, free: Vec::new(), retired: VecDeque::new(), leases: PublishLeases::default(),
        });
        assert_eq!(reserve_global_sampler(4), Some(1));
        assert_eq!(reserve_global_sampler(4), Some(5));
        assert_eq!(reserve_global_sampler(4), Some(9));
        assert_eq!(reserve_global_sampler(4), Some(13));
        assert_eq!(reserve_global_sampler(1), None);
        // Adjacent out-of-order releases coalesce and zero-count releases are ignored.
        release_global_sampler(5, 4);
        release_global_sampler(1, 4);
        release_global_sampler(1, 0);
        assert_eq!(GLOBAL_SAMPLER.lock().unwrap().as_ref().unwrap().free, vec![(1, 8)]);
        assert_eq!(reserve_global_sampler(8), Some(1));
        // Coalesced range ending at cursor straddles cleanly into the never-used tail.
        {
            let mut g = GLOBAL_SAMPLER.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.next = 13;
            s.free.clear();
        }
        release_global_sampler(9, 2);
        release_global_sampler(11, 2);
        assert_eq!(reserve_global_sampler(8), Some(9));
        let g = GLOBAL_SAMPLER.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.next, 17);
        assert!(s.free.is_empty());
        drop(g);
        *GLOBAL_SAMPLER.lock().unwrap() = None;
    }
}

#[test]
fn in_global_excludes_shared_sampler_heaps() {
    const CHILD: &str = "UCL_TEST_IN_GLOBAL_SAMPLER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::in_global_excludes_shared_sampler_heaps", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn noop_srv(
        _this: *mut c_void,
        _res: *mut c_void,
        _desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        _at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {}
    unsafe extern "system" fn noop_uav(
        _this: *mut c_void,
        _res: *mut c_void,
        _counter: *mut c_void,
        _desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        _at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {}
    let mut vt = [0usize; 20];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[18] = noop_srv as usize;
    vt[19] = noop_uav as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut view_heap = Object { vt: vt.as_ptr() };
    let mut sampler_heap = Object { vt: vt.as_ptr() };
    unsafe {
        let dev = ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void);
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: dev.clone(),
            heap: ID3D12DescriptorHeap::from_raw(&mut view_heap as *mut _ as *mut c_void),
            cpu: 0x1000, gpu: 0x2000, inc: 32, cap: 1024, next: 64, free: Vec::new(), retired: VecDeque::new(), nulls: None, leases: PublishLeases::default(),
        });
        *GLOBAL_SAMPLER.lock().unwrap() = Some(GlobalSampler {
            dev,
            heap: ID3D12DescriptorHeap::from_raw(&mut sampler_heap as *mut _ as *mut c_void),
            cpu: 0x4000, inc: 32, cap: 17, next: 1, free: Vec::new(), retired: VecDeque::new(), leases: PublishLeases::default(),
        });
        if crate::gpu::uma::get().is_some() {
            assert!(register(0xC100, 16, 0x9000, 0, 16, true, true, true));
            assert!(register(0xC101, 16, 0x1000, 0, 32, false, true, true));
            assert!(register(0xC102, 4, 0xA000, 0, 16, true, false, true));
            assert!(!in_global(0xC100) && in_global_sampler(0xC100));
            assert!(in_global(0xC101) && !in_global_sampler(0xC101));
            assert!(!in_global(0xC102) && !in_global_sampler(0xC102));
            unregister(0xC100);
            unregister(0xC101);
            unregister(0xC102);
            // Adjacent 4-slot sampler heaps coalesce in GLOBAL_SAMPLER on unregister.
            assert!(register(0xC110, 4, 0x9000, 0, 16, true, true, true));
            assert!(register(0xC111, 4, 0x9100, 0, 16, true, true, true));
            assert_eq!(slot(start(0xC110).unwrap()).unwrap().index, 1);
            assert_eq!(slot(start(0xC111).unwrap()).unwrap().index, 5);
            unregister(0xC110);
            unregister(0xC111);
            assert_eq!(GLOBAL_SAMPLER.lock().unwrap().as_ref().unwrap().free, vec![(1, 8)]);
        } else {
            let mut heaps = HEAPS.write().unwrap();
            heaps.push(Heap { generation: 1, obj: 0xC100, shadow: 0, n: 16, pc_cpu: 0, pc_gpu: 0, inc: 16, sampler: true, pages: vec![UNMAPPED; 2], own: Vec::new(), visible: true, memory: Memory::Uma });
            heaps.push(Heap { generation: 2, obj: 0xC101, shadow: 0, n: 16, pc_cpu: 0, pc_gpu: 0, inc: 32, sampler: false, pages: vec![UNMAPPED], own: Vec::new(), visible: true, memory: Memory::Uma });
            drop(heaps);
            assert!(!in_global(0xC100) && in_global_sampler(0xC100));
            assert!(in_global(0xC101) && !in_global_sampler(0xC101));
            HEAPS.write().unwrap().clear();
        }
        *GLOBAL_SAMPLER.lock().unwrap() = None;
        *GLOBAL.lock().unwrap() = None;
    }
}

#[test]
fn sampler_own_index_tracks_mapped_pages_and_fallbacks() {
    // Hosted shared sampler heap with two mapped pages at GLOBAL_SAMPLER indices 1 and 17.
    let pages = [1u32, 17u32];
    assert_eq!(sampler_own_index(&pages, 0), 1);
    assert_eq!(sampler_own_index(&pages, SAMPLER_PAGE_SLOTS - 1), SAMPLER_PAGE_SLOTS);
    assert_eq!(sampler_own_index(&pages, SAMPLER_PAGE_SLOTS), 17);
    assert_eq!(sampler_own_index(&pages, SAMPLER_PAGE_SLOTS + 5), 22);
    // Unmapped or out-of-range page in a hosted shared sampler heap maps to reserved slot 0.
    assert_eq!(sampler_own_index(&[UNMAPPED], 0), 0);
    assert_eq!(sampler_own_index(&[1, UNMAPPED], SAMPLER_PAGE_SLOTS + 1), 0);
    assert_eq!(sampler_own_index(&[1], SAMPLER_PAGE_SLOTS * 2), 0);
    // Unhosted sampler heap (empty pages) keeps local slot index k.
    assert_eq!(sampler_own_index(&[], 0), 0);
    assert_eq!(sampler_own_index(&[], 42), 42);
}

/// Released ranges in `GLOBAL` and `GLOBAL_SAMPLER` stay quarantined (and view descriptors
/// are not overwritten with null views) while a live queue on the device still has work in
/// flight, and are nulled and reclaimed once that queue's fence completes.
#[test]
fn released_shared_ranges_stay_quarantined_until_queue_completes() {
    const CHILD: &str = "UCL_TEST_SHARED_QUARANTINE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::released_shared_ranges_stay_quarantined_until_queue_completes", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    if crate::gpu::uma::get().is_none() {
        return;
    }
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&gate, 1).unwrap();
        super::super::present::note_execute(queue.as_raw(), &[]);

        let base = crate::gpu::recomp::MEM_HEAP_BASE + crate::gpu::uma::MAX_HEAP_WINDOWS as u32;
        let view_cap = base + 2 * PAGE_SLOTS;
        let view_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: view_cap,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        }).unwrap();
        let null_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: NULL_BLOCK,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        }).unwrap();
        let view_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let nulls_at = null_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        null_views_in(&dev, nulls_at, view_inc, NULL_BLOCK as u64);

        let sampler_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 5,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        }).unwrap();
        let sampler_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

        *GLOBAL.lock().unwrap() = Some(Global {
            dev: dev.clone(),
            cpu: view_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64,
            gpu: view_heap.GetGPUDescriptorHandleForHeapStart().ptr,
            heap: view_heap,
            inc: view_inc,
            cap: view_cap,
            next: base,
            free: Vec::new(),
            retired: VecDeque::new(),
            nulls: Some((null_heap, nulls_at)),
            leases: PublishLeases::default(),
        });
        *GLOBAL_SAMPLER.lock().unwrap() = Some(GlobalSampler {
            dev: dev.clone(),
            cpu: sampler_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64,
            heap: sampler_heap,
            inc: sampler_inc,
            cap: 5,
            next: 1,
            free: Vec::new(),
            retired: VecDeque::new(),
            leases: PublishLeases::default(),
        });

        assert!(register(0xD100, PAGE_SLOTS, 0x10_0000, 0, 32, false, true, true));
        assert!(register(0xD200, 4, 0x20_0000, 0, 16, true, true, true));
        let s_view = slot(start(0xD100).unwrap()).unwrap();
        let s_samp = slot(start(0xD200).unwrap()).unwrap();
        assert_eq!(s_view.index, base);
        assert_eq!(s_samp.index, 1);
        names().note(s_view.index, 0xCAFE_0001);
        assert_eq!(named_by_index(s_view.index), 0xCAFE_0001);

        unregister(0xD100);
        unregister(0xD200);

        // Queue is still waiting on `gate`: ranges must stay quarantined and live view names intact.
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(GLOBAL.lock().unwrap().as_ref().unwrap().free.is_empty(), "view range returned to free while queue in flight");
        assert!(GLOBAL_SAMPLER.lock().unwrap().as_ref().unwrap().free.is_empty(), "sampler range returned to free while queue in flight");
        assert_eq!(named_by_index(base), 0xCAFE_0001, "view range overwritten while queue in flight");

        assert!(register(0xD101, PAGE_SLOTS, 0x30_0000, 0, 32, false, true, true));
        assert!(register(0xD201, 4, 0x40_0000, 0, 16, true, true, true));
        assert_eq!(slot(start(0xD101).unwrap()).unwrap().shared_srv, 0, "quarantined view range must not be reused yet");
        assert_eq!(slot(start(0xD201).unwrap()).unwrap().shared_srv, 0, "quarantined sampler range must not be reused yet");

        // Complete the queue fence: ranges are nulled/cleared and reclaimed on subsequent allocation.
        gate.Signal(1).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut got_view = 0;
        let mut got_samp = 0;
        while (got_view == 0 || got_samp == 0) && std::time::Instant::now() < deadline {
            if got_view == 0 {
                let s = slot(start(0xD101).unwrap()).unwrap();
                if s.shared_srv != 0 {
                    got_view = s.index;
                }
            }
            if got_samp == 0 {
                let s = slot(start(0xD201).unwrap()).unwrap();
                if s.shared_srv != 0 {
                    got_samp = s.index;
                }
            }
            if got_view == 0 || got_samp == 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        assert_eq!(got_view, base, "view range reclaimed after fence completion");
        assert_eq!(got_samp, 1, "sampler range reclaimed after fence completion");
        assert_eq!(named_by_index(base), 0, "reclaimed view range had NAMES cleared before reuse");

        unregister(0xD101);
        unregister(0xD201);
        *GLOBAL_SAMPLER.lock().unwrap() = None;
        *GLOBAL.lock().unwrap() = None;
    }
}

#[test]
fn retired_descriptor_ranges_stay_quarantined_until_all_queues_complete() {
    use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
    let f1 = Arc::new(AtomicU64::new(0));
    let f2 = Arc::new(AtomicU64::new(0));
    let mut retired: VecDeque<RetiredRange<Arc<AtomicU64>>> = VecDeque::new();
    let mut free: Vec<(u32, u32)> = Vec::new();
    retired.push_back(RetiredRange { first: 64, count: 16, marks: Some(vec![(f1.clone(), 1), (f2.clone(), 1)]) });
    retired.push_back(RetiredRange { first: 80, count: 16, marks: Some(vec![(f1.clone(), 2), (f2.clone(), 1)]) });
    retired.push_back(RetiredRange { first: 96, count: 16, marks: None });

    let drain = |r: &mut VecDeque<RetiredRange<Arc<AtomicU64>>>, free: &mut Vec<(u32, u32)>| {
        for (first, count) in pop_ready_ranges(r, |f| f.load(Ordering::SeqCst)) {
            merge_release(free, first, count);
        }
    };

    // While f2 is still pending, neither range may re-enter `free`.
    f1.store(1, Ordering::SeqCst);
    drain(&mut retired, &mut free);
    assert!(free.is_empty() && retired.len() == 3);

    // Once both queues pass mark 1, only range 1 returns; range 2 waits for f1 == 2.
    f2.store(1, Ordering::SeqCst);
    drain(&mut retired, &mut free);
    assert_eq!(free, vec![(64, 16)]);
    assert_eq!(retired.len(), 2);

    // Passing mark 2 coalesces [80, 96) with [64, 80); failed-signal range stays quarantined.
    f1.store(2, Ordering::SeqCst);
    drain(&mut retired, &mut free);
    assert_eq!(free, vec![(64, 32)]);
    assert_eq!(retired.len(), 1);

    // A failed-signal (`None`) range at the front stays quarantined without wedging later healthy ranges.
    retired.push_back(RetiredRange { first: 112, count: 16, marks: Some(vec![(f1.clone(), 3), (f2.clone(), 1)]) });
    drain(&mut retired, &mut free);
    assert_eq!(free, vec![(64, 32)]);
    assert_eq!(retired.len(), 2);
    f1.store(3, Ordering::SeqCst);
    drain(&mut retired, &mut free);
    assert_eq!(free, vec![(64, 32), (112, 16)]);
    assert_eq!(retired.len(), 1);
}

/// While `drain_global_retired` is running `fill_nulls` outside `GLOBAL`, `GLOBAL_RETIRED`
/// stays set and a concurrent `slot()` waits for the in-flight drain to finish merging into
/// `GLOBAL.free` instead of returning the unmapped null slot (`shared_srv == 0`).
#[test]
fn slot_waits_for_in_flight_drain_before_returning_unmapped() {
    const CHILD: &str = "UCL_TEST_DRAIN_WINDOW_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::slot_waits_for_in_flight_drain_before_returning_unmapped", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    let mut dev_obj = Object { vt: vt.as_ptr() };
    let mut heap_obj = Object { vt: vt.as_ptr() };
    let mut null_obj = Object { vt: vt.as_ptr() };

    let base = crate::gpu::recomp::MEM_HEAP_BASE + crate::gpu::uma::MAX_HEAP_WINDOWS as u32;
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
            retired: VecDeque::from([RetiredRange { first: base, count: range, marks: Some(Vec::new()) }]),
            nulls: Some((ID3D12DescriptorHeap::from_raw(&mut null_obj as *mut _ as *mut c_void), 0x90_0000)),
            leases: PublishLeases::default(),
        });
        GLOBAL_RETIRED.store(true, Release);
        HEAPS.write().unwrap().push(Heap {
            obj: 0xE100,
            shadow: 0x50_0000,
            n: PAGE_SLOTS,
            pc_cpu: 0x60_0000,
            pc_gpu: 0,
            inc: 32,
            sampler: false,
            pages: vec![UNMAPPED],
            own: Vec::new(), visible: true,
            memory: Memory::Uma,
            generation: NEXT_HEAP_GENERATION.fetch_add(1, Ordering::Relaxed).wrapping_add(1),
        });
    }

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let before_seq = GLOBAL_DRAIN_SEQ.load(Acquire);
    let drainer = std::thread::spawn(move || {
        drain_global_retired_with(before_seq, |_, _, _, _, _| {
            entered_tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(80));
        })
    });

    // Wait until `drainer` has popped `s.retired`, released `GLOBAL`, and is inside `on_nulls`.
    entered_rx.recv().unwrap();
    let retired_during_nulls = GLOBAL_RETIRED.load(Acquire);

    let s = slot(0x50_0000).unwrap();
    let drained = drainer.join().unwrap();
    assert!(retired_during_nulls, "GLOBAL_RETIRED dropped before merge_release completed");
    assert!(drained);
    assert_ne!(s.shared_srv, 0, "concurrent slot() got unmapped null slot during in-flight drain");
    assert_eq!(s.index, base, "concurrent slot() must receive the reclaimed descriptor range");
    assert!(!GLOBAL_RETIRED.load(Acquire));

    // Second path: `slot()` already past its entry drain (holding `HEAPS` when the drain starts)
    // hits the post-`page_of` fallback (`GLOBAL_RETIRED` -> `drain_global_retired_since`).
    {
        let mut g = GLOBAL.lock().unwrap();
        let gs = g.as_mut().unwrap();
        gs.free.clear();
        gs.retired.push_back(RetiredRange { first: base, count: range, marks: Some(Vec::new()) });
        GLOBAL_RETIRED.store(true, Release);
    }
    HEAPS.write().unwrap()[0].pages[0] = UNMAPPED;
    let (entered2_tx, entered2_rx) = std::sync::mpsc::channel();
    let before_seq2 = GLOBAL_DRAIN_SEQ.load(Acquire);
    let drainer2 = std::thread::spawn(move || {
        drain_global_retired_with(before_seq2, |_, _, _, _, _| {
            entered2_tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(80));
        })
    });
    entered2_rx.recv().unwrap();
    let retired_during_nulls2 = GLOBAL_RETIRED.load(Acquire);
    let fallback_drained = drain_global_retired_since(before_seq2);
    let drained2 = drainer2.join().unwrap();
    assert!(retired_during_nulls2);
    assert!(drained2 && fallback_drained, "drain_global_retired_since must wait for and observe in-flight merge");
    assert_eq!(reserve_global(range), Some(base));

    // Another heap takes the address while `slot` waits for the drain, with the shared heap full.
    let heap = |shadow, n, generation| Heap { obj: 0xE200, shadow, n, pc_cpu: 0x60_0000, pc_gpu: 0, inc: 32, sampler: false, pages: vec![UNMAPPED], own: Vec::new(), visible: true, memory: Memory::Uma, generation };
    let cpu = 0x50_0000 + 200 * SLOT as u64;
    let mut heaps = HEAPS.write().unwrap();
    *heaps = vec![heap(0x50_0000, PAGE_SLOTS, 901)];
    let looker = std::thread::spawn(move || slot(cpu).map(|s| (s.generation, s.k, s.remaining)));
    std::thread::sleep(std::time::Duration::from_millis(80)); // (it is past its first drain, at HEAPS)
    let drain = GLOBAL_DRAIN.lock().unwrap();
    GLOBAL_RETIRED.store(true, Release);
    drop(heaps);
    std::thread::sleep(std::time::Duration::from_millis(80)); // (it found no place and waits for the drain)
    *HEAPS.write().unwrap() = vec![heap(cpu as usize - 2 * SLOT as usize, 4, 902)];
    drop(drain);
    assert_eq!(looker.join().unwrap(), Some((902, 2, 2)), "the slot of the heap that is there now");

    HEAPS.write().unwrap().clear();
    *GLOBAL.lock().unwrap() = None;
}

#[test]
fn publish_range_stops_at_small_and_tail_heap_bounds() {
    const CHILD: &str = "UCL_TEST_PUBLISH_BOUNDS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::publish_range_stops_at_small_and_tail_heap_bounds", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};

    static LOCKS_FREE: AtomicBool = AtomicBool::new(true);
    static CALLS: Mutex<Vec<(u32, u64, u64, i32)>> = Mutex::new(Vec::new());
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        LOCKS_FREE.fetch_and(
            GLOBAL.try_lock().is_ok() && GLOBAL_SAMPLER.try_lock().is_ok() && HEAPS.try_write().is_ok(),
            Ordering::Relaxed,
        );
        CALLS.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64, ty.0));
    }

    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[24] = copy_simple as usize;
    let (mut device, mut view_heap, mut sampler_heap) =
        (Object { vt: vt.as_ptr() }, Object { vt: vt.as_ptr() }, Object { vt: vt.as_ptr() });
    let (mut source4, mut source3, mut source260) =
        (Object { vt: vt.as_ptr() }, Object { vt: vt.as_ptr() }, Object { vt: vt.as_ptr() });
    let view4 = vec![0u8; (4 * SLOT) as usize];
    let sampler3 = vec![0u8; (3 * SAMPLER_SLOT) as usize];
    let view260 = vec![0u8; (260 * SLOT) as usize];
    unsafe {
        let dev = ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void);
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: dev.clone(),
            heap: ID3D12DescriptorHeap::from_raw(&mut view_heap as *mut _ as *mut c_void),
            cpu: 0x10_0000,
            gpu: 0x18_0000,
            inc: 32,
            cap: 4096,
            next: 64,
            free: Vec::new(),
            leases: PublishLeases::default(), retired: VecDeque::new(),
            nulls: None,
        });
        *GLOBAL_SAMPLER.lock().unwrap() = Some(GlobalSampler {
            dev,
            heap: ID3D12DescriptorHeap::from_raw(&mut sampler_heap as *mut _ as *mut c_void),
            cpu: 0x20_0000,
            inc: 16,
            cap: 256,
            next: 1,
            free: Vec::new(),
            leases: PublishLeases::default(), retired: VecDeque::new(),
        });
        {
            let mut heaps = HEAPS.write().unwrap();
            heaps.push(Heap { generation: 1, obj: &mut source4 as *mut Object as usize, shadow: view4.as_ptr() as usize, n: 4, pc_cpu: 0x30_0000, pc_gpu: 0, inc: 32, sampler: false, pages: vec![UNMAPPED], own: Vec::new(), visible: true, memory: Memory::Uma });
            heaps.push(Heap { generation: 2, obj: &mut source3 as *mut Object as usize, shadow: sampler3.as_ptr() as usize, n: 3, pc_cpu: 0x40_0000, pc_gpu: 0, inc: 16, sampler: true, pages: vec![UNMAPPED], own: Vec::new(), visible: true, memory: Memory::Uma });
            heaps.push(Heap { generation: 3, obj: &mut source260 as *mut Object as usize, shadow: view260.as_ptr() as usize, n: 260, pc_cpu: 0x50_0000, pc_gpu: 0, inc: 32, sampler: false, pages: vec![UNMAPPED; 2], own: Vec::new(), visible: true, memory: Memory::Uma });
        }
        let v1 = slot(view4.as_ptr() as u64 + SLOT as u64).unwrap();
        publish_range(&v1, 10, &CopySources::empty());
        let s1 = slot(sampler3.as_ptr() as u64 + SAMPLER_SLOT as u64).unwrap();
        publish_range(&s1, 10, &CopySources::empty());
        let v250 = slot(view260.as_ptr() as u64 + (250 * SLOT) as u64).unwrap();
        publish_range(&v250, 20, &CopySources::empty());
        HEAPS.write().unwrap().clear();
        *GLOBAL_SAMPLER.lock().unwrap() = None;
        *GLOBAL.lock().unwrap() = None;
    }
    assert!(LOCKS_FREE.load(Ordering::Relaxed), "descriptor copies must run without heap locks");
    assert_eq!(
        *CALLS.lock().unwrap(),
        vec![
            (6, 0x10_0000 + 66 * 32, 0x30_0000 + 2 * 32, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
            (2, 0x20_0000 + 2 * 16, 0x40_0000 + 16, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0),
            (2, 0x20_0000 + (2 + GLOBAL_SAMPLER_HALF as u64) * 16, 0x40_0000 + (1 + 3) * 16, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0),
            (12, 0x10_0000 + (72 + 500) * 32, 0x50_0000 + 500 * 32, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
            (8, 0x10_0000 + 584 * 32, 0x50_0000 + 512 * 32, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0),
        ]
    );
}

#[test]
fn publish_calls_run_unlocked_and_hold_generation_and_ranges() {
    const CHILD: &str = "UCL_TEST_SINGLE_PUBLISH_LEASE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::publish_calls_run_unlocked_and_hold_generation_and_ranges",
            CHILD,
            "publish lease deferral and drain ordering",
        );
        return;
    }
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    struct ParkGate {
        state: Mutex<(bool, bool)>,
        cv: Condvar,
    }
    impl ParkGate {
        fn new() -> Self {
            Self { state: Mutex::new((false, false)), cv: Condvar::new() }
        }
        fn park(&self) {
            let mut g = self.state.lock().unwrap();
            g.0 = true;
            self.cv.notify_all();
            while !g.1 {
                g = self.cv.wait(g).unwrap();
            }
        }
        fn wait_entered(&self, timeout: Duration) -> bool {
            let mut g = self.state.lock().unwrap();
            let deadline = Instant::now() + timeout;
            while !g.0 {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let (ng, res) = self.cv.wait_timeout(g, rem).unwrap();
                g = ng;
                if res.timed_out() {
                    return g.0;
                }
            }
            true
        }
        fn release(&self) {
            let mut g = self.state.lock().unwrap();
            g.1 = true;
            self.cv.notify_all();
        }
    }

    static LOCKS_FREE: AtomicBool = AtomicBool::new(false);
    static SOURCE_HEAP_PTR: AtomicUsize = AtomicUsize::new(0);
    static SOURCE_HELD_IN_COPY: AtomicBool = AtomicBool::new(false);
    static GLOBAL_LOCKED_DURING_NULL: AtomicBool = AtomicBool::new(false);
    static NULL_SEEN_IN_FREE: AtomicBool = AtomicBool::new(false);
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static EVENTS: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
    static NAMES_DURING_NULL: Mutex<Vec<(u32, usize)>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct Object { vt: *const usize, refs: AtomicU32 }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*this.cast::<Object>()).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*this.cast::<Object>()).refs.fetch_sub(1, Ordering::Relaxed) - 1
    }
    unsafe extern "system" fn copy_simple(_this: *mut c_void, n: u32, dst: D3D12_CPU_DESCRIPTOR_HANDLE, src: D3D12_CPU_DESCRIPTOR_HANDLE, ty: D3D12_DESCRIPTOR_HEAP_TYPE) {
        LOCKS_FREE.store(GLOBAL.try_lock().is_ok() && GLOBAL_SAMPLER.try_lock().is_ok() && HEAPS.try_write().is_ok(), Ordering::Relaxed);
        let src_obj = SOURCE_HEAP_PTR.load(Ordering::Relaxed) as *const Object;
        if !src_obj.is_null() && (*src_obj).refs.load(Ordering::Relaxed) == 2 {
            SOURCE_HELD_IN_COPY.store(true, Ordering::Relaxed);
        }
        let call = CALLS.fetch_add(1, Ordering::Relaxed);
        assert_eq!(
            (n, dst.ptr, src.ptr, ty),
            match call {
                0 => (1, 0x10_0000 + 64 * 32, 0x30_0000, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                1 => (8, 0x10_0000 + 80 * 32, 0x30_0000, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                _ => (1, 0x10_0000 + 96 * 32, 0x30_0000, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            },
        );
        let idx = ((dst.ptr as u64 - 0x10_0000) / 32) as u32;
        EVENTS.lock().unwrap().push(("copy", idx));
    }
    unsafe fn observe_null_write(kind: &'static str, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let idx = ((at.ptr as u64 - 0x10_0000) / 32) as u32;
        match GLOBAL.try_lock() {
            Ok(g) => {
                if g.as_ref().is_some_and(|s| s.free.iter().any(|&(f, c)| idx >= f && idx < f + c)) {
                    NULL_SEEN_IN_FREE.store(true, Ordering::Relaxed);
                }
            }
            Err(_) => {
                GLOBAL_LOCKED_DURING_NULL.store(true, Ordering::Relaxed);
            }
        }
        NAMES_DURING_NULL.lock().unwrap().push((idx, names().name(idx)));
        EVENTS.lock().unwrap().push((kind, idx));
    }
    unsafe extern "system" fn record_null_srv(
        _this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        assert!(res.is_null() && (*desc).ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D);
        observe_null_write("null_srv", at);
    }
    unsafe extern "system" fn record_null_uav(
        _this: *mut c_void,
        res: *mut c_void,
        counter: *mut c_void,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        assert!(res.is_null() && counter.is_null() && (*desc).ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D);
        observe_null_write("null_uav", at);
    }
    let mut vt = [0usize; 25];
    vt[1] = add_ref as usize;
    vt[2] = release as usize;
    vt[18] = record_null_srv as usize;
    vt[19] = record_null_uav as usize;
    vt[24] = copy_simple as usize;
    let mut device = Object { vt: vt.as_ptr(), refs: AtomicU32::new(1) };
    let mut global_heap = Object { vt: vt.as_ptr(), refs: AtomicU32::new(1) };
    let mut source_heap = Object { vt: vt.as_ptr(), refs: AtomicU32::new(1) };
    SOURCE_HEAP_PTR.store(&source_heap as *const Object as usize, Ordering::Relaxed);
    let shadow = vec![0u8; (4 * SLOT) as usize];
    let expected_null_events = |first: u32, count: u32| -> Vec<(&'static str, u32)> {
        (first..first + count)
            .map(|i| (if i % 2 == 0 { "null_srv" } else { "null_uav" }, i))
            .collect()
    };
    let reset_trackers = || {
        EVENTS.lock().unwrap().clear();
        NAMES_DURING_NULL.lock().unwrap().clear();
        LOCKS_FREE.store(false, Ordering::Relaxed);
        SOURCE_HELD_IN_COPY.store(false, Ordering::Relaxed);
        GLOBAL_LOCKED_DURING_NULL.store(false, Ordering::Relaxed);
        NULL_SEEN_IN_FREE.store(false, Ordering::Relaxed);
    };
    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut device as *mut Object).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut Object).cast()),
            cpu: 0x10_0000, gpu: 0x18_0000, inc: 32, cap: 4096, next: 72,
            free: Vec::new(), leases: PublishLeases::default(), retired: VecDeque::new(),
            nulls: None,
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 77, obj: &mut source_heap as *mut Object as usize, shadow: shadow.as_ptr() as usize,
            n: 4, pc_cpu: 0x30_0000, pc_gpu: 0, inc: 32, sampler: false, pages: vec![64], own: Vec::new(), visible: true, memory: Memory::Uma,
        });

        // 1. Single-slot `publish` parked AFTER acquiring `PublishLease` and BEFORE `SLOT_WRITES`
        //    racing with `release_global`: without lease deferral, `release_global` nulls and frees
        //    slots 64..72 immediately before `publish` copies; with deferral, `release_global`
        //    returns without nulling, `publish` copies first, then `finish_global_leases` nulls all
        //    8 descriptors (with `GLOBAL` unlocked and slot not yet in `free`) and clears NAMES.
        reset_trackers();
        let stale = slot(shadow.as_ptr() as u64).unwrap();
        let gate1 = Arc::new(ParkGate::new());
        let gate1_hook = gate1.clone();
        let _hook1 = install_test_before_slot_writes_hook(move || gate1_hook.park());
        let worker = std::thread::spawn(move || publish(&stale, false, 0xCAFE_0001));
        let entered1 = gate1.wait_entered(Duration::from_secs(2));
        let refs_parked1 = source_heap.refs.load(Ordering::Relaxed);
        let Taken(old) = take(&mut source_heap as *mut Object as usize).unwrap();
        let (rel_first, rel_count) = (old.pages[0], page_descriptors(old.n, 0));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let releaser = std::thread::spawn(move || {
            release_global(rel_first, rel_count);
            let _ = done_tx.send(());
        });
        let releaser_done1 = done_rx.recv_timeout(Duration::from_secs(2));
        let events_parked1 = EVENTS.lock().unwrap().clone();
        let reserve_parked1 = reserve_global(8);
        HEAPS.write().unwrap().push(Heap { generation: 78, pages: vec![80], ..old });
        gate1.release();
        worker.join().unwrap();
        releaser.join().unwrap();
        drop(_hook1);

        assert!(entered1, "publish must pause after taking PublishLease and before SLOT_WRITES");
        assert!(releaser_done1.is_ok(), "release_global must complete without blocking on parked publisher");
        assert_eq!(refs_parked1, 2, "source heap must stay owned while PublishLease is held");
        assert!(LOCKS_FREE.load(Ordering::Relaxed));
        assert!(SOURCE_HELD_IN_COPY.load(Ordering::Relaxed));
        assert_eq!(source_heap.refs.load(Ordering::Relaxed), 1);
        assert!(events_parked1.is_empty(), "release_global must defer nulling while lease is active: {events_parked1:?}");
        assert_ne!(reserve_parked1, Some(64), "an in-flight destination range must not be recycled while leased");
        assert!(!GLOBAL_LOCKED_DURING_NULL.load(Ordering::Relaxed), "GLOBAL must not be held during null writes");
        assert!(!NULL_SEEN_IN_FREE.load(Ordering::Relaxed), "slot must not be in GLOBAL.free during any null write");
        {
            let mut want = vec![("copy", 64)];
            want.extend(expected_null_events(64, 8));
            assert_eq!(*EVENTS.lock().unwrap(), want, "deferred release must null all 8 slots AFTER publish finishes");
        }
        assert!(
            NAMES_DURING_NULL.lock().unwrap().contains(&(64, 0xCAFE_0001)),
            "publish must record its live resource before finish_global_leases clears NAMES",
        );
        for i in 64..72 {
            assert_eq!(names().name(i), 0, "deferred release must clear NAMES[{i}]");
        }
        assert_eq!(reserve_global(8), Some(64), "deferred range must return to free when publication finishes");
        publish(&stale, false, 0);
        assert_eq!(CALLS.load(Ordering::Relaxed), 1, "a stale generation must not publish into its replacement");

        // 2. Range `publish_range` (with non-zero captured sources so `publish_range` populates
        //    NAMES[80..88] with `0xCAFE_0002` rather than zero) parked after `PublishRangeLease`
        //    and before `SLOT_WRITES`, racing with `release_global`.
        reset_trackers();
        {
            let mut g = GLOBAL.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.next = 88;
        }
        let stale_range = slot(shadow.as_ptr() as u64).unwrap();
        let live_cap = CapturedDescriptor { src_index: None, pre_res: 0xCAFE_0002, pre_retire_gen: 0 };
        let range_sources = CopySources { slots: vec![(live_cap, live_cap); 4], registered: false };
        let gate2 = Arc::new(ParkGate::new());
        let gate2_hook = gate2.clone();
        let _hook2 = install_test_before_slot_writes_hook(move || gate2_hook.park());
        let worker = std::thread::spawn(move || publish_range(&stale_range, 4, &range_sources));
        let entered2 = gate2.wait_entered(Duration::from_secs(2));
        let refs_parked2 = source_heap.refs.load(Ordering::Relaxed);
        let Taken(old) = take(&mut source_heap as *mut Object as usize).unwrap();
        let (rel_first, rel_count) = (old.pages[0], page_descriptors(old.n, 0));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let releaser = std::thread::spawn(move || {
            release_global(rel_first, rel_count);
            let _ = done_tx.send(());
        });
        let releaser_done2 = done_rx.recv_timeout(Duration::from_secs(2));
        let events_parked2 = EVENTS.lock().unwrap().clone();
        let reserve_parked2 = reserve_global(8);
        HEAPS.write().unwrap().push(Heap { generation: 79, pages: vec![96], ..old });
        gate2.release();
        worker.join().unwrap();
        releaser.join().unwrap();
        drop(_hook2);

        assert!(entered2, "publish_range must pause after taking PublishRangeLease and before SLOT_WRITES");
        assert!(releaser_done2.is_ok(), "release_global must complete without blocking on parked publish_range");
        assert_eq!(refs_parked2, 2, "range source heap must stay owned while PublishRangeLease is held");
        assert!(LOCKS_FREE.load(Ordering::Relaxed));
        assert!(SOURCE_HELD_IN_COPY.load(Ordering::Relaxed));
        assert_eq!(source_heap.refs.load(Ordering::Relaxed), 1);
        assert!(events_parked2.is_empty(), "release_global must defer nulling while range lease is active: {events_parked2:?}");
        assert_ne!(reserve_parked2, Some(80), "an in-flight range destination must not be recycled while leased");
        assert!(!GLOBAL_LOCKED_DURING_NULL.load(Ordering::Relaxed));
        assert!(!NULL_SEEN_IN_FREE.load(Ordering::Relaxed), "slot must not be in GLOBAL.free during any range null write");
        {
            let mut want = vec![("copy", 80)];
            want.extend(expected_null_events(80, 8));
            assert_eq!(*EVENTS.lock().unwrap(), want, "deferred range release must null all 8 slots AFTER publish_range finishes");
        }
        {
            let want_names: Vec<(u32, usize)> = (80..88).map(|i| (i, 0xCAFE_0002)).collect();
            assert_eq!(
                *NAMES_DURING_NULL.lock().unwrap(),
                want_names,
                "publish_range must write non-zero NAMES before finish_global_leases nulls and clears them",
            );
        }
        for i in 80..88 {
            assert_eq!(names().name(i), 0, "deferred range release must clear NAMES[{i}]");
        }
        assert_eq!(reserve_global(8), Some(80), "deferred range must return to free when range publication finishes");
        publish_range(&stale_range, 4, &CopySources::empty());
        assert_eq!(CALLS.load(Ordering::Relaxed), 2, "a stale range generation must not publish into its replacement");

        // 3. Single `drain_global_retired` pass containing BOTH a completed leased range (96..104)
        //    and a completed unleased range (104..112) while the publisher of 96..104 is parked
        //    after `PublishLease` and before `SLOT_WRITES`:
        //    - Unleased 104..112 must be nulled, cleared in NAMES, and returned to `free` NOW.
        //    - Leased 96..104 must be deferred until `publish` completes, then nulled (copy before
        //      null, never already in `free` during nulling), cleared in NAMES, and returned to `free`.
        unsafe extern "system" fn completed_one(_this: *mut c_void) -> u64 { 1 }
        let mut fence_vt = [0usize; 9];
        fence_vt[1] = add_ref as usize;
        fence_vt[2] = release as usize;
        fence_vt[8] = completed_one as usize;
        let mut fake_fence_leased = Object { vt: fence_vt.as_ptr(), refs: AtomicU32::new(1) };
        let mut fake_fence_unleased = Object { vt: fence_vt.as_ptr(), refs: AtomicU32::new(1) };

        reset_trackers();
        {
            let mut g = GLOBAL.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.next = 112;
        }
        names().note(104, 0xCAFE_0004);
        names().note(105, 0xCAFE_0004);
        let stale_drain = slot(shadow.as_ptr() as u64).unwrap();
        let gate3 = Arc::new(ParkGate::new());
        let gate3_hook = gate3.clone();
        let _hook3 = install_test_before_slot_writes_hook(move || gate3_hook.park());
        let worker = std::thread::spawn(move || publish(&stale_drain, false, 0xCAFE_0003));
        let entered3 = gate3.wait_entered(Duration::from_secs(2));
        let Taken(_old) = take(&mut source_heap as *mut Object as usize).unwrap();
        {
            let mut g = GLOBAL.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.retired.push_back(RetiredRange {
                first: 96,
                count: 8,
                marks: Some(vec![(ID3D12Fence::from_raw((&mut fake_fence_leased as *mut Object).cast()), 1)]),
            });
            s.retired.push_back(RetiredRange {
                first: 104,
                count: 8,
                marks: Some(vec![(ID3D12Fence::from_raw((&mut fake_fence_unleased as *mut Object).cast()), 1)]),
            });
            GLOBAL_RETIRED.store(true, Release);
        }
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let drainer = std::thread::spawn(move || {
            let drained = drain_global_retired();
            let _ = done_tx.send(drained);
        });
        let drainer_done = done_rx.recv_timeout(Duration::from_secs(2));
        let events_parked3 = EVENTS.lock().unwrap().clone();
        let names_parked3 = NAMES_DURING_NULL.lock().unwrap().clone();
        let unleased_names_after_drain = (names().name(104), names().name(105));
        let reserve_unleased_parked = reserve_global(8);
        let reserve_leased_parked = reserve_global(8);
        let fences_refs_parked = (
            fake_fence_leased.refs.load(Ordering::Relaxed),
            fake_fence_unleased.refs.load(Ordering::Relaxed),
        );
        gate3.release();
        worker.join().unwrap();
        drainer.join().unwrap();
        drop(_hook3);

        assert!(entered3, "publish must pause after taking PublishLease and before SLOT_WRITES");
        assert_eq!(drainer_done, Ok(true), "mixed drain_global_retired must finish without blocking and return true");
        assert_eq!(
            events_parked3,
            expected_null_events(104, 8),
            "mixed drain must null ONLY the unleased completed range immediately while deferring the leased range",
        );
        assert!(names_parked3.contains(&(104, 0xCAFE_0004)) && names_parked3.contains(&(105, 0xCAFE_0004)));
        assert_eq!(unleased_names_after_drain, (0, 0), "unleased drained range must clear NAMES immediately");
        assert_eq!(reserve_unleased_parked, Some(104), "unleased drained range must return to free immediately");
        assert_ne!(reserve_leased_parked, Some(96), "leased drained range must not return to free while publication is parked");
        assert_eq!(fences_refs_parked, (0, 0), "both completed retired ranges must pop and release their fences");
        assert!(!GLOBAL_LOCKED_DURING_NULL.load(Ordering::Relaxed));
        assert!(!NULL_SEEN_IN_FREE.load(Ordering::Relaxed), "neither drain nor deferred finish may expose a slot in GLOBAL.free before nulling it");
        {
            let mut want = expected_null_events(104, 8);
            want.push(("copy", 96));
            want.extend(expected_null_events(96, 8));
            assert_eq!(*EVENTS.lock().unwrap(), want, "drained leased range must be nulled AFTER racing publish finishes");
        }
        assert!(
            NAMES_DURING_NULL.lock().unwrap().contains(&(96, 0xCAFE_0003)),
            "publish must record its live resource before deferred drain finish clears NAMES",
        );
        for i in 96..104 {
            assert_eq!(names().name(i), 0, "drained leased range must clear NAMES[{i}]");
        }
        assert_eq!(reserve_global(8), Some(96), "drained leased range must enter free once nulled");

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
    assert_eq!((device.refs.load(Ordering::Relaxed), global_heap.refs.load(Ordering::Relaxed), source_heap.refs.load(Ordering::Relaxed)), (0, 0, 1));
}

/// Concurrent descriptor-range retirements each use a fresh fence per queue signalled to `1`
/// outside any lock: pausing caller A before `Signal` while caller B reserves and signals first
/// never blocks B or rewinds a shared fence, both ranges become collectible after draining the
/// queue, and queue references drop through `present::drop_later`.
#[test]
fn signal_live_queues_fresh_fences_handle_out_of_order_signals_and_drop_later() {
    use super::super::present;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let qraw = queue.as_raw() as usize;
        let _watch = present::watch_test_queue(qraw);

        struct SendDev(ID3D12Device);
        unsafe impl Send for SendDev {}
        struct SendQueue(ID3D12CommandQueue);
        unsafe impl Send for SendQueue {}
        struct SendMarks(Option<Vec<(ID3D12Fence, u64)>>);
        unsafe impl Send for SendMarks {}

        let (reserved_tx, reserved_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let dev_a = SendDev(dev.clone());
        let q_a = SendQueue(queue.clone());

        let (marks_a, marks_b) = std::thread::scope(|s| {
            let caller_a = s.spawn(move || {
                let d = dev_a;
                let q = q_a;
                let res = signal_queues_with(
                    vec![q.0],
                    d.0.as_raw(),
                    || d.0.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
                    |queue, fence, val| {
                        reserved_tx.send(()).unwrap();
                        go_rx.recv().unwrap();
                        super::super::real::native_queue_signal(queue, fence, val).is_ok()
                    },
                    retain_in_flight_fences,
                    present::drop_later,
                );
                SendMarks(res)
            });

            // Wait until caller A has created its fence and is paused before Signal.
            reserved_rx.recv().unwrap();

            // Caller B reserves and signals first without blocking on caller A.
            let marks_b = signal_queues_with(
                vec![queue.clone()],
                dev.as_raw(),
                || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
                |q, f, v| super::super::real::native_queue_signal(q, f, v).is_ok(),
                retain_in_flight_fences,
                present::drop_later,
            );

            // Now let caller A signal second on the same queue.
            go_tx.send(()).unwrap();
            let marks_a = caller_a.join().unwrap().0;
            (marks_a, marks_b)
        });

        let marks_a = marks_a.expect("caller A marks");
        let marks_b = marks_b.expect("caller B marks");
        assert_eq!(marks_a.len(), 1);
        assert_eq!(marks_b.len(), 1);
        assert_eq!(marks_a[0].1, 1);
        assert_eq!(marks_b[0].1, 1);
        assert_ne!(marks_a[0].0.as_raw(), marks_b[0].0.as_raw(), "each call must use its own fresh fence");

        let mut retired = VecDeque::from([
            RetiredRange { first: 64, count: 16, marks: Some(marks_a) },
            RetiredRange { first: 80, count: 16, marks: Some(marks_b) },
        ]);
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();

        let ready = pop_ready_ranges(&mut retired, |f| super::super::real::fence_completed(f));
        assert_eq!(ready, vec![(64, 16), (80, 16)], "both out-of-order retirements must be collectible");
        assert!(retired.is_empty());

        let start = std::time::Instant::now();
        while !present::test_was_dropped_by_drop_later(qraw) && start.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::yield_now();
        }
        assert!(present::test_was_dropped_by_drop_later(qraw), "queue refs must drop via present::drop_later");
        super::super::queue_submit::release(qraw, || 0);
    }
}

/// A mid-call signal failure returns `None` (quarantining the descriptor range), retains fences
/// already signalled on earlier queues until GPU completion, and drops every queue reference via
/// `present::drop_later` on both fence-creation and signal failure paths.
#[test]
fn signal_live_queues_partial_failure_retains_signaled_fences_and_drops_queues() {
    use super::super::present;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&desc).unwrap();
        let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&desc).unwrap();
        let (r1, r2) = (q1.as_raw() as usize, q2.as_raw() as usize);
        let _w1 = present::watch_test_queue(r1);
        let _w2 = present::watch_test_queue(r2);

        // Partial signal failure: q1 succeeds, q2 fails -> returns None, retains q1's in-flight fence.
        let mut retained_ptrs: Vec<usize> = Vec::new();
        let mut dropped_count = 0usize;
        let res = signal_queues_with(
            vec![q1.clone(), q2.clone()],
            dev.as_raw(),
            || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
            |q, f, v| {
                if q.as_raw() as usize == r1 {
                    super::super::real::native_queue_signal(q, f, v).is_ok()
                } else {
                    false
                }
            },
            |fences| {
                retained_ptrs = fences.iter().map(|f| f.as_raw() as usize).collect();
                retain_in_flight_fences(fences);
            },
            |qs| {
                dropped_count = qs.len();
                present::drop_later(qs);
            },
        );
        assert!(res.is_none(), "partial signal failure must return None to keep range quarantined");
        assert_eq!(dropped_count, 2, "every queue ref must go to drop_later on failure");
        assert_eq!(retained_ptrs.len(), 1, "already-signalled fence on q1 must be retained");
        let retained_raw = retained_ptrs[0];
        assert!(
            has_retained_in_flight_fence_for_test(retained_raw),
            "in-flight fence must stay retained until GPU completion"
        );

        // Drain q1 and sweep: the retained fence is released once its signal completes.
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q1.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        sweep_retained_in_flight_fences();
        assert!(
            !has_retained_in_flight_fence_for_test(retained_raw),
            "completed retained fence must be swept"
        );

        // Fence creation failure: returns None, retains no fences, drops all queue refs via drop_later.
        let mut created_calls = 0usize;
        let mut retained_on_create_fail = 0usize;
        let mut dropped_on_create_fail = 0usize;
        let res2: Option<Vec<(ID3D12Fence, u64)>> = signal_queues_with(
            vec![q1.clone(), q2.clone()],
            dev.as_raw(),
            || {
                created_calls += 1;
                if created_calls == 1 {
                    dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()
                } else {
                    None
                }
            },
            |_, _, _| unreachable!("no signal should run when fence creation fails"),
            |fences| retained_on_create_fail = fences.len(),
            |qs| {
                dropped_on_create_fail = qs.len();
                present::drop_later(qs);
            },
        );
        assert!(res2.is_none());
        assert_eq!(retained_on_create_fail, 0);
        assert_eq!(dropped_on_create_fail, 2);

        let start = std::time::Instant::now();
        while !(present::test_was_dropped_by_drop_later(r1) && present::test_was_dropped_by_drop_later(r2))
            && start.elapsed() < std::time::Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert!(present::test_was_dropped_by_drop_later(r1) && present::test_was_dropped_by_drop_later(r2));
        super::super::queue_submit::release(r1, || 0);
        super::super::queue_submit::release(r2, || 0);
    }
}

/// Under edition 2021, an unterminated trailing `if let` holding a temporary `MutexGuard` drops
/// that guard after function-scope locals. Terminating the tail ensures `GLOBAL_SAMPLER` is
/// already unlocked before the local `ID3D12Device` clone's `Release` runs.
#[test]
fn release_global_sampler_unlocks_before_dropping_device_clone() {
    const CHILD: &str = "UCL_TEST_RELEASE_GLOBAL_SAMPLER_DROP_ORDER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::release_global_sampler_unlocks_before_dropping_device_clone", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    static DEV_RELEASES: AtomicUsize = AtomicUsize::new(0);
    static UNLOCKED_ON_RELEASE: AtomicBool = AtomicBool::new(false);
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn add_ref(_this: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn dev_release(_this: *mut c_void) -> u32 {
        let n = DEV_RELEASES.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            UNLOCKED_ON_RELEASE.store(GLOBAL_SAMPLER.try_lock().is_ok(), Ordering::SeqCst);
        }
        1
    }
    unsafe extern "system" fn noop(_this: *mut c_void) -> u32 { 1 }
    let mut dev_vt = [0usize; 4];
    dev_vt[1] = add_ref as usize;
    dev_vt[2] = dev_release as usize;
    let mut heap_vt = [0usize; 4];
    heap_vt[1] = noop as usize;
    heap_vt[2] = noop as usize;
    let mut device = Object { vt: dev_vt.as_ptr() };
    let mut heap = Object { vt: heap_vt.as_ptr() };
    unsafe {
        *GLOBAL_SAMPLER.lock().unwrap() = Some(GlobalSampler {
            dev: ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap as *mut _ as *mut c_void),
            cpu: 0x1000, inc: 32, cap: 17, next: 5, free: Vec::new(), retired: VecDeque::new(), leases: PublishLeases::default(),
        });
        release_global_sampler(1, 4);
        assert!(DEV_RELEASES.load(Ordering::SeqCst) >= 1, "local dev clone must have dropped");
        assert!(UNLOCKED_ON_RELEASE.load(Ordering::SeqCst), "GLOBAL_SAMPLER must unlock before local dev drops");
        *GLOBAL_SAMPLER.lock().unwrap() = None;
    }
}

/// Pausing a CPU descriptor copy after source capture, clearing or overwriting the source slot
/// so `resource_gone` runs a final zero sweep, and then resuming `publish_range` must write a
/// null view directly into the destination slot (never copying the retired CPU descriptor even
/// transiently) and record `GONE`. Once all in-flight captures drop, a reused pointer address
/// publishes normally again.
#[test]
fn publish_range_paused_after_capture_writes_null_after_source_clear_and_zero_sweep() {
    const CHILD: &str = "UCL_TEST_PUBLISH_RANGE_ZERO_SWEEP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::publish_range_paused_after_capture_writes_null_after_source_clear_and_zero_sweep",
            CHILD,
            "publish_range zero-sweep race test",
        );
        return;
    }
    use std::ffi::c_void;

    const GLOBAL_CPU: u64 = 0x10_0000;
    const OWN_CPU: u64 = 0x30_0000;
    const NULLS_CPU: u64 = 0x90_0000;
    const INC: u32 = 32;

    static CALLS: Mutex<Vec<(u32, u64, u64, i32)>> = Mutex::new(Vec::new());
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        CALLS.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64, ty.0));
    }

    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[24] = copy_simple as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut global_heap = Object { vt: vt.as_ptr() };
    let mut null_heap = Object { vt: vt.as_ptr() };
    let mut source_heap = Object { vt: vt.as_ptr() };
    let shadow = vec![0u8; (4 * SLOT) as usize];

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut device as *mut Object).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut Object).cast()),
            cpu: GLOBAL_CPU,
            gpu: 0x18_0000,
            inc: INC,
            cap: 4096,
            next: 128,
            free: Vec::new(),
            leases: PublishLeases::default(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw((&mut null_heap as *mut Object).cast()), NULLS_CPU)),
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 101,
            obj: &mut source_heap as *mut Object as usize,
            shadow: shadow.as_ptr() as usize,
            n: 4,
            pc_cpu: OWN_CPU,
            pc_gpu: 0,
            inc: INC,
            sampler: false,
            pages: vec![64],
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        });

        let slot_at = |k: u64| slot(shadow.as_ptr() as u64 + k * SLOT as u64).unwrap();
        let (s0, d1, s2, d3) = (slot_at(0), slot_at(1), slot_at(2), slot_at(3));
        let res_retired = 0xCAFE_1001usize;

        // Case 1: source slot cleared to null before `resource_gone` runs its final zero sweep.
        publish(&s0, false, res_retired);
        assert_eq!(named_by_index(s0.index), res_retired);

        let (captured_tx, captured_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let sources = capture_copy_sources(&[Some(s0.index)]);
            captured_tx.send(()).unwrap();
            resume_rx.recv().unwrap();
            publish_range(&d1, 1, &sources);
            drop(sources);
        });
        captured_rx.recv().unwrap();

        // Source slot is cleared before retirement; final sweep sees no remaining slots and returns 0.
        publish(&s0, false, 0);
        assert_eq!(named_by_index(s0.index), 0);
        assert_eq!(resource_gone(res_retired), 0, "final sweep must return zero after source clear");

        CALLS.lock().unwrap().clear();
        resume_tx.send(()).unwrap();
        worker.join().unwrap();

        let calls = CALLS.lock().unwrap().clone();
        let dst_srv = GLOBAL_CPU + d1.index as u64 * INC as u64;
        let dst_uav = GLOBAL_CPU + (d1.index + 1) as u64 * INC as u64;
        assert_eq!(named_by_index(d1.index), GONE, "destination SRV must be marked GONE");
        assert_eq!(named_by_index(d1.index + 1), 0, "unrelated UAV must remain 0");
        assert!(
            !calls.iter().any(|&(n, dst, src, _)| {
                let end = dst + n as u64 * INC as u64;
                dst <= dst_srv && dst_srv < end && src < NULLS_CPU
            }),
            "destination SRV must never receive the retired CPU descriptor: {calls:x?}",
        );
        assert!(
            calls.iter().any(|&(n, dst, src, _)| {
                n == 1 && dst == dst_srv && src >= NULLS_CPU && ((src - NULLS_CPU) / INC as u64) % 2 == 0
            }),
            "destination SRV must receive a null SRV copy directly: {calls:x?}",
        );
        assert!(
            calls.iter().any(|&(n, dst, src, _)| n == 1 && dst == dst_uav && src == d1.pc_uav),
            "unrelated UAV descriptor must still publish normally: {calls:x?}",
        );

        // Case 2: source slot overwritten with another live resource before publication. This
        // exercises the conservative capture-vs-live-name mismatch arm (`_ => GONE`), while Case 1
        // above exercises the retirement-generation marker (`note_retired`) across a clear to 0.
        let res_retired2 = 0xCAFE_1002usize;
        let res_other = 0xCAFE_2002usize;
        publish(&s2, false, res_retired2);
        let sources2 = capture_copy_sources(&[Some(s2.index)]);
        publish(&s2, false, res_other);
        assert_eq!(resource_gone(res_retired2), 0, "final sweep returns zero after source overwrite");

        CALLS.lock().unwrap().clear();
        publish_range(&d3, 1, &sources2);
        drop(sources2);

        let calls2 = CALLS.lock().unwrap().clone();
        let d3_srv = GLOBAL_CPU + d3.index as u64 * INC as u64;
        assert_eq!(named_by_index(d3.index), GONE);
        assert!(
            !calls2.iter().any(|&(n, dst, src, _)| {
                let end = dst + n as u64 * INC as u64;
                dst <= d3_srv && d3_srv < end && src < NULLS_CPU
            }),
            "destination SRV must never receive retired view after source overwrite: {calls2:x?}",
        );
        assert!(
            calls2.iter().any(|&(n, dst, src, _)| {
                n == 1 && dst == d3_srv && src >= NULLS_CPU && ((src - NULLS_CPU) / INC as u64) % 2 == 0
            }),
            "destination SRV must receive null view directly after source overwrite: {calls2:x?}",
        );

        // Case 3: once all captures drop, a new resource reusing the old pointer address publishes normally.
        publish(&s0, false, res_retired);
        let sources3 = capture_copy_sources(&[Some(s0.index)]);
        CALLS.lock().unwrap().clear();
        publish_range(&d1, 1, &sources3);
        drop(sources3);
        assert_eq!(named_by_index(d1.index), res_retired, "reused resource address must publish normally");
        let calls3 = CALLS.lock().unwrap().clone();
        assert!(
            calls3.iter().any(|&(n, dst, src, _)| n == 2 && dst == dst_srv && src == d1.pc_srv),
            "live range copy must take the fast contiguous path: {calls3:x?}",
        );

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
}

/// `resource_gone` acquires `SLOT_WRITES` before taking `candidates`, so a sweep that arrives
/// while a view publication is inside `SLOT_WRITES` waits for that write and nulls the published
/// slot (returning 1 instead of returning 0 early). Conversely, a single-slot publication paused
/// after capturing a `PublishTicket` and resumed after a zero sweep resolves directly to a null
/// view without copying the retired descriptor.
#[test]
fn resource_gone_serializes_zero_sweep_with_single_slot_publication() {
    const CHILD: &str = "UCL_TEST_RESOURCE_GONE_SERIALIZES_PUBLISH_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::resource_gone_serializes_zero_sweep_with_single_slot_publication",
            CHILD,
            "resource_gone serialization test",
        );
        return;
    }
    use std::ffi::c_void;
    use std::sync::{Arc, Barrier, OnceLock};

    const GLOBAL_CPU: u64 = 0x10_0000;
    const OWN_CPU: u64 = 0x30_0000;
    const NULLS_CPU: u64 = 0x90_0000;
    const INC: u32 = 32;

    static PAUSE_DST: AtomicU64 = AtomicU64::new(0);
    static GATE: OnceLock<(Arc<Barrier>, Arc<Barrier>)> = OnceLock::new();
    static CALLS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        CALLS.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64));
        if dst.ptr as u64 == PAUSE_DST.load(Ordering::Acquire) && (src.ptr as u64) < NULLS_CPU {
            let (entered, leave) = GATE.get().unwrap();
            entered.wait();
            leave.wait();
        }
    }

    let entered = Arc::new(Barrier::new(2));
    let leave = Arc::new(Barrier::new(2));
    GATE.set((entered.clone(), leave.clone())).ok();

    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[24] = copy_simple as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut global_heap = Object { vt: vt.as_ptr() };
    let mut null_heap = Object { vt: vt.as_ptr() };
    let mut source_heap = Object { vt: vt.as_ptr() };
    let shadow = vec![0u8; (2 * SLOT) as usize];

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut device as *mut Object).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut Object).cast()),
            cpu: GLOBAL_CPU,
            gpu: 0x18_0000,
            inc: INC,
            cap: 4096,
            next: 128,
            free: Vec::new(),
            leases: PublishLeases::default(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw((&mut null_heap as *mut Object).cast()), NULLS_CPU)),
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 102,
            obj: &mut source_heap as *mut Object as usize,
            shadow: shadow.as_ptr() as usize,
            n: 2,
            pc_cpu: OWN_CPU,
            pc_gpu: 0,
            inc: INC,
            sampler: false,
            pages: vec![64],
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        });

        let s0 = slot(shadow.as_ptr() as u64).unwrap();
        let s1 = slot(shadow.as_ptr() as u64 + SLOT as u64).unwrap();

        // Part 1: `resource_gone` arrives while `publish_with_ticket` holds `SLOT_WRITES` before
        // recording the resource in `NAMES`. It must wait for `SLOT_WRITES` and null the new slot.
        let res_a = 0xCAFE_3001usize;
        PAUSE_DST.store(GLOBAL_CPU + s0.index as u64 * INC as u64, Ordering::Release);
        let pub_thread = std::thread::spawn(move || {
            let ticket = capture_publish_ticket(res_a);
            publish_with_ticket(&s0, false, ticket);
        });
        entered.wait();

        let (gone_tx, gone_rx) = std::sync::mpsc::channel();
        let gone_thread = std::thread::spawn(move || {
            gone_tx.send(resource_gone(res_a)).unwrap();
        });
        assert!(
            gone_rx.recv_timeout(std::time::Duration::from_millis(60)).is_err(),
            "resource_gone must block on SLOT_WRITES instead of returning 0 early",
        );

        PAUSE_DST.store(0, Ordering::Release);
        leave.wait();
        pub_thread.join().unwrap();
        let nulled = gone_rx.recv().unwrap();
        gone_thread.join().unwrap();
        assert_eq!(nulled, 1, "serialized resource_gone must find and null the just-published slot");
        assert_eq!(named_by_index(s0.index), GONE);

        // Part 2: `publish_with_ticket` paused before `SLOT_WRITES` while `resource_gone` runs a
        // zero sweep; on resume it writes a null view directly and never copies the retired view.
        let res_b = 0xCAFE_3002usize;
        let ticket = capture_publish_ticket(res_b);
        assert_eq!(resource_gone(res_b), 0, "zero sweep when no view was published yet");
        CALLS.lock().unwrap().clear();
        publish_with_ticket(&s1, true, ticket);

        let calls = CALLS.lock().unwrap().clone();
        let dst_uav = GLOBAL_CPU + (s1.index + 1) as u64 * INC as u64;
        assert_eq!(named_by_index(s1.index + 1), GONE);
        assert!(
            !calls.iter().any(|&(_, dst, src)| dst == dst_uav && src < NULLS_CPU),
            "paused single-slot publish must never copy retired descriptor: {calls:x?}",
        );
        assert!(
            calls.iter().any(|&(n, dst, src)| {
                n == 1 && dst == dst_uav && src >= NULLS_CPU && ((src - NULLS_CPU) / INC as u64) % 2 == 1
            }),
            "paused UAV publish must write null UAV directly: {calls:x?}",
        );

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
}

/// Overlapping source and destination ranges in `publish_range` must resolve all source names
/// under `SLOT_WRITES` before mutating any destination slot in `NAMES` or writing descriptors.
#[test]
fn publish_range_overlapping_ranges_resolve_sources_before_writing_destinations() {
    const CHILD: &str = "UCL_TEST_PUBLISH_RANGE_OVERLAP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::publish_range_overlapping_ranges_resolve_sources_before_writing_destinations",
            CHILD,
            "publish_range overlapping ranges test",
        );
        return;
    }
    use std::ffi::c_void;

    const GLOBAL_CPU: u64 = 0x10_0000;
    const OWN_CPU: u64 = 0x30_0000;
    const NULLS_CPU: u64 = 0x90_0000;
    const INC: u32 = 32;

    static CALLS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        CALLS.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64));
    }

    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[24] = copy_simple as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut global_heap = Object { vt: vt.as_ptr() };
    let mut null_heap = Object { vt: vt.as_ptr() };
    let mut source_heap = Object { vt: vt.as_ptr() };
    let shadow = vec![0u8; (4 * SLOT) as usize];

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut device as *mut Object).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut Object).cast()),
            cpu: GLOBAL_CPU,
            gpu: 0x18_0000,
            inc: INC,
            cap: 4096,
            next: 128,
            free: Vec::new(),
            leases: PublishLeases::default(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw((&mut null_heap as *mut Object).cast()), NULLS_CPU)),
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 103,
            obj: &mut source_heap as *mut Object as usize,
            shadow: shadow.as_ptr() as usize,
            n: 4,
            pc_cpu: OWN_CPU,
            pc_gpu: 0,
            inc: INC,
            sampler: false,
            pages: vec![64],
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        });

        let slot_at = |k: u64| slot(shadow.as_ptr() as u64 + k * SLOT as u64).unwrap();
        let (s0, s1, s2) = (slot_at(0), slot_at(1), slot_at(2));
        let (res_a, res_x, res_dead, res_c) = (0xA100usize, 0xB200usize, 0xDEADusize, 0xC300usize);

        // Slot 1's SRV holds a live resource `res_x` (not `GONE`) while its UAV is `GONE`.
        // An interleaved resolve-then-note loop would overwrite slot 1's SRV with `res_a` before
        // resolving slot 1, seeing `cur (res_a) != pre_res (res_x)` and wrongly turning slot 2's
        // SRV into `GONE` instead of preserving `res_x`.
        publish(&s0, false, res_a);
        publish(&s1, false, res_x);
        publish(&s1, true, res_dead);
        publish(&s2, false, res_c);
        assert_eq!(resource_gone(res_dead), 1);
        assert_eq!((named_by_index(66), named_by_index(67)), (res_x, GONE));

        // Forward overlap: [slot 0, slot 1] -> [slot 1, slot 2].
        let forward = capture_copy_sources(&[Some(s0.index), Some(s1.index)]);
        CALLS.lock().unwrap().clear();
        publish_range(&s1, 2, &forward);
        drop(forward);

        assert_eq!(
            (named_by_index(66), named_by_index(67), named_by_index(68), named_by_index(69)),
            (res_a, 0, res_x, GONE),
            "forward overlap must resolve live slot 1 (`res_x`) and `GONE` UAV before writing slot 1",
        );
        let dst_gone = GLOBAL_CPU + 69 * INC as u64;
        let calls = CALLS.lock().unwrap().clone();
        assert!(
            !calls.iter().any(|&(n, dst, src)| {
                let end = dst + n as u64 * INC as u64;
                dst <= dst_gone && dst_gone < end && src < NULLS_CPU
            }),
            "GONE UAV in overlapping copy must not copy from title heap: {calls:x?}",
        );

        // Backward overlap: [slot 1, slot 2] -> [slot 0, slot 1].
        let backward = capture_copy_sources(&[Some(s1.index), Some(s2.index)]);
        publish_range(&s0, 2, &backward);
        drop(backward);
        assert_eq!(
            (named_by_index(64), named_by_index(65), named_by_index(66), named_by_index(67)),
            (res_a, 0, res_x, GONE),
            "backward overlap must resolve all source names before writing destinations",
        );

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
}

/// Keeping `CopySources` alive across the materialized-deferred republish (`republish_copied_srv`)
/// prevents a retirement of the placeholder between `publish_range` and the real-SRV overwrite
/// from resurrecting a dead descriptor in the shared heap.
#[test]
fn republish_copied_srv_preserves_null_after_retire_between_publish_range_and_direct_real() {
    const CHILD: &str = "UCL_TEST_REPUBLISH_COPIED_SRV_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::republish_copied_srv_preserves_null_after_retire_between_publish_range_and_direct_real",
            CHILD,
            "republish_copied_srv retirement test",
        );
        return;
    }
    use std::ffi::c_void;

    const GLOBAL_CPU: u64 = 0x10_0000;
    const OWN_CPU: u64 = 0x30_0000;
    const NULLS_CPU: u64 = 0x90_0000;
    const INC: u32 = 32;

    static CALLS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
    #[repr(C)]
    struct Object { vt: *const usize }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        CALLS.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64));
    }

    let mut vt = [0usize; 25];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    vt[24] = copy_simple as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut global_heap = Object { vt: vt.as_ptr() };
    let mut null_heap = Object { vt: vt.as_ptr() };
    let mut source_heap = Object { vt: vt.as_ptr() };
    let shadow = vec![0u8; (4 * SLOT) as usize];

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut device as *mut Object).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut Object).cast()),
            cpu: GLOBAL_CPU,
            gpu: 0x18_0000,
            inc: INC,
            cap: 4096,
            next: 128,
            free: Vec::new(),
            leases: PublishLeases::default(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw((&mut null_heap as *mut Object).cast()), NULLS_CPU)),
        });
        HEAPS.write().unwrap().push(Heap {
            generation: 104,
            obj: &mut source_heap as *mut Object as usize,
            shadow: shadow.as_ptr() as usize,
            n: 4,
            pc_cpu: OWN_CPU,
            pc_gpu: 0,
            inc: INC,
            sampler: false,
            pages: vec![64],
            own: Vec::new(),
            visible: true,
            memory: Memory::Uma,
        });

        let slot_at = |k: u64| slot(shadow.as_ptr() as u64 + k * SLOT as u64).unwrap();
        let (s0, d1, s2, d3) = (slot_at(0), slot_at(1), slot_at(2), slot_at(3));
        let placeholder = 0xCAFE_4001usize;
        publish(&s0, false, placeholder);

        // Case 1: T1 publishes the copied placeholder into `d1`, pauses before the materialized
        // real-SRV republish while holding `sources`, T2 retires `placeholder` (nulling `d1` and
        // marking it `GONE`), then T1 resumes `republish_copied_srv`. Both metadata and the
        // GPU-visible descriptor at `d1` must remain null (`GONE`), never copying `d1.pc_srv`.
        let (published_tx, published_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let sources = capture_copy_sources(&[Some(s0.index)]);
            publish_range(&d1, 1, &sources);
            published_tx.send(()).unwrap();
            resume_rx.recv().unwrap();
            republish_copied_srv(&d1, placeholder, &sources);
            drop(sources);
        });
        published_rx.recv().unwrap();
        assert_eq!(named_by_index(d1.index), placeholder);

        CALLS.lock().unwrap().clear();
        assert_eq!(resource_gone(placeholder), 2, "retiring placeholder must null both source and destination");
        assert_eq!(named_by_index(d1.index), GONE);
        let d1_srv = GLOBAL_CPU + d1.index as u64 * INC as u64;
        assert!(
            CALLS.lock().unwrap().iter().any(|&(n, dst, src)| n == 1 && dst == d1_srv && src >= NULLS_CPU),
            "resource_gone must write null SRV into d1",
        );

        CALLS.lock().unwrap().clear();
        resume_tx.send(()).unwrap();
        worker.join().unwrap();

        let after_calls = CALLS.lock().unwrap().clone();
        assert_eq!(named_by_index(d1.index), GONE, "republish_copied_srv must keep retired destination GONE");
        assert!(
            !after_calls.iter().any(|&(_, dst, src)| dst == d1_srv && src < NULLS_CPU),
            "republish_copied_srv must never overwrite nulled destination with real backing SRV: {after_calls:x?}",
        );

        // Case 2: live placeholder (not retired) republishes `d3.pc_srv` into the shared heap.
        let live_placeholder = 0xCAFE_4002usize;
        publish(&s2, false, live_placeholder);
        let live_sources = capture_copy_sources(&[Some(s2.index)]);
        publish_range(&d3, 1, &live_sources);
        CALLS.lock().unwrap().clear();
        republish_copied_srv(&d3, live_placeholder, &live_sources);
        let d3_srv = GLOBAL_CPU + d3.index as u64 * INC as u64;
        assert_eq!(named_by_index(d3.index), live_placeholder);
        assert!(
            CALLS.lock().unwrap().iter().any(|&(n, dst, src)| n == 1 && dst == d3_srv && src == d3.pc_srv),
            "live republish_copied_srv must copy materialized SRV into shared heap",
        );

        // Case 3: if another thread overwrote `d3` with a different live resource before
        // `republish_copied_srv`, do not clobber the new resource.
        let other_res = 0xCAFE_4003usize;
        publish(&d3, false, other_res);
        CALLS.lock().unwrap().clear();
        republish_copied_srv(&d3, live_placeholder, &live_sources);
        drop(live_sources);
        assert_eq!(named_by_index(d3.index), other_res);
        assert!(CALLS.lock().unwrap().is_empty(), "overwritten slot must not be clobbered by stale republish");

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
}


/// Every fresh chunk created by `cpu_pages::prepare` must have all `CHUNK_PAGES * PAGE_DESCRIPTORS`
/// descriptors populated with null SRV/UAV pairs (via `fill_nulls` when `GLOBAL.nulls` is present,
/// and via `null_views_in` otherwise) before any page enters `ready`, with `cpu_pages::PAGES` unlocked.
/// Recycled pages also fall back to `null_views_in` when `GLOBAL.nulls` is absent.
#[test]
fn own_prepare_fills_new_chunks_and_recycled_pages_with_null_views() {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    const CHILD: &str = "UCL_TEST_OWN_NULL_CHUNKS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::own_prepare_fills_new_chunks_and_recycled_pages_with_null_views",
            CHILD,
            "cpu_pages::prepare null chunk fill",
        );
        return;
    }

    const INC: u32 = 32;
    const NULLS_CPU: u64 = 0x5000_0000;
    const CHUNK0_CPU: u64 = 0x6000_0000;
    const CHUNK1_CPU: u64 = 0x7000_0000;
    const CHUNK_DESCS: usize = cpu_pages::TEST_CHUNK_DESCRIPTORS as usize;
    const PAGE_DESCS: usize = cpu_pages::TEST_PAGE_DESCRIPTORS as usize;
    const PAGE_BYTES: u64 = PAGE_DESCS as u64 * INC as u64;

    static NEXT_CHUNK: AtomicUsize = AtomicUsize::new(0);
    static UNLOCKED_IN_CALLS: AtomicBool = AtomicBool::new(true);
    static NOT_READY_DURING_FILL: AtomicBool = AtomicBool::new(true);
    static COPIES: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
    static DIRECT_VIEWS: Mutex<Vec<(bool, usize, u64)>> = Mutex::new(Vec::new());
    static CHUNK_HEAPS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static RECYCLED_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    fn page_of_addr(addr: u64) -> Option<u64> {
        let rec = RECYCLED_CPU.load(Ordering::SeqCst);
        if rec != 0 && addr >= rec && addr < rec + PAGE_BYTES {
            return Some(rec);
        }
        for base in [CHUNK0_CPU, CHUNK1_CPU] {
            if addr >= base && addr < base + CHUNK_DESCS as u64 * INC as u64 {
                return Some(base + ((addr - base) / PAGE_BYTES) * PAGE_BYTES);
            }
        }
        None
    }

    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
    }
    #[repr(C)]
    struct FakeHeap {
        vt: *const usize,
        cpu: u64,
    }

    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn panic_hook(_this: *mut c_void) {
        panic!("null initialization on an adopted device must bypass device hooks via orig_fn");
    }
    unsafe extern "system" fn heap_cpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
        *out = (*(this as *const FakeHeap)).cpu;
        out
    }
    unsafe extern "system" fn create_heap(
        _this: *mut c_void,
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        _iid: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> windows::core::HRESULT {
        UNLOCKED_IN_CALLS.fetch_and(cpu_pages::pages_unlocked_for_test(), Ordering::SeqCst);
        assert_eq!((*desc).NumDescriptors, cpu_pages::TEST_CHUNK_DESCRIPTORS);
        let idx = NEXT_CHUNK.fetch_add(1, Ordering::SeqCst);
        let ptr = CHUNK_HEAPS.lock().unwrap()[idx] as *mut c_void;
        *out = ptr;
        windows::core::HRESULT(0)
    }
    unsafe extern "system" fn create_srv(
        _this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        UNLOCKED_IN_CALLS.fetch_and(cpu_pages::pages_unlocked_for_test(), Ordering::SeqCst);
        if let Some(page) = page_of_addr(at.ptr as u64) {
            NOT_READY_DURING_FILL.fetch_and(cpu_pages::ready_contains_for_test(page) == Some(false), Ordering::SeqCst);
        }
        let d = &*desc;
        assert_eq!(d.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        DIRECT_VIEWS.lock().unwrap().push((false, res as usize, at.ptr as u64));
    }
    unsafe extern "system" fn create_uav(
        _this: *mut c_void,
        res: *mut c_void,
        counter: *mut c_void,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        UNLOCKED_IN_CALLS.fetch_and(cpu_pages::pages_unlocked_for_test(), Ordering::SeqCst);
        if let Some(page) = page_of_addr(at.ptr as u64) {
            NOT_READY_DURING_FILL.fetch_and(cpu_pages::ready_contains_for_test(page) == Some(false), Ordering::SeqCst);
        }
        assert!(counter.is_null());
        let d = &*desc;
        assert_eq!(d.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT);
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2D);
        DIRECT_VIEWS.lock().unwrap().push((true, res as usize, at.ptr as u64));
    }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        UNLOCKED_IN_CALLS.fetch_and(cpu_pages::pages_unlocked_for_test(), Ordering::SeqCst);
        if let Some(page) = page_of_addr(dst.ptr as u64) {
            NOT_READY_DURING_FILL.fetch_and(cpu_pages::ready_contains_for_test(page) == Some(false), Ordering::SeqCst);
        }
        COPIES.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64));
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[1] = retain as usize;
    orig_vt[2] = retain as usize;
    orig_vt[14] = create_heap as usize;
    orig_vt[18] = create_srv as usize;
    orig_vt[19] = create_uav as usize;
    orig_vt[24] = copy_simple as usize;

    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[2] = retain as usize;
    ext_vt[3] = retain as usize;
    ext_vt[1 + 14] = panic_hook as usize;
    ext_vt[1 + 18] = panic_hook as usize;
    ext_vt[1 + 19] = panic_hook as usize;
    ext_vt[1 + 24] = panic_hook as usize;

    let mut heap_vt = [0usize; 10];
    heap_vt[1] = retain as usize;
    heap_vt[2] = retain as usize;
    heap_vt[9] = heap_cpu_start as usize;

    let ext_ptr = unsafe { ext_vt.as_ptr().add(1) };
    super::super::real::register_test_ext_vtable(ext_ptr as usize);
    let mut dev_obj = FakeDev { vt: ext_ptr };
    let mut global_heap = FakeHeap { vt: heap_vt.as_ptr(), cpu: 0x1000_0000 };
    let mut null_heap = FakeHeap { vt: heap_vt.as_ptr(), cpu: NULLS_CPU };
    let mut chunk0 = FakeHeap { vt: heap_vt.as_ptr(), cpu: CHUNK0_CPU };
    let mut chunk1 = FakeHeap { vt: heap_vt.as_ptr(), cpu: CHUNK1_CPU };
    *CHUNK_HEAPS.lock().unwrap() = vec![
        &mut chunk0 as *mut FakeHeap as usize,
        &mut chunk1 as *mut FakeHeap as usize,
    ];

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut dev_obj as *mut FakeDev).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut FakeHeap).cast()),
            cpu: 0x1000_0000,
            gpu: 0x2000_0000,
            inc: INC,
            cap: 4096,
            next: 128,
            free: Vec::new(),
            leases: PublishLeases::default(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw((&mut null_heap as *mut FakeHeap).cast()), NULLS_CPU)),
        });

        // 1. Fresh chunk with `GLOBAL.nulls = Some`: every descriptor 0..CHUNK_DESCS must be
        //    copied from `NULLS_CPU` with preserved even-SRV / odd-UAV parity before entering `ready`.
        assert!(cpu_pages::prepare());
        let copies = COPIES.lock().unwrap().clone();
        let mut filled = vec![false; CHUNK_DESCS];
        for (n, dst, src) in copies {
            assert!(dst >= CHUNK0_CPU, "unexpected copy dst {dst:#x}");
            assert!(src >= NULLS_CPU, "unexpected copy src {src:#x}");
            let dst_off = ((dst - CHUNK0_CPU) / INC as u64) as usize;
            let src_off = ((src - NULLS_CPU) / INC as u64) as usize;
            assert_eq!(dst_off % 2, src_off % 2, "SRV/UAV parity mismatch at {dst_off}");
            for k in 0..n as usize {
                filled[dst_off + k] = true;
            }
        }
        assert!(
            filled.iter().all(|&ok| ok),
            "every descriptor in a new chunk must be initialized with null views",
        );
        assert!(DIRECT_VIEWS.lock().unwrap().is_empty());
        assert!(UNLOCKED_IN_CALLS.load(Ordering::SeqCst), "cpu_pages::PAGES must be unlocked during null fill");
        assert!(NOT_READY_DURING_FILL.load(Ordering::SeqCst), "new chunk pages must be filled before entering ready");

        // Take all pages of chunk 0; keep all but one alive, drop one into `used`.
        let mut held = Vec::new();
        for _ in 0..cpu_pages::TEST_CHUNK_PAGES {
            held.push(cpu_pages::take().expect("page from chunk 0"));
        }
        assert!(cpu_pages::take().is_none(), "chunk 0 ready pool exhausted");
        let recycled_cpu = held.pop().unwrap().cpu();
        RECYCLED_CPU.store(recycled_cpu, Ordering::SeqCst);

        // 2. Drop `GLOBAL.nulls` and refill: the recycled `used` page and chunk 1 must both be
        //    nulled via `orig_fn` #18/#19 before entering `ready` (never entering device hooks).
        GLOBAL.lock().unwrap().as_mut().unwrap().nulls = None;
        COPIES.lock().unwrap().clear();
        DIRECT_VIEWS.lock().unwrap().clear();
        assert!(cpu_pages::prepare());
        assert!(COPIES.lock().unwrap().is_empty(), "without GLOBAL.nulls, fallback writes directly");
        let direct = DIRECT_VIEWS.lock().unwrap().clone();
        let mut recycled_seen = vec![false; PAGE_DESCS];
        let mut chunk1_seen = vec![false; CHUNK_DESCS];
        for (is_uav, res, at) in direct {
            assert_eq!(res, 0, "fallback must write null resource descriptors");
            if at >= recycled_cpu && at < recycled_cpu + PAGE_DESCS as u64 * INC as u64 {
                let idx = ((at - recycled_cpu) / INC as u64) as usize;
                assert_eq!(is_uav, idx % 2 == 1, "recycled page descriptor parity at {idx}");
                recycled_seen[idx] = true;
            } else if at >= CHUNK1_CPU && at < CHUNK1_CPU + CHUNK_DESCS as u64 * INC as u64 {
                let idx = ((at - CHUNK1_CPU) / INC as u64) as usize;
                assert_eq!(is_uav, idx % 2 == 1, "chunk 1 descriptor parity at {idx}");
                chunk1_seen[idx] = true;
            } else {
                panic!("unexpected direct null view address {at:#x}");
            }
        }
        assert!(recycled_seen.iter().all(|&ok| ok), "recycled page must be filled when GLOBAL.nulls is None");
        assert!(chunk1_seen.iter().all(|&ok| ok), "new chunk must be filled when GLOBAL.nulls is None");
        assert!(UNLOCKED_IN_CALLS.load(Ordering::SeqCst), "cpu_pages::PAGES must stay unlocked during fallback");
        assert!(NOT_READY_DURING_FILL.load(Ordering::SeqCst), "recycled and new pages must be filled before entering ready");

        drop(held);
        cpu_pages::reset_for_test();
        *GLOBAL.lock().unwrap() = None;
    }
    super::super::real::unregister_test_ext_vtable(ext_ptr as usize);
}

/// On a real adopted D3D12 device (WARP), `cpu_pages::prepare` fills new chunks both with `GLOBAL.nulls`
/// and via the direct `null_views_in` fallback past UCL's device hooks without billing view hooks
/// or re-entering `dev_create_srv_x`/`dev_create_uav_checked_x`, and the prepared pages copy
/// cleanly into a shader-visible descriptor heap.
#[test]
fn own_prepare_and_null_views_in_work_on_adopted_warp_device() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    const CHILD: &str = "UCL_TEST_OWN_NULL_WARP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::own_prepare_and_null_views_in_work_on_adopted_warp_device",
            CHILD,
            "cpu_pages::prepare null views on adopted WARP device",
        );
        return;
    }
    std::env::set_var("UCL_LOOK_STATS", "2");
    assert!(super::super::write_watch_stats::deep(), "UCL_LOOK_STATS=2 must enable api_cost counting");
    let dev = unsafe {
        let mut dev: Option<ID3D12Device> = None;
        match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
            Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_ok() => dev.unwrap(),
            _ => crate::gpu::recomp::runner::child_skip("no WARP device"),
        }
    };
    unsafe {
        let view_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let view_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: cpu_pages::TEST_PAGE_DESCRIPTORS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let view_cpu = view_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        let null_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: NULL_BLOCK,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        let nulls_at = null_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        null_views_in(&dev, nulls_at, view_inc, NULL_BLOCK as u64);
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: dev.clone(),
            cpu: view_cpu,
            gpu: view_heap.GetGPUDescriptorHandleForHeapStart().ptr,
            heap: view_heap,
            inc: view_inc,
            cap: cpu_pages::TEST_PAGE_DESCRIPTORS,
            next: crate::gpu::recomp::MEM_NULL_STORE + 1,
            free: Vec::new(),
            retired: VecDeque::new(),
            nulls: Some((null_heap, nulls_at)),
            leases: PublishLeases::default(),
        });
        super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
        let view_calls = || crate::hle::api_cost::totals()[crate::hle::api_cost::Call::ViewDescriptor as usize].0;
        let before = view_calls();

        // Chunk 1 via `GLOBAL.nulls` (`fill_nulls` -> `orig_fn` #24).
        assert!(cpu_pages::prepare());
        assert_eq!(view_calls(), before, "fill_nulls on adopted device must not re-enter view hooks");
        let mut held = Vec::new();
        for _ in 0..cpu_pages::TEST_CHUNK_PAGES {
            held.push(cpu_pages::take().expect("page from chunk 1"));
        }
        copy_views(&dev, cpu_pages::TEST_PAGE_DESCRIPTORS, view_cpu, held[0].cpu());

        // Chunk 2 via direct `write_null_views` fallback on the adopted device (`orig_fn` #18/#19).
        GLOBAL.lock().unwrap().as_mut().unwrap().nulls = None;
        assert!(cpu_pages::prepare());
        assert_eq!(view_calls(), before, "null_views_in on adopted device must bypass CreateSRV/CreateUAV hooks via orig_fn");
        let page2 = cpu_pages::take().expect("page from chunk 2");
        assert_ne!(page2.cpu(), 0);
        copy_views(&dev, cpu_pages::TEST_PAGE_DESCRIPTORS, view_cpu, page2.cpu());

        drop((page2, held));
        cpu_pages::reset_for_test();
        *GLOBAL.lock().unwrap() = None;
    }
}

/// After `shared_heap()` initializes the shared descriptor heap (both with and without the
/// CPU-only null-view block), `MEM_NULL_LOAD` and `MEM_NULL_STORE` must retain raw-buffer null
/// UAV descriptors rather than being overwritten by Texture2D null descriptors during the
/// `MEM_HEAP_BASE..cap` fill.
#[test]
fn shared_heap_preserves_raw_buffer_null_window_uavs_after_initial_fill() {
    use std::ffi::c_void;
    const CHILD: &str = "UCL_TEST_SHARED_HEAP_NULL_WINDOW_ORDER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::shared_heap_preserves_raw_buffer_null_window_uavs_after_initial_fill",
            CHILD,
            "shared_heap null_window_views ordering",
        );
        return;
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DescKind {
        Unwritten,
        Tex2dNullSrv,
        Tex2dNullUav,
        RawBufferNullUav,
        Other,
    }

    const CAP: u32 = 64;
    const INC: u32 = 32;
    const SHARED_CPU: u64 = 0x1000_0000;
    const SHARED_GPU: u64 = 0x2000_0000;
    const NULLS_CPU: u64 = 0x4000_0000;

    static ALLOW_NULL_BLOCK: AtomicBool = AtomicBool::new(true);
    static SHARED_HEAP_PTR: AtomicUsize = AtomicUsize::new(0);
    static NULL_HEAP_PTR: AtomicUsize = AtomicUsize::new(0);
    static SHARED_SLOTS: Mutex<Vec<DescKind>> = Mutex::new(Vec::new());
    static NULL_BLOCK_SLOTS: Mutex<Vec<DescKind>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
    }
    #[repr(C)]
    struct FakeHeap {
        vt: *const usize,
        cpu: u64,
        gpu: u64,
    }

    fn slot_mut<'a>(
        shared: &'a mut [DescKind],
        nulls: &'a mut [DescKind],
        addr: u64,
    ) -> Option<&'a mut DescKind> {
        if addr >= SHARED_CPU && addr < SHARED_CPU + CAP as u64 * INC as u64 {
            let idx = ((addr - SHARED_CPU) / INC as u64) as usize;
            shared.get_mut(idx)
        } else if addr >= NULLS_CPU && addr < NULLS_CPU + NULL_BLOCK as u64 * INC as u64 {
            let idx = ((addr - NULLS_CPU) / INC as u64) as usize;
            nulls.get_mut(idx)
        } else {
            None
        }
    }

    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn check_feature(
        _this: *mut c_void,
        feature: D3D12_FEATURE,
        data: *mut c_void,
        size: u32,
    ) -> windows::core::HRESULT {
        if feature == D3D12_FEATURE_D3D12_OPTIONS19
            && size as usize >= std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS19>()
        {
            (*(data as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS19)).MaxViewDescriptorHeapSize = CAP;
            return windows::core::HRESULT(0);
        }
        windows::Win32::Foundation::E_FAIL
    }
    unsafe extern "system" fn create_heap(
        _this: *mut c_void,
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        _iid: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> windows::core::HRESULT {
        let d = &*desc;
        if d.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0 {
            *out = SHARED_HEAP_PTR.load(Ordering::Acquire) as *mut c_void;
            return windows::core::HRESULT(0);
        }
        if !ALLOW_NULL_BLOCK.load(Ordering::Acquire) {
            *out = std::ptr::null_mut();
            return windows::Win32::Foundation::E_OUTOFMEMORY;
        }
        *out = NULL_HEAP_PTR.load(Ordering::Acquire) as *mut c_void;
        windows::core::HRESULT(0)
    }
    unsafe extern "system" fn inc_size(_this: *mut c_void, _ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
        INC
    }
    unsafe extern "system" fn create_srv(
        _this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let kind = if res.is_null()
            && !desc.is_null()
            && (*desc).ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D
        {
            DescKind::Tex2dNullSrv
        } else {
            DescKind::Other
        };
        let mut s = SHARED_SLOTS.lock().unwrap();
        let mut n = NULL_BLOCK_SLOTS.lock().unwrap();
        if let Some(cell) = slot_mut(&mut s, &mut n, at.ptr as u64) {
            *cell = kind;
        }
    }
    unsafe extern "system" fn create_uav(
        _this: *mut c_void,
        res: *mut c_void,
        _counter: *mut c_void,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let kind = if res.is_null() && !desc.is_null() {
            let d = &*desc;
            if d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D {
                DescKind::Tex2dNullUav
            } else if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER
                && d.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS
                && (d.Anonymous.Buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0) != 0
            {
                DescKind::RawBufferNullUav
            } else {
                DescKind::Other
            }
        } else {
            DescKind::Other
        };
        let mut s = SHARED_SLOTS.lock().unwrap();
        let mut n = NULL_BLOCK_SLOTS.lock().unwrap();
        if let Some(cell) = slot_mut(&mut s, &mut n, at.ptr as u64) {
            *cell = kind;
        }
    }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        count: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        let mut s = SHARED_SLOTS.lock().unwrap();
        let n = NULL_BLOCK_SLOTS.lock().unwrap();
        let src_start = ((src.ptr as u64 - NULLS_CPU) / INC as u64) as usize;
        let dst_start = ((dst.ptr as u64 - SHARED_CPU) / INC as u64) as usize;
        for k in 0..count as usize {
            s[dst_start + k] = n[src_start + k];
        }
    }
    unsafe extern "system" fn heap_cpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
        *out = (*(this as *const FakeHeap)).cpu;
        out
    }
    unsafe extern "system" fn heap_gpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
        *out = (*(this as *const FakeHeap)).gpu;
        out
    }

    let mut dev_vt = [0usize; 25];
    dev_vt[1] = retain as usize;
    dev_vt[2] = retain as usize;
    dev_vt[13] = check_feature as usize;
    dev_vt[14] = create_heap as usize;
    dev_vt[15] = inc_size as usize;
    dev_vt[18] = create_srv as usize;
    dev_vt[19] = create_uav as usize;
    dev_vt[24] = copy_simple as usize;

    let mut heap_vt = [0usize; 11];
    heap_vt[1] = retain as usize;
    heap_vt[2] = retain as usize;
    heap_vt[9] = heap_cpu_start as usize;
    heap_vt[10] = heap_gpu_start as usize;

    let mut dev_obj = FakeDev { vt: dev_vt.as_ptr() };
    let mut shared_obj = FakeHeap { vt: heap_vt.as_ptr(), cpu: SHARED_CPU, gpu: SHARED_GPU };
    let mut null_obj = FakeHeap { vt: heap_vt.as_ptr(), cpu: NULLS_CPU, gpu: 0 };
    SHARED_HEAP_PTR.store(&mut shared_obj as *mut FakeHeap as usize, Ordering::Release);
    NULL_HEAP_PTR.store(&mut null_obj as *mut FakeHeap as usize, Ordering::Release);

    let load_idx = crate::gpu::recomp::MEM_NULL_LOAD as usize;
    let store_idx = crate::gpu::recomp::MEM_NULL_STORE as usize;
    let dev = unsafe { ID3D12Device::from_raw((&mut dev_obj as *mut FakeDev).cast()) };

    // 1. With CPU null block: `fill_nulls` fills `MEM_HEAP_BASE..CAP`, then `null_window_views`
    //    writes raw-buffer null UAVs at `MEM_NULL_LOAD` and `MEM_NULL_STORE` last.
    ALLOW_NULL_BLOCK.store(true, Ordering::Release);
    *SHARED_SLOTS.lock().unwrap() = vec![DescKind::Unwritten; CAP as usize];
    *NULL_BLOCK_SLOTS.lock().unwrap() = vec![DescKind::Unwritten; NULL_BLOCK as usize];
    assert!(unsafe { shared_heap(&dev) });
    {
        let slots = SHARED_SLOTS.lock().unwrap();
        assert_eq!(slots[load_idx], DescKind::RawBufferNullUav, "MEM_NULL_LOAD must end as a raw-buffer null UAV");
        assert_eq!(slots[store_idx], DescKind::RawBufferNullUav, "MEM_NULL_STORE must end as a raw-buffer null UAV");
        assert_eq!(slots[0], DescKind::Tex2dNullSrv);
        assert_eq!(slots[1], DescKind::Tex2dNullUav);
        assert_eq!(slots[store_idx + 1], DescKind::Tex2dNullSrv);
        assert_eq!(slots[store_idx + 2], DescKind::Tex2dNullUav);
    }
    *GLOBAL.lock().unwrap() = None;

    // 2. Without CPU null block: `write_null_views` fills `MEM_HEAP_BASE..CAP`, then
    //    `null_window_views` writes raw-buffer null UAVs at `MEM_NULL_LOAD` and `MEM_NULL_STORE`.
    ALLOW_NULL_BLOCK.store(false, Ordering::Release);
    *SHARED_SLOTS.lock().unwrap() = vec![DescKind::Unwritten; CAP as usize];
    assert!(unsafe { shared_heap(&dev) });
    {
        let slots = SHARED_SLOTS.lock().unwrap();
        assert_eq!(slots[load_idx], DescKind::RawBufferNullUav, "MEM_NULL_LOAD must be a raw-buffer null UAV without null block");
        assert_eq!(slots[store_idx], DescKind::RawBufferNullUav, "MEM_NULL_STORE must be a raw-buffer null UAV without null block");
        assert_eq!(slots[store_idx + 1], DescKind::Tex2dNullSrv);
        assert_eq!(slots[store_idx + 2], DescKind::Tex2dNullUav);
    }
    *GLOBAL.lock().unwrap() = None;
}

/// When `shared_heap` creates the shader-visible shared heap successfully but fails only the
/// CPU-only null-source block (`GLOBAL.nulls == None`), `shared_heap`, `resource_gone`,
/// `publish_with_ticket`, `publish_range_for_copy`, `republish_copied_srv`, `release_global`, and
/// `drain_global_retired` all write parity-correct native null SRV/UAV descriptors directly via
/// `orig_fn` (#18/#19) without re-entering device hooks, preserve raw-buffer null UAVs at
/// `MEM_NULL_LOAD`/`MEM_NULL_STORE`, and keep `NAMES` synchronized.
#[test]
fn shared_heap_without_null_block_writes_direct_nulls_on_retire_and_publish() {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU64};
    const CHILD: &str = "UCL_TEST_SHARED_NO_NULL_BLOCK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::shared_heap_without_null_block_writes_direct_nulls_on_retire_and_publish",
            CHILD,
            "shared heap direct null fallback without null source block",
        );
        return;
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum WriteKind {
        Tex2dSrv,
        Tex2dUav,
        RawBufferUav,
    }

    const INC: u32 = 32;
    const CAP: u32 = 1024;
    const SHARED_CPU: u64 = 0x5000_0000;
    const SHARED_GPU: u64 = 0x6000_0000;
    const TITLE_CPU: u64 = 0x7000_0000;

    static SHARED_HEAP_PTR: AtomicUsize = AtomicUsize::new(0);
    static DIRECT_WRITES: Mutex<Vec<(WriteKind, usize, u64)>> = Mutex::new(Vec::new());
    static COPIES: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
    static LOCKED_IN_RETIRE_WRITE: AtomicBool = AtomicBool::new(false);
    static FENCE_COMPLETED: AtomicU64 = AtomicU64::new(0);

    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
    }
    #[repr(C)]
    struct FakeHeap {
        vt: *const usize,
        cpu: u64,
        gpu: u64,
    }
    #[repr(C)]
    struct FakeFence {
        vt: *const usize,
    }

    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn panic_hook(_this: *mut c_void) {
        panic!("shared-heap null writes and copies must bypass adopted device hooks");
    }
    unsafe extern "system" fn check_feature_support(
        _this: *mut c_void,
        feature: D3D12_FEATURE,
        data: *mut c_void,
        _size: u32,
    ) -> windows::core::HRESULT {
        if feature == D3D12_FEATURE_D3D12_OPTIONS19 {
            (*(data as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS19)).MaxViewDescriptorHeapSize = CAP;
            return windows::core::HRESULT(0);
        }
        windows::Win32::Foundation::E_FAIL
    }
    unsafe extern "system" fn create_heap(
        _this: *mut c_void,
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        _iid: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> windows::core::HRESULT {
        let d = &*desc;
        if (d.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0) != 0 {
            *out = SHARED_HEAP_PTR.load(Ordering::SeqCst) as *mut c_void;
            return windows::core::HRESULT(0);
        }
        *out = std::ptr::null_mut();
        windows::Win32::Foundation::E_OUTOFMEMORY
    }
    unsafe extern "system" fn inc_size(_this: *mut c_void, _ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
        INC
    }
    unsafe extern "system" fn create_srv(
        _this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let d = &*desc;
        assert_eq!(d.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        if SLOT_WRITES.try_lock().is_err() {
            LOCKED_IN_RETIRE_WRITE.store(true, Ordering::SeqCst);
        }
        DIRECT_WRITES.lock().unwrap().push((WriteKind::Tex2dSrv, res as usize, at.ptr as u64));
    }
    unsafe extern "system" fn create_uav(
        _this: *mut c_void,
        res: *mut c_void,
        counter: *mut c_void,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        assert!(counter.is_null());
        let d = &*desc;
        let kind = if d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D {
            assert_eq!(d.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT);
            WriteKind::Tex2dUav
        } else if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER
            && d.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS
            && (d.Anonymous.Buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0) != 0
        {
            WriteKind::RawBufferUav
        } else {
            panic!("unexpected null UAV dimension {:?}", d.ViewDimension);
        };
        if SLOT_WRITES.try_lock().is_err() {
            LOCKED_IN_RETIRE_WRITE.store(true, Ordering::SeqCst);
        }
        DIRECT_WRITES.lock().unwrap().push((kind, res as usize, at.ptr as u64));
    }
    unsafe extern "system" fn copy_simple(
        _this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        COPIES.lock().unwrap().push((n, dst.ptr as u64, src.ptr as u64));
    }
    unsafe extern "system" fn heap_cpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
        *out = (*(this as *const FakeHeap)).cpu;
        out
    }
    unsafe extern "system" fn heap_gpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
        *out = (*(this as *const FakeHeap)).gpu;
        out
    }
    unsafe extern "system" fn fence_completed_val(_this: *mut c_void) -> u64 {
        FENCE_COMPLETED.load(Ordering::Acquire)
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[1] = retain as usize;
    orig_vt[2] = retain as usize;
    orig_vt[13] = check_feature_support as usize;
    orig_vt[14] = create_heap as usize;
    orig_vt[15] = inc_size as usize;
    orig_vt[18] = create_srv as usize;
    orig_vt[19] = create_uav as usize;
    orig_vt[24] = copy_simple as usize;

    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[2] = retain as usize;
    ext_vt[3] = retain as usize;
    ext_vt[1 + 13] = check_feature_support as usize;
    ext_vt[1 + 14] = create_heap as usize;
    ext_vt[1 + 15] = inc_size as usize;
    ext_vt[1 + 18] = panic_hook as usize;
    ext_vt[1 + 19] = panic_hook as usize;
    ext_vt[1 + 24] = panic_hook as usize;

    let mut heap_vt = [0usize; 11];
    heap_vt[1] = retain as usize;
    heap_vt[2] = retain as usize;
    heap_vt[9] = heap_cpu_start as usize;
    heap_vt[10] = heap_gpu_start as usize;

    let mut fence_vt = [0usize; 9];
    fence_vt[1] = retain as usize;
    fence_vt[2] = retain as usize;
    fence_vt[8] = fence_completed_val as usize;

    let ext_ptr = unsafe { ext_vt.as_ptr().add(1) };
    super::super::real::register_test_ext_vtable(ext_ptr as usize);
    let mut dev_obj = FakeDev { vt: ext_ptr };
    let mut shared_heap_obj = FakeHeap { vt: heap_vt.as_ptr(), cpu: SHARED_CPU, gpu: SHARED_GPU };
    let mut title_heap_obj = FakeHeap { vt: heap_vt.as_ptr(), cpu: TITLE_CPU, gpu: 0 };
    let mut pending_fence_obj = FakeFence { vt: fence_vt.as_ptr() };
    SHARED_HEAP_PTR.store(&mut shared_heap_obj as *mut FakeHeap as usize, Ordering::SeqCst);

    unsafe {
        let dev = ID3D12Device::from_raw((&mut dev_obj as *mut FakeDev).cast());
        assert!(shared_heap(&dev), "shared_heap must succeed even when CPU null-source block fails");
        assert!(
            GLOBAL.lock().unwrap().as_ref().unwrap().nulls.is_none(),
            "CPU-only null-source block creation must have failed in this mock",
        );

        // Track the FINAL descriptor kind written at every index 0..CAP.
        let mut final_kind: Vec<Option<WriteKind>> = vec![None; CAP as usize];
        for &(kind, res, at) in DIRECT_WRITES.lock().unwrap().iter() {
            assert_eq!(res, 0);
            let idx = ((at - SHARED_CPU) / INC as u64) as usize;
            final_kind[idx] = Some(kind);
        }
        let load_idx = crate::gpu::recomp::MEM_NULL_LOAD as usize;
        let store_idx = crate::gpu::recomp::MEM_NULL_STORE as usize;
        assert_eq!(final_kind[load_idx], Some(WriteKind::RawBufferUav), "MEM_NULL_LOAD must end as a raw-buffer null UAV");
        assert_eq!(final_kind[store_idx], Some(WriteKind::RawBufferUav), "MEM_NULL_STORE must end as a raw-buffer null UAV");
        for idx in 0..CAP as usize {
            if idx == load_idx || idx == store_idx {
                continue;
            }
            let want = if idx % 2 == 0 { WriteKind::Tex2dSrv } else { WriteKind::Tex2dUav };
            assert_eq!(final_kind[idx], Some(want), "final init descriptor kind at {idx}");
        }

        // Install a 4-slot console view heap backed by GLOBAL slots.
        let shadow = vec![0u8; 4 * SLOT as usize];
        let base_idx = {
            let mut g = GLOBAL.lock().unwrap();
            let s = g.as_mut().unwrap();
            let base = s.next;
            s.next += 8;
            base
        };
        let generation = NEXT_HEAP_GENERATION.fetch_add(1, Ordering::Relaxed);
        HEAPS.write().unwrap().push(Heap {
            generation,
            obj: &mut title_heap_obj as *mut FakeHeap as usize,
            shadow: shadow.as_ptr() as usize,
            n: 4,
            pc_cpu: TITLE_CPU,
            pc_gpu: 0,
            inc: INC,
            sampler: false,
            visible: true,
            pages: vec![base_idx],
            own: Vec::new(),
            memory: Memory::Title,
        });

        let slot0 = slot(shadow.as_ptr() as u64).expect("slot 0");
        let slot1 = slot(shadow.as_ptr() as u64 + SLOT as u64).expect("slot 1");
        let slot2 = slot(shadow.as_ptr() as u64 + 2 * SLOT as u64).expect("slot 2");
        assert_eq!(slot0.index % 2, 0, "SRV descriptor index must be even");

        // 1. Write live SRV (even) and UAV (odd) for RES_A, then destroy RES_A via `resource_gone`.
        const RES_A: usize = 0xAA00_1000;
        let t_srv = capture_publish_ticket(RES_A);
        publish_with_ticket(&slot0, false, t_srv);
        let t_uav = capture_publish_ticket(RES_A);
        publish_with_ticket(&slot0, true, t_uav);
        assert_eq!(names_of(&slot0), (RES_A, RES_A));

        DIRECT_WRITES.lock().unwrap().clear();
        LOCKED_IN_RETIRE_WRITE.store(false, Ordering::SeqCst);
        let nulled = resource_gone(RES_A);
        assert_eq!(nulled, 2, "resource_gone must null both SRV and UAV even when GLOBAL.nulls is None");
        assert_eq!(names_of(&slot0), (GONE, GONE));
        assert!(LOCKED_IN_RETIRE_WRITE.load(Ordering::SeqCst), "direct null write must run under SLOT_WRITES");
        let mut writes = DIRECT_WRITES.lock().unwrap().clone();
        writes.sort_by_key(|&(_, _, at)| at);
        assert_eq!(
            writes,
            vec![
                (WriteKind::Tex2dSrv, 0, SHARED_CPU + slot0.index as u64 * INC as u64),
                (WriteKind::Tex2dUav, 0, SHARED_CPU + (slot0.index + 1) as u64 * INC as u64),
            ],
            "resource_gone must write null SRV at even index and null UAV at odd index",
        );

        // 2. Retired single-slot publication (`publish_with_ticket`) for both SRV and UAV.
        const RES_B: usize = 0xBB00_2000;
        let t_srv_ret = capture_publish_ticket(RES_B);
        let t_uav_ret = capture_publish_ticket(RES_B);
        let _ = resource_gone(RES_B);
        DIRECT_WRITES.lock().unwrap().clear();
        COPIES.lock().unwrap().clear();
        publish_with_ticket(&slot1, false, t_srv_ret);
        publish_with_ticket(&slot1, true, t_uav_ret);
        assert!(COPIES.lock().unwrap().is_empty(), "retired publish_with_ticket must not copy live descriptor");
        assert_eq!(names_of(&slot1), (GONE, GONE));
        assert_eq!(
            *DIRECT_WRITES.lock().unwrap(),
            vec![
                (WriteKind::Tex2dSrv, 0, SHARED_CPU + slot1.index as u64 * INC as u64),
                (WriteKind::Tex2dUav, 0, SHARED_CPU + (slot1.index + 1) as u64 * INC as u64),
            ],
            "retired publish_with_ticket must directly write parity-correct null SRV and null UAV",
        );

        // 3. Retired range copy publication (`publish_range_for_copy`): capture live RES_C in slot1,
        //    retire RES_C before publishing copy to slot2 -> slot2 gets direct null SRV + null UAV.
        const RES_C: usize = 0xCC00_3000;
        let tc_s = capture_publish_ticket(RES_C);
        publish_with_ticket(&slot1, false, tc_s);
        let tc_u = capture_publish_ticket(RES_C);
        publish_with_ticket(&slot1, true, tc_u);
        let mut sources = capture_copy_sources(&[Some(slot1.index)]);
        assert_eq!(resource_gone(RES_C), 2);
        DIRECT_WRITES.lock().unwrap().clear();
        COPIES.lock().unwrap().clear();
        publish_range_for_copy(&slot2, 1, &mut sources, false);
        assert!(COPIES.lock().unwrap().is_empty(), "retired copy must not copy retired descriptors");
        assert_eq!(names_of(&slot2), (GONE, GONE));
        assert_eq!(
            *DIRECT_WRITES.lock().unwrap(),
            vec![
                (WriteKind::Tex2dSrv, 0, SHARED_CPU + slot2.index as u64 * INC as u64),
                (WriteKind::Tex2dUav, 0, SHARED_CPU + (slot2.index + 1) as u64 * INC as u64),
            ],
            "retired publish_range_for_copy must directly write null SRV and null UAV",
        );

        // 4. Retired `republish_copied_srv`: capture placeholder RES_D, publish to slot2, then retire
        //    RES_D before `republish_copied_srv` -> writes direct null SRV and sets NAMES to GONE.
        const RES_D: usize = 0xDD00_4000;
        let td_s = capture_publish_ticket(RES_D);
        publish_with_ticket(&slot1, false, td_s);
        let mut sources_d = capture_copy_sources(&[Some(slot1.index)]);
        publish_range_for_copy(&slot2, 1, &mut sources_d, true);
        assert_eq!(names_of(&slot2).0, RES_D);
        names().note(slot2.index, 0);
        let _ = resource_gone(RES_D);
        names().note(slot2.index, RES_D);
        DIRECT_WRITES.lock().unwrap().clear();
        COPIES.lock().unwrap().clear();
        republish_copied_srv(&slot2, RES_D, &sources_d);
        sources_d.release();
        assert!(COPIES.lock().unwrap().is_empty());
        assert_eq!(names_of(&slot2).0, GONE);
        assert_eq!(
            *DIRECT_WRITES.lock().unwrap(),
            vec![(WriteKind::Tex2dSrv, 0, SHARED_CPU + slot2.index as u64 * INC as u64)],
            "retired republish_copied_srv must directly write a null SRV",
        );

        // 5. `release_global` with no active queues nulls the range directly and clears NAMES.
        DIRECT_WRITES.lock().unwrap().clear();
        release_global(base_idx, 2);
        assert_eq!(names_of(&slot0), (0, 0));
        assert_eq!(
            *DIRECT_WRITES.lock().unwrap(),
            vec![
                (WriteKind::Tex2dSrv, 0, SHARED_CPU + base_idx as u64 * INC as u64),
                (WriteKind::Tex2dUav, 0, SHARED_CPU + (base_idx + 1) as u64 * INC as u64),
            ],
            "release_global must directly null released slots when GLOBAL.nulls is None",
        );

        // 6. Real `drain_global_retired` path with a pending fence and `GLOBAL.nulls == None`:
        //    no null writes or reuse before fence completion; parity-correct direct null writes,
        //    NAMES cleared, and range reusable after fence completion.
        let drain_start = base_idx + 2;
        for k in 0..4 {
            names().note(drain_start + k, 0xEE00_5000 + k as usize);
        }
        FENCE_COMPLETED.store(0, Ordering::Release);
        {
            let mut g = GLOBAL.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.retired.push_back(RetiredRange {
                first: drain_start,
                count: 4,
                marks: Some(vec![(ID3D12Fence::from_raw((&mut pending_fence_obj as *mut FakeFence).cast()), 1)]),
            });
            GLOBAL_RETIRED.store(true, Release);
        }
        DIRECT_WRITES.lock().unwrap().clear();
        assert!(!drain_global_retired(), "pending fence must hold retired range");
        assert!(DIRECT_WRITES.lock().unwrap().is_empty(), "pending retired range must not be nulled early");
        assert_eq!(names().name(drain_start), 0xEE00_5000);
        assert_ne!(reserve_global(4), Some(drain_start), "pending retired range must not be reused");

        FENCE_COMPLETED.store(1, Ordering::Release);
        assert!(drain_global_retired(), "completed fence must drain retired range");
        assert_eq!(
            *DIRECT_WRITES.lock().unwrap(),
            vec![
                (WriteKind::Tex2dSrv, 0, SHARED_CPU + drain_start as u64 * INC as u64),
                (WriteKind::Tex2dUav, 0, SHARED_CPU + (drain_start + 1) as u64 * INC as u64),
                (WriteKind::Tex2dSrv, 0, SHARED_CPU + (drain_start + 2) as u64 * INC as u64),
                (WriteKind::Tex2dUav, 0, SHARED_CPU + (drain_start + 3) as u64 * INC as u64),
            ],
            "drain_global_retired must write parity-correct direct nulls when GLOBAL.nulls is None",
        );
        for k in 0..4 {
            assert_eq!(names().name(drain_start + k), 0, "drain_global_retired must clear NAMES[{}]", drain_start + k);
        }
        assert_eq!(reserve_global(4), Some(drain_start), "drained range must return to free");

        HEAPS.write().unwrap().clear();
        *GLOBAL.lock().unwrap() = None;
    }
    super::super::real::unregister_test_ext_vtable(ext_ptr as usize);
}

/// When `own_pages()` is false (chunk allocation fails and no pages are ready), creating a shared
/// console CBV/SRV/UAV heap via `dev_create_descriptor_heap_x` allocates a full 2*N CPU-only PC
/// heap and fills all 2*N descriptors with parity-correct null SRV/UAV views:
/// 1. Same device with `GLOBAL.nulls = Some` -> `fill_nulls`.
/// 2. Same device with `GLOBAL.nulls = None` -> direct `orig_fn` #18/#19 writes.
/// 3. Different device B (different descriptor increment) while `GLOBAL` belongs to device A with
///    `GLOBAL.nulls = Some` -> direct `orig_fn` #18/#19 writes on B, zero cross-device copies.
#[test]
fn shared_heap_fallback_without_own_pages_fills_full_cpu_heap_with_nulls() {
    use std::ffi::c_void;
    const CHILD: &str = "UCL_TEST_DESC_HEAP_NO_OWN_PAGES_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::console_heap::tests::shared_heap_fallback_without_own_pages_fills_full_cpu_heap_with_nulls",
            CHILD,
            "dev_create_descriptor_heap_x null fill when own_pages is false",
        );
        return;
    }

    const INC_A: u32 = 32;
    const INC_B: u32 = 64;
    const NULLS_CPU: u64 = 0x4000_0000;
    const HEAP_A_CPU: u64 = 0x6000_0000;
    const HEAP_B_CPU: u64 = 0x7000_0000;
    const HEAP_C_CPU: u64 = 0x8000_0000;
    const SLOTS: u32 = 16;
    const PC_DESCS: u32 = SLOTS * 2;

    static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);
    static TITLE_HEAPS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static COPIES: Mutex<Vec<(usize, u32, u64, u64)>> = Mutex::new(Vec::new());
    static DIRECT_WRITES: Mutex<Vec<(usize, bool, usize, u64)>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
        inc: u32,
    }
    #[repr(C)]
    struct FakeHeap {
        vt: *const usize,
        cpu: u64,
    }

    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn panic_hook(_this: *mut c_void) {
        panic!("descriptor heap null fill must bypass adopted device hooks");
    }
    unsafe extern "system" fn create_heap(
        _this: *mut c_void,
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        _iid: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> windows::core::HRESULT {
        let d = &*desc;
        // Fail both full-chunk and 1-page emergency `cpu_pages::make_chunk` attempts so `own_pages()`
        // returns false; succeed for the title's 2*N heap.
        if d.NumDescriptors == cpu_pages::TEST_CHUNK_DESCRIPTORS
            || d.NumDescriptors == cpu_pages::TEST_PAGE_DESCRIPTORS
        {
            *out = std::ptr::null_mut();
            return windows::Win32::Foundation::E_OUTOFMEMORY;
        }
        assert_eq!(d.NumDescriptors, PC_DESCS, "fallback without own_pages must allocate 2*N descriptors");
        assert_eq!(d.Flags.0, D3D12_DESCRIPTOR_HEAP_FLAG_NONE.0, "shared title mirror must be CPU-only");
        let idx = NEXT_HEAP.fetch_add(1, Ordering::SeqCst);
        *out = TITLE_HEAPS.lock().unwrap()[idx] as *mut c_void;
        windows::core::HRESULT(0)
    }
    unsafe extern "system" fn inc_size(this: *mut c_void, _ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
        (*(this as *const FakeDev)).inc
    }
    unsafe extern "system" fn create_srv(
        this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let d = &*desc;
        assert_eq!(d.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        DIRECT_WRITES.lock().unwrap().push((this as usize, false, res as usize, at.ptr as u64));
    }
    unsafe extern "system" fn create_uav(
        this: *mut c_void,
        res: *mut c_void,
        counter: *mut c_void,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        assert!(counter.is_null());
        let d = &*desc;
        assert_eq!(d.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT);
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2D);
        DIRECT_WRITES.lock().unwrap().push((this as usize, true, res as usize, at.ptr as u64));
    }
    unsafe extern "system" fn copy_simple(
        this: *mut c_void,
        n: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        COPIES.lock().unwrap().push((this as usize, n, dst.ptr as u64, src.ptr as u64));
    }
    unsafe extern "system" fn heap_cpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
        *out = (*(this as *const FakeHeap)).cpu;
        out
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[1] = retain as usize;
    orig_vt[2] = retain as usize;
    orig_vt[14] = create_heap as usize;
    orig_vt[15] = inc_size as usize;
    orig_vt[18] = create_srv as usize;
    orig_vt[19] = create_uav as usize;
    orig_vt[24] = copy_simple as usize;

    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[2] = retain as usize;
    ext_vt[3] = retain as usize;
    ext_vt[1 + 14] = panic_hook as usize;
    ext_vt[1 + 15] = inc_size as usize;
    ext_vt[1 + 18] = panic_hook as usize;
    ext_vt[1 + 19] = panic_hook as usize;
    ext_vt[1 + 24] = panic_hook as usize;

    let mut heap_vt = [0usize; 11];
    heap_vt[0] = 0;
    heap_vt[2] = retain as usize;
    heap_vt[3] = retain as usize;
    heap_vt[1 + 9] = heap_cpu_start as usize;

    let dev_ext_ptr = unsafe { ext_vt.as_ptr().add(1) };
    let heap_ext_ptr = unsafe { heap_vt.as_ptr().add(1) };
    let _dev_class = super::super::real::test_device_class(orig_vt.as_ptr() as usize, dev_ext_ptr as usize);
    super::super::real::register_test_ext_vtable(heap_ext_ptr as usize);

    let mut dev_a_obj = FakeDev { vt: dev_ext_ptr, inc: INC_A };
    let mut dev_b_obj = FakeDev { vt: dev_ext_ptr, inc: INC_B };
    let mut global_heap = FakeHeap { vt: heap_ext_ptr, cpu: 0x1000_0000 };
    let mut null_heap = FakeHeap { vt: heap_ext_ptr, cpu: NULLS_CPU };
    let mut heap_a = FakeHeap { vt: heap_ext_ptr, cpu: HEAP_A_CPU };
    let mut heap_b = FakeHeap { vt: heap_ext_ptr, cpu: HEAP_B_CPU };
    let mut heap_c = FakeHeap { vt: heap_ext_ptr, cpu: HEAP_C_CPU };
    *TITLE_HEAPS.lock().unwrap() = vec![
        &mut heap_a as *mut FakeHeap as usize,
        &mut heap_b as *mut FakeHeap as usize,
        &mut heap_c as *mut FakeHeap as usize,
    ];

    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw((&mut dev_a_obj as *mut FakeDev).cast()),
            heap: ID3D12DescriptorHeap::from_raw((&mut global_heap as *mut FakeHeap).cast()),
            cpu: 0x1000_0000,
            gpu: 0x2000_0000,
            inc: INC_A,
            cap: 4096,
            next: 128,
            free: Vec::new(),
            leases: PublishLeases::default(),
            retired: VecDeque::new(),
            nulls: Some((ID3D12DescriptorHeap::from_raw((&mut null_heap as *mut FakeHeap).cast()), NULLS_CPU)),
        });

        let desc = [
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32,
            SLOTS,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32,
            0,
        ];
        let dev_a_raw = (&mut dev_a_obj as *mut FakeDev).cast::<c_void>();
        let dev_b_raw = (&mut dev_b_obj as *mut FakeDev).cast::<c_void>();

        // 1. Same device A with `GLOBAL.nulls = Some`: full 2*N CPU heap filled via `fill_nulls`.
        let mut out_a = std::ptr::null_mut();
        let hr = super::super::real::dev_create_descriptor_heap_x_for_test(
            dev_a_raw,
            &desc,
            (&ID3D12DescriptorHeap::IID as *const windows::core::GUID).cast(),
            &mut out_a,
        );
        assert_eq!(hr, 0);
        assert_eq!(out_a as usize, &mut heap_a as *mut FakeHeap as usize);
        let mut seen_a = vec![false; PC_DESCS as usize];
        for &(dev_ptr, n, dst, src) in COPIES.lock().unwrap().iter() {
            assert_eq!(dev_ptr, dev_a_raw as usize);
            let dst_off = ((dst - HEAP_A_CPU) / INC_A as u64) as usize;
            let src_off = ((src - NULLS_CPU) / INC_A as u64) as usize;
            assert_eq!(dst_off % 2, src_off % 2);
            for k in 0..n as usize {
                seen_a[dst_off + k] = true;
            }
        }
        assert!(seen_a.iter().all(|&ok| ok), "all 2*N descriptors must be nulled via fill_nulls when own_pages is false");
        assert!(DIRECT_WRITES.lock().unwrap().is_empty());

        // 2. Different device B while `GLOBAL` belongs to A with `GLOBAL.nulls = Some`:
        //    must NEVER copy from A's null block; B writes all 2*N descriptors directly with INC_B.
        COPIES.lock().unwrap().clear();
        DIRECT_WRITES.lock().unwrap().clear();
        let mut out_c = std::ptr::null_mut();
        let hr = super::super::real::dev_create_descriptor_heap_x_for_test(
            dev_b_raw,
            &desc,
            (&ID3D12DescriptorHeap::IID as *const windows::core::GUID).cast(),
            &mut out_c,
        );
        assert_eq!(hr, 0);
        assert_eq!(out_c as usize, &mut heap_b as *mut FakeHeap as usize);
        assert!(COPIES.lock().unwrap().is_empty(), "foreign device B must never copy from device A's GLOBAL.nulls");
        let mut seen_c = vec![false; PC_DESCS as usize];
        for &(dev_ptr, is_uav, res, at) in DIRECT_WRITES.lock().unwrap().iter() {
            assert_eq!(dev_ptr, dev_b_raw as usize, "null writes must run on device B");
            assert_eq!(res, 0);
            assert_eq!((at - HEAP_B_CPU) % INC_B as u64, 0, "device B must use its own descriptor increment");
            let idx = ((at - HEAP_B_CPU) / INC_B as u64) as usize;
            assert_eq!(is_uav, idx % 2 == 1, "cross-device direct null parity at {idx}");
            seen_c[idx] = true;
        }
        assert!(seen_c.iter().all(|&ok| ok), "device B must write all 2*N descriptors directly");

        // 3. Same device A with `GLOBAL.nulls = None`: full 2*N CPU heap filled via direct `orig_fn` #18/#19.
        GLOBAL.lock().unwrap().as_mut().unwrap().nulls = None;
        COPIES.lock().unwrap().clear();
        DIRECT_WRITES.lock().unwrap().clear();
        let mut out_b = std::ptr::null_mut();
        let hr = super::super::real::dev_create_descriptor_heap_x_for_test(
            dev_a_raw,
            &desc,
            (&ID3D12DescriptorHeap::IID as *const windows::core::GUID).cast(),
            &mut out_b,
        );
        assert_eq!(hr, 0);
        assert_eq!(out_b as usize, &mut heap_c as *mut FakeHeap as usize);
        let mut seen_b = vec![false; PC_DESCS as usize];
        for &(dev_ptr, is_uav, res, at) in DIRECT_WRITES.lock().unwrap().iter() {
            assert_eq!(dev_ptr, dev_a_raw as usize);
            assert_eq!(res, 0);
            let idx = ((at - HEAP_C_CPU) / INC_A as u64) as usize;
            assert_eq!(is_uav, idx % 2 == 1, "direct null descriptor parity at {idx}");
            seen_b[idx] = true;
        }
        assert!(seen_b.iter().all(|&ok| ok), "all 2*N descriptors must be nulled via direct writes when nulls is None");
        assert!(COPIES.lock().unwrap().is_empty());

        HEAPS.write().unwrap().clear();
        cpu_pages::reset_for_test();
        *GLOBAL.lock().unwrap() = None;
    }
    super::super::real::unregister_test_ext_vtable(heap_ext_ptr as usize);
    drop(_dev_class);
}

#[test]
fn peek_at_console_addr_returns_locked_when_heaps_mutex_is_held() {
    assert_eq!(peek_at_console_addr(0, 1), HeapPeekResult::NotInHeap);
    let _guard = HEAPS.write().unwrap_or_else(|e| e.into_inner());
    assert_eq!(peek_at_console_addr(0x1000, 1), HeapPeekResult::Locked);
    assert_eq!(peek_heap_identities(&[0x1000]), vec![None]);
}

#[test]
fn names_exact_live_count_across_note_overwrite_clear_and_claim() {
    let (a, b, c) = (0xA100usize, 0xB200usize, 0xC300usize);
    let n = Names::new(64);
    assert_eq!(n.live_count(0), 0);
    assert_eq!(n.live_count(GONE), 0);
    assert_eq!(n.live_count(a), 0);
    assert!(!n.has_candidates(a));

    assert_eq!(n.note(4, a), (0, a));
    assert_eq!(n.live_count(a), 1);
    assert!(n.has_candidates(a));
    // Re-noting identical value is a no-op.
    assert_eq!(n.note(4, a), (0, 0));
    assert_eq!(n.live_count(a), 1);

    assert_eq!(n.note(5, a), (0, a));
    assert_eq!(n.live_count(a), 2);
    // Overwrite slot 4 with `b` decrements `a` and increments `b`.
    assert_eq!(n.note(4, b), (a, b));
    assert_eq!((n.live_count(a), n.live_count(b)), (1, 1));
    // Overwrite final slot 5 with null removes `a` from `by` (`has_candidates(a) == false`).
    assert_eq!(n.note(5, 0), (a, 0));
    assert_eq!(n.live_count(a), 0);
    assert!(!n.has_candidates(a));

    // Range clear decrements every live slot and returns exact deltas when collecting.
    assert_eq!(n.note(10, c), (0, c));
    assert_eq!(n.note(11, c), (0, c));
    assert_eq!(n.live_count(c), 2);
    let deltas = n.clear_collecting(10, 12, true);
    assert_eq!(deltas, vec![(c, -1), (c, -1)]);
    assert_eq!(n.live_count(c), 0);
    assert!(!n.has_candidates(c));

    // Direct `claim` decrements live count and rejects repeat claim; overwriting `GONE` starts fresh.
    assert_eq!(n.note(14, b), (0, b));
    assert_eq!(n.live_count(b), 2);
    assert!(n.claim(14, b));
    assert!(!n.claim(14, b));
    assert_eq!(n.live_count(b), 1);
    assert_eq!(n.note(14, a), (0, a));
    assert_eq!(n.live_count(a), 1);

    let (live_b, slots_b) = n.take_candidates(b).expect("b still has slot 4");
    assert_eq!(live_b, 1);
    assert!(slots_b.contains(&4));
    assert_eq!(n.live_count(b), 0);
    assert!(!n.has_candidates(b));
}

#[test]
fn console_heap_names_wire_into_view_at_and_block_sweep_until_overwritten() {
    use crate::hle::d3d12x::real::{
        TestViewAtGuard, view_at_apply_srv_effects, view_at_release_active, view_at_sweep_at_with,
        view_at_test_entry_named_descs, view_at_test_entry_snapshot, view_at_test_insert_synthetic,
        view_at_test_remove_synthetic,
    };

    const IDX: u32 = 420_000;
    const RES: usize = 0x7900_4242;

    struct Cleanup;
    impl Drop for Cleanup {
        fn drop(&mut self) {
            {
                let _w = SLOT_WRITES.lock().unwrap_or_else(|e| e.into_inner());
                let (prev, next) = names().note(IDX, 0);
                notify_view_at_name_change(prev, next);
            }
            view_at_test_remove_synthetic(RES);
            super::super::vram::set_srv_tracking_for_test(false);
        }
    }

    let _vram_lock = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _va_guard = TestViewAtGuard::enable(5000, false);
    super::super::vram::set_srv_tracking_for_test(true);
    assert!(view_at_release_active());
    let _cleanup = Cleanup;

    view_at_test_insert_synthetic(RES, 1);
    {
        let _w = SLOT_WRITES.lock().unwrap();
        let (prev, next) = names().note(IDX, RES);
        notify_view_at_name_change(prev, next);
    }
    assert!(is_named(RES));
    assert_eq!(live_name_count(RES), 1);
    assert_eq!(view_at_test_entry_named_descs(RES), Some(1));

    // Simulate a buffer/CBV overwrite clearing TRACKED_SRVS (`live_descs -> 0`) while `NAMES[IDX]` keeps `RES`.
    view_at_apply_srv_effects(&[(RES, -1)], &[]);
    assert_eq!(view_at_test_entry_snapshot(RES).unwrap().0, 0);
    assert_eq!(view_at_test_entry_named_descs(RES), Some(1));

    // Even 60 s later, sweep must NOT release `RES` while `NAMES` still holds it.
    let mut swept = Vec::new();
    view_at_sweep_at_with(
        std::time::Instant::now() + std::time::Duration::from_secs(60),
        std::time::Duration::from_secs(5),
        |entries| swept.extend(entries.iter().map(|e| e.res)),
    );
    assert!(!swept.contains(&RES), "sweep must not release view-at resource still named in console_heap::NAMES");
    assert!(view_at_test_entry_snapshot(RES).is_some());

    // Overwriting `NAMES[IDX]` to 0 decrements `named_descs` to 0 so `RES` becomes sweepable after idle.
    {
        let _w = SLOT_WRITES.lock().unwrap();
        let (prev, next) = names().note(IDX, 0);
        notify_view_at_name_change(prev, next);
    }
    assert!(!is_named(RES));
    assert_eq!(view_at_test_entry_named_descs(RES), Some(0));

    // Must wait the full idle window AFTER NAMES cleared the slot.
    let mut swept_early = Vec::new();
    view_at_sweep_at_with(
        std::time::Instant::now() + std::time::Duration::from_secs(1),
        std::time::Duration::from_secs(5),
        |entries| swept_early.extend(entries.iter().map(|e| e.res)),
    );
    assert!(!swept_early.contains(&RES), "cleared NAMES slot must refresh last_hit for full idle window");

    let mut swept2 = Vec::new();
    view_at_sweep_at_with(
        std::time::Instant::now() + std::time::Duration::from_secs(60),
        std::time::Duration::from_secs(5),
        |entries| swept2.extend(entries.iter().map(|e| e.res)),
    );
    assert!(swept2.contains(&RES), "once NAMES clears the slot, idle view-at resource must sweep");
    assert!(view_at_test_entry_snapshot(RES).is_none());
}

#[test]
fn inc_desc_sweep_env_parsing_and_budget_boundaries() {
    assert!(inc_desc_sweep_enabled_for(None));
    assert!(inc_desc_sweep_enabled_for(Some("")));
    assert!(inc_desc_sweep_enabled_for(Some("1")));
    assert!(inc_desc_sweep_enabled_for(Some("true")));
    assert!(!inc_desc_sweep_enabled_for(Some("0")));
    assert!(!inc_desc_sweep_enabled_for(Some(" 0 ")));
    assert!(!inc_desc_sweep_enabled_for(Some("false")));
    assert!(!inc_desc_sweep_enabled_for(Some("OFF")));

    assert_eq!(incremental_sweep_budget(0, 0), 0);
    assert_eq!(incremental_sweep_budget(16, 0), 0);
    assert_eq!(incremental_sweep_budget(0, 5), 1);
    assert_eq!(incremental_sweep_budget(1, 5), 1);
    assert_eq!(incremental_sweep_budget(4, 5), 1);
    assert_eq!(incremental_sweep_budget(5, 5), 2);
    assert_eq!(incremental_sweep_budget(16, 10), 4);
    assert_eq!(incremental_sweep_budget(100, 3), 3);
}

#[test]
fn sweep_guard_prevents_reentrancy_and_resets_on_drop_and_panic() {
    let flag = AtomicBool::new(false);
    {
        let g1 = SweepGuard::try_acquire(&flag).expect("first acquire must succeed");
        assert!(flag.load(Acquire));
        assert!(SweepGuard::try_acquire(&flag).is_none(), "re-entrant acquire must not block or succeed");
        drop(g1);
    }
    assert!(!flag.load(Acquire));

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = SweepGuard::try_acquire(&flag).expect("acquire after drop must succeed");
        panic!("simulated sweep unwind");
    }));
    assert!(panicked.is_err());
    assert!(!flag.load(Acquire), "RAII Drop must clear AtomicBool guard on panic");
    assert!(SweepGuard::try_acquire(&flag).is_some());
}

#[test]
fn pop_ready_ranges_extracting_respects_budget_and_drops_refs_outside_lock() {
    use std::sync::Arc;
    struct DropProbe {
        lock: Arc<Mutex<()>>,
        dropped: Arc<AtomicUsize>,
        dropped_while_locked: Arc<AtomicBool>,
    }
    impl Drop for DropProbe {
        fn drop(&mut self) {
            if self.lock.try_lock().is_err() {
                self.dropped_while_locked.store(true, SeqCst);
            }
            self.dropped.fetch_add(1, SeqCst);
        }
    }

    let lock = Arc::new(Mutex::new(()));
    let dropped = Arc::new(AtomicUsize::new(0));
    let dropped_while_locked = Arc::new(AtomicBool::new(false));
    let mk_probe = || DropProbe {
        lock: Arc::clone(&lock),
        dropped: Arc::clone(&dropped),
        dropped_while_locked: Arc::clone(&dropped_while_locked),
    };

    let mut retired: VecDeque<RetiredRange<DropProbe>> = VecDeque::new();
    for i in 0..4u32 {
        retired.push_back(RetiredRange {
            first: i * 16,
            count: 16,
            marks: Some(vec![(mk_probe(), 1)]),
        });
    }

    // Pop at most 2 ranges while holding `lock`: COM/fence refs must be extracted, NOT dropped under lock.
    let (ready, extracted_marks) = {
        let _guard = lock.lock().unwrap();
        let res = pop_ready_ranges_extracting(&mut retired, Some(2), |_| 1);
        assert_eq!(dropped.load(SeqCst), 0, "extracted refs must not drop while lock is held");
        res
    };
    assert_eq!(ready, vec![(0, 16), (16, 16)]);
    assert_eq!(retired.len(), 2);
    drop(extracted_marks);
    assert_eq!(dropped.load(SeqCst), 2, "extracted refs must drop once outside lock");
    assert!(
        !dropped_while_locked.load(SeqCst),
        "no retired ref may ever drop while lock is held"
    );
}

#[test]
fn merge_release_in_place_partition_point_and_take_range_preserve_sorted_order() {
    let mut free = vec![(0u32, 10), (20, 10), (40, 10)];
    let mut next = 60u32;
    assert_eq!(take_range(&mut free, &mut next, 100, 10), Some(0));
    assert_eq!(free, vec![(20, 10), (40, 10)], "take_range must keep free sorted");

    // Non-touching insert at start, middle, and end.
    merge_release(&mut free, 0, 5);
    assert_eq!(free, vec![(0, 5), (20, 10), (40, 10)]);
    merge_release(&mut free, 32, 4);
    assert_eq!(free, vec![(0, 5), (20, 10), (32, 4), (40, 10)]);
    merge_release(&mut free, 55, 5);
    assert_eq!(free, vec![(0, 5), (20, 10), (32, 4), (40, 10), (55, 5)]);

    // Coalesce left, right, and bridge across multiple ranges in place.
    merge_release(&mut free, 5, 5);
    assert_eq!(free, vec![(0, 10), (20, 10), (32, 4), (40, 10), (55, 5)]);
    merge_release(&mut free, 30, 10);
    assert_eq!(free, vec![(0, 10), (20, 30), (55, 5)]);
    merge_release(&mut free, 0, 0);
    assert_eq!(free, vec![(0, 10), (20, 30), (55, 5)]);
}

#[test]
fn names_claim_after_take_deduplicates_and_preserves_overwritten_slots() {
    let n = Names::new(16);
    n.note(2, 0xAAA0);
    n.note(3, 0xAAA0);
    n.note(4, 0xAAA0);
    n.note(3, 0xBBB0); // overwritten by another resource
    n.note(2, 0xAAA0); // no-op duplicate
    let (live, mut cands) = n.take_candidates(0xAAA0).expect("must have candidates");
    assert_eq!(live, 2);
    cands.push(2); // inject duplicate candidate index
    let mut claimed: Vec<u32> = cands
        .into_iter()
        .filter(|&i| n.claim_after_take(i, 0xAAA0))
        .collect();
    claimed.sort_unstable();
    assert_eq!(claimed, vec![2, 4]);
    assert_eq!(n.name(2), GONE);
    assert_eq!(n.name(3), 0xBBB0, "overwritten slot must not be clobbered");
    assert_eq!(n.name(4), GONE);
    assert_eq!(n.live_count(0xAAA0), 0);
    assert_eq!(n.live_count(0xBBB0), 1);
}

#[test]
fn heaps_rwlock_allows_concurrent_readers_and_slot_fast_path_while_writer_excludes() {
    const CHILD: &str = "UCL_TEST_HEAPS_RWLOCK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::console_heap::tests::heaps_rwlock_allows_concurrent_readers_and_slot_fast_path_while_writer_excludes", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    const OBJ: usize = 0xDEAD_7700;
    const SHADOW: usize = 0x7700_0000;
    const GEN: u64 = 77_001;
    {
        let mut heaps = HEAPS.write().unwrap();
        heaps.push(Heap {
            generation: GEN,
            obj: OBJ,
            shadow: SHADOW,
            n: 4,
            pc_cpu: 0x8800_0000,
            pc_gpu: 0,
            inc: 32,
            sampler: false,
            pages: Vec::new(),
            own: Vec::new(),
            visible: false,
            memory: Memory::Uma,
        });
    }
    struct Cleanup(usize);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            HEAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|h| h.obj != self.0);
        }
    }
    let _cleanup = Cleanup(OBJ);

    // Hold a reader guard while a second thread acquires `HEAPS.read()` and runs `slot()`
    // read-fast-path concurrently; `try_write()` must fail until both readers release.
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b2 = std::sync::Arc::clone(&barrier);
    let r1 = HEAPS.read().unwrap();
    assert!(HEAPS.try_write().is_err(), "writer must be excluded while a reader holds HEAPS");
    let handle = std::thread::spawn(move || {
        let r2 = HEAPS.read().unwrap();
        assert_eq!(r2.iter().find(|h| h.obj == OBJ).map(|h| h.generation), Some(GEN));
        drop(r2);
        let s = slot(SHADOW as u64 + SLOT as u64).expect("mapped non-shared slot fast path");
        assert_eq!((s.generation, s.k, s.remaining, s.shared_srv), (GEN, 1, 3, 0));
        b2.wait();
    });
    barrier.wait();
    drop(r1);
    handle.join().unwrap();
    assert!(HEAPS.try_write().is_ok(), "writer must succeed once all readers drop");
}
