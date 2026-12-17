#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// A CPU-visible buffer that takes UAV access (a custom heap), mapped.
unsafe fn visible(dev: &ID3D12Device, bytes: u64) -> (ID3D12Resource, *mut u32) {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf).unwrap();
    let buf = buf.unwrap();
    let mut p: *mut c_void = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut p)).unwrap();
    (buf, p as *mut u32)
}

/// The pass writes the counts D3D12 takes into its slot: 72 512 × 1 × 1 folded into
/// 65 535 × 2 × 1 with 72 512 in io; 70 000 × 2 × 1 clamped with 0 in io; 300 × 4 × 2 as
/// it was; and no groups for counts that would still run more than a dispatch may have (the
/// bits of 1.0f in X; 65 535 × 65 535 × 16 once clamped).
#[test]
fn indirect_group_counts_are_folded_or_clamped_on_the_gpu() {
    use crate::gpu::recomp::runner;
    unsafe {
        let dev = match (runner::device(), crate::gpu::recomp::dxc::location()) {
            (Ok(d), Ok(_)) => d,
            _ => {
                runner::skip_test("no GPU or DXC");
                return;
            }
        };
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        // (65 535² would fold into exactly 65 535 rows, far more groups than a dispatch may
        // have; one more or u32::MAX would need 65 536 rows – clamped to one row, as
        // `bind::fold` does; 2^22 is the most that is folded)
        for (k, (args, want, io_want)) in [
            ([72_512u32, 1, 1], [65_535u32, 2, 1], 72_512u32),
            ([70_000, 2, 1], [65_535, 2, 1], 0),
            ([300, 4, 2], [300, 4, 2], 0),
            ([1 << 22, 1, 1], [65_535, 65, 1], 1 << 22),
            ([(1 << 22) + 65_536, 1, 1], [0, 0, 0], 0),
            ([65_535 * 65_535, 1, 1], [0, 0, 0], 0),
            ([0x3F80_0000, 1, 1], [0, 0, 0], 0),
            ([70_000, 70_000, 16], [0, 0, 0], 0),
            ([70_000, 70_000, 0], [65_535, 65_535, 0], 0),
            ([65_535 * 65_535 + 1, 1, 1], [65_535, 1, 1], 0),
            ([u32::MAX, 1, 1], [65_535, 1, 1], 0),
        ]
        .into_iter()
        .enumerate()
        {
            let (limit, groups) = super::super::bind::fold(args[0], args[1], args[2]);
            assert_eq!((groups, limit), (want, io_want), "{args:?}: the CPU's fold, which the GPU's must match");
            let (a, ap) = visible(&dev, 256);
            let (io, iop) = visible(&dev, 256);
            std::ptr::copy_nonoverlapping(args.as_ptr(), ap.add(16), 3);
            *iop = 0xDEAD;
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
            let (buf, off) = pass(&list, a.as_raw() as usize, 64, io.GetGPUVirtualAddress(), super::super::indirect_guard::max_groups()).expect("clamped");
            done(&list);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, k as u64 + 1).unwrap();
            let t = std::time::Instant::now();
            while fence.GetCompletedValue() < k as u64 + 1 {
                assert!(t.elapsed().as_secs() < 10, "the pass did not finish");
                std::thread::yield_now();
            }
            let c = get(&list).unwrap();
            assert_eq!(buf, c.buf.as_raw() as usize);
            let slot = c.cpu.add(off as usize / 4);
            let got = [*slot, *slot.add(1), *slot.add(2)];
            assert_eq!(got, want, "{args:?}");
            assert_eq!(*iop, io_want, "{args:?}: io");
        }
    }
}

/// `indirect_clamp::pass` must reject zero base VA with nonzero offset, VA overflow, and reads past buffer
/// width BEFORE calling `indirect_clamp::get` (verified via a mock `ID3D12GraphicsCommandList` whose
/// `GetDevice` slot traps any call that slips past validation, plus a positive control).
#[test]
fn pass_rejects_zero_va_overflow_and_past_width_before_clamp_setup() {
    use crate::gpu::recomp::runner;
    const CHILD: &str = "UCL_TEST_CLAMP_PASS_VALIDATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        runner::run_child_test(
            "hle::d3d12x::indirect_clamp::tests::pass_rejects_zero_va_overflow_and_past_width_before_clamp_setup",
            CHILD,
            "indirect_clamp::pass rejects zero VA, overflow, and past-width before indirect_clamp::get",
        );
        return;
    }

    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        va: u64,
        width: u64,
    }
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        reached_device: std::sync::atomic::AtomicBool,
    }
    unsafe extern "system" fn stub_get_desc(this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        let width = (*this.cast::<FakeRes>()).width;
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        });
        out
    }
    unsafe extern "system" fn stub_gpu_va(this: *mut c_void) -> u64 {
        (*this.cast::<FakeRes>()).va
    }
    unsafe extern "system" fn stub_list_get_device(this: *mut c_void, _riid: *const windows::core::GUID, out: *mut *mut c_void) -> i32 {
        (*this.cast::<FakeList>()).reached_device.store(true, Ordering::SeqCst);
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        0x8000_4005u32 as i32 // E_FAIL
    }

    let mut res_vt = [0usize; 16];
    res_vt[10] = stub_get_desc as usize;
    res_vt[11] = stub_gpu_va as usize;
    let mut list_vt = [0usize; 16];
    list_vt[7] = stub_list_get_device as usize;

    let mut valid_buf = FakeRes { vt: res_vt.as_ptr(), va: 0xABCD_0000, width: 0x200 };
    let mut zero_buf = FakeRes { vt: res_vt.as_ptr(), va: 0, width: 0x200 };
    let mut overflow_buf = FakeRes { vt: res_vt.as_ptr(), va: u64::MAX - 7, width: 0x200 };
    let mut fake_list = FakeList { vt: list_vt.as_ptr(), reached_device: std::sync::atomic::AtomicBool::new(false) };

    unsafe {
        let list_raw = (&mut fake_list as *mut FakeList).cast::<c_void>();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let valid_raw = (&mut valid_buf as *mut FakeRes) as usize;
        let zero_raw = (&mut zero_buf as *mut FakeRes) as usize;
        let overflow_raw = (&mut overflow_buf as *mut FakeRes) as usize;

        // 1. Zero base VA with nonzero `off`: must be rejected before `indirect_clamp::get`.
        assert!(pass(list, zero_raw, 0x40, 0x1000, 65535).is_none());
        assert!(!fake_list.reached_device.load(Ordering::SeqCst), "zero base VA + nonzero offset must not reach indirect_clamp::get");

        // 2. Overflowing `base_va + off`: must be rejected before `indirect_clamp::get`.
        assert!(pass(list, overflow_raw, 16, 0x1000, 65535).is_none());
        assert!(!fake_list.reached_device.load(Ordering::SeqCst), "VA overflow must not reach indirect_clamp::get");

        // 3. 12-byte dispatch record past buffer width (`0x200 - 8`): must be rejected before `indirect_clamp::get`.
        assert!(pass(list, valid_raw, 0x200 - 8, 0x1000, 65535).is_none());
        assert!(!fake_list.reached_device.load(Ordering::SeqCst), "past-width read must not reach indirect_clamp::get");

        // 4. Positive control (last, because `indirect_clamp::get` caches in `OnceLock`): valid input reaches `GetDevice`.
        assert!(pass(list, valid_raw, 0x40, 0x1000, 65535).is_none());
        assert!(fake_list.reached_device.load(Ordering::SeqCst), "valid arguments must pass validation and reach indirect_clamp::get");
    }
}

/// With `UCL_ENHANCED_BARRIERS=1` and `UCL_ENHANCED_TP_BUF_BARRIER=0` (default), `clamp`'s
/// post-dispatch and `done` barriers MUST emit zero `D3D12_BUFFER_BARRIER`s (using a
/// `D3D12_GLOBAL_BARRIER` + legacy transitions instead), while `UCL_ENHANCED_TP_BUF_BARRIER=1`
/// emits `D3D12_BUFFER_BARRIER` with zero legacy calls and `UCL_ENHANCED_BARRIERS=0` stays purely
/// legacy.
#[test]
fn clamp_barriers_enforce_zero_buffer_barriers_when_tp_buf_barrier_disabled() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};

    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no GPU for clamp barrier test");
        return;
    };

    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        legacy_barriers: AtomicUsize,
    }
    unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn fake_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn fake_resource_barrier(
        this: *mut c_void,
        n: u32,
        _: *const D3D12_RESOURCE_BARRIER,
    ) {
        (*(this as *const FakeList))
            .legacy_barriers
            .fetch_add(n as usize, Ordering::Relaxed);
    }

    let mut vt = [0usize; 64];
    vt[1] = fake_addref as usize;
    vt[2] = fake_release as usize;
    vt[8] = fake_get_type as usize;
    vt[26] = fake_resource_barrier as usize;
    let fake_list = FakeList {
        vt: vt.as_ptr(),
        legacy_barriers: AtomicUsize::new(0),
    };
    let list_raw = (&fake_list as *const FakeList) as *mut c_void;

    let recorded: Arc<Mutex<Vec<(D3D12_BARRIER_TYPE, u32)>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_cb = recorded.clone();
    let _spy = super::super::list_x::enhanced_barriers::set_barrier_spy_for_test(
        move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                out.push((g.Type, g.NumBarriers));
            }
            true
        },
    );
    let _on = super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(true));

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let (buf, _) = visible(&dev, 256);

        // 1. Enhanced Barriers ON + `UCL_ENHANCED_TP_BUF_BARRIER=0`:
        //    post-dispatch emits 1 GLOBAL + 1 legacy transition (0 BUFFER);
        //    done emits 0 enhanced + 1 legacy transition (0 BUFFER).
        {
            let _tp_off =
                super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                    Some(false),
                );
            emit_clamp_post_dispatch_barrier(list, &buf);
            emit_clamp_done_barrier(list, &buf);
            let ev = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                ev,
                vec![(D3D12_BARRIER_TYPE_GLOBAL, 1)],
                "tp_buf_barrier=0 must emit zero D3D12_BUFFER_BARRIERs in clamp (expected only GLOBAL), got {ev:?}"
            );
            assert_eq!(fake_list.legacy_barriers.swap(0, Ordering::Relaxed), 2);
        }

        // 2. Enhanced Barriers ON + `UCL_ENHANCED_TP_BUF_BARRIER=1`:
        //    post-dispatch emits [BUFFER(1), GLOBAL(1)]; done emits [BUFFER(1)]; 0 legacy calls.
        {
            let _tp_on =
                super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                    Some(true),
                );
            emit_clamp_post_dispatch_barrier(list, &buf);
            emit_clamp_done_barrier(list, &buf);
            let ev = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                ev,
                vec![
                    (D3D12_BARRIER_TYPE_BUFFER, 1),
                    (D3D12_BARRIER_TYPE_GLOBAL, 1),
                    (D3D12_BARRIER_TYPE_BUFFER, 1),
                ],
                "tp_buf_barrier=1 must emit BUFFER+GLOBAL post-dispatch and BUFFER on done"
            );
            assert_eq!(fake_list.legacy_barriers.swap(0, Ordering::Relaxed), 0);
        }

        // 3. Enhanced Barriers OFF: purely legacy (transition + UAV(NULL) post-dispatch, transition done).
        {
            drop(_on);
            let _off =
                super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
            emit_clamp_post_dispatch_barrier(list, &buf);
            emit_clamp_done_barrier(list, &buf);
            assert!(recorded.lock().unwrap().is_empty());
            assert_eq!(fake_list.legacy_barriers.swap(0, Ordering::Relaxed), 3);
        }
    }
}
