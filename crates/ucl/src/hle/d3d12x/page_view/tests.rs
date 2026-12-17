#![cfg(feature = "t-d3d12x-sparse")]
use super::fake::FakeViewMaker;
use super::*;

#[test]
fn decision_function_covers_all_switches() {
    assert!(should_enable_page_views(true, true, Some(1), true, false, false));
    // Off via env switch.
    assert!(!should_enable_page_views(false, true, Some(1), true, false, false));
    // Not running under Wine.
    assert!(!should_enable_page_views(true, false, Some(1), true, false, false));
    // Missing or wrong Wine QUERY ABI version.
    assert!(!should_enable_page_views(true, true, None, true, false, false));
    assert!(!should_enable_page_views(true, true, Some(0), true, false, false));
    assert!(!should_enable_page_views(true, true, Some(2), true, false, false));
    // Synchronous readback fallback (no `rbq`).
    assert!(!should_enable_page_views(true, true, Some(1), false, false, false));
    // Incompatible diagnostic switches.
    assert!(!should_enable_page_views(true, true, Some(1), true, true, false));
    assert!(!should_enable_page_views(true, true, Some(1), true, false, true));
}

#[test]
fn wine_maker_empty_batches_and_read_are_safe_on_host() {
    let mut maker = WineViewMaker::new();
    let mut offsets = vec![123];
    assert_eq!(maker.map(&[], &mut offsets), Ok(()));
    assert!(offsets.is_empty());

    let mut refused = vec![true];
    assert_eq!(maker.drop_views(&[], &mut refused), Ok(0));
    assert!(refused.is_empty());

    let src = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let mut out = [0u8; 8];
    assert!(!maker.read(0, &mut out));
    assert!(maker.read(src.as_ptr() as u64, &mut out));
    assert_eq!(out, src);

    // On non-Wine Windows, `QUERY` returns a non-zero NTSTATUS without crashing.
    if !crate::util::under_wine() {
        assert!(maker.query().is_err());
    }
}

#[test]
fn fake_counts_views_guards_drops_orphans_and_caps_at_127() {
    let mut page = vec![0xABu8; VIEW_TILE];
    page[0] = 0x12;
    page[VIEW_TILE - 1] = 0x34;
    let cpu = page.as_ptr() as usize;

    let (mut maker, ctrl) = FakeViewMaker::new();
    let mut offs = Vec::new();
    let mut refused = Vec::new();

    // Map the same CPU page twice at two distinct GPU addresses -> same offset, refcount 2.
    let (at1, at2) = (0x1_0000_0000u64, 0x1_0001_0000u64);
    maker
        .map(
            &[
                MapReq { cpu, at: at1, bytes: VIEW_TILE },
                MapReq { cpu, at: at2, bytes: VIEW_TILE },
            ],
            &mut offs,
        )
        .unwrap();
    assert_eq!(offs.len(), 2);
    assert!(offs[0] > 0 && offs[0] == offs[1]);
    let off = offs[0];
    assert_eq!(ctrl.count_of(off), 2);
    assert_eq!(ctrl.map_calls(), 1);
    assert_eq!(ctrl.map_requests_total(), 2);
    assert_eq!(
        maker.query().unwrap(),
        ViewInfo { version: 1, made: 8, dropped: 0, held_bytes: VIEW_TILE as u64, orphaned_bytes: 0 }
    );

    // Default `read` returns the CPU page's bytes; overrides take precedence.
    let mut buf = vec![0u8; VIEW_TILE];
    assert!(maker.read(at1, &mut buf));
    assert_eq!(buf[0], 0x12);
    assert_eq!(buf[VIEW_TILE - 1], 0x34);
    ctrl.set_read_override(at1, Some(vec![0xCDu8; VIEW_TILE]));
    assert!(maker.read(at1, &mut buf));
    assert!(buf.iter().all(|&b| b == 0xCD));
    ctrl.set_read_override(at1, None);
    assert!(!maker.read(at1, &mut buf));
    ctrl.clear_read_override(at1);

    // DROP with `guard_at = at1` while `at1` is still mapped -> refused, count stays 2.
    let n_ref = maker
        .drop_views(&[DropReq { guard_at: at1, offset: off, bytes: VIEW_TILE }], &mut refused)
        .unwrap();
    assert_eq!((n_ref, refused.as_slice(), ctrl.count_of(off)), (1, &[true][..], 2));

    // After `at1` unmaps, DROP with `guard_at = at1` succeeds (count 2 -> 1).
    ctrl.note_unmapped(at1);
    assert!(!maker.read(at1, &mut buf));
    let n_ref = maker
        .drop_views(&[DropReq { guard_at: at1, offset: off, bytes: VIEW_TILE }], &mut refused)
        .unwrap();
    assert_eq!((n_ref, refused.as_slice(), ctrl.count_of(off)), (0, &[false][..], 1));

    // Simulate CPU decommit while 1 view is still live -> offset becomes orphaned (`held_bytes`
    // and `orphaned_bytes` report 64 KiB in bytes, counting the page once).
    ctrl.decommit_cpu(cpu);
    assert_eq!(
        maker.query().unwrap(),
        ViewInfo {
            version: 1,
            made: 8,
            dropped: 4,
            held_bytes: VIEW_TILE as u64,
            orphaned_bytes: VIEW_TILE as u64,
        }
    );

    // Mapping `cpu` anew after decommit allocates a fresh offset (does not reuse orphaned one).
    maker
        .map(&[MapReq { cpu, at: at1, bytes: VIEW_TILE }], &mut offs)
        .unwrap();
    let off2 = offs[0];
    assert!(off2 >= 0 && off2 != off);
    assert_eq!(ctrl.count_of(off2), 1);

    // Unmap `at2` before dropping the last view of `off` with `guard_at = 0` -> drops `off` to
    // 0 and clears `orphaned_bytes`.
    ctrl.note_unmapped(at2);
    let n_ref = maker
        .drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut refused)
        .unwrap();
    assert_eq!((n_ref, refused.as_slice(), ctrl.count_of(off)), (0, &[false][..], 0));
    assert_eq!(maker.query().unwrap().orphaned_bytes, 0);

    // "Each page counted once": map a second page at two tiles, decommit while BOTH views are
    // live -> `held_bytes` and `orphaned_bytes` count that page once (64 KiB, not 128 KiB),
    // stay 64 KiB after the first drop, and return to 0 only after the second drop.
    let page2 = vec![0x77u8; VIEW_TILE];
    let cpu2 = page2.as_ptr() as usize;
    let (at3, at4) = (0x1_0002_0000u64, 0x1_0003_0000u64);
    maker
        .map(
            &[
                MapReq { cpu: cpu2, at: at3, bytes: VIEW_TILE },
                MapReq { cpu: cpu2, at: at4, bytes: VIEW_TILE },
            ],
            &mut offs,
        )
        .unwrap();
    let off_pair = offs[0];
    assert_eq!(offs[0], offs[1]);
    ctrl.decommit_cpu(cpu2);
    let info_both = maker.query().unwrap();
    assert_eq!(info_both.held_bytes, (2 * VIEW_TILE) as u64);
    assert_eq!(info_both.orphaned_bytes, VIEW_TILE as u64);
    ctrl.note_unmapped(at3);
    assert_eq!(
        maker.drop_views(&[DropReq { guard_at: at3, offset: off_pair, bytes: VIEW_TILE }], &mut refused),
        Ok(0)
    );
    let info_one = maker.query().unwrap();
    assert_eq!(info_one.held_bytes, (2 * VIEW_TILE) as u64);
    assert_eq!(info_one.orphaned_bytes, VIEW_TILE as u64);
    ctrl.note_unmapped(at4);
    assert_eq!(
        maker.drop_views(&[DropReq { guard_at: at4, offset: off_pair, bytes: VIEW_TILE }], &mut refused),
        Ok(0)
    );
    let info_done = maker.query().unwrap();
    assert_eq!(info_done.held_bytes, VIEW_TILE as u64);
    assert_eq!(info_done.orphaned_bytes, 0);

    // Dropping an already-zero offset is refused cleanly (not a panic).
    let n_ref = maker
        .drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut refused)
        .unwrap();
    assert_eq!((n_ref, refused.as_slice()), (1, &[true][..]));

    // Refusal cap at `MAX_VIEWS_PER_PAGE` (127): `off2` already has 1 view, so 126 more
    // succeed and the 128th returns `-1`.
    let batch: Vec<MapReq> = (0..MAX_VIEWS_PER_PAGE)
        .map(|i| MapReq { cpu, at: 0x2_0000_0000u64 + ((i + 1) * VIEW_TILE) as u64, bytes: VIEW_TILE })
        .collect();
    maker.map(&batch, &mut offs).unwrap();
    assert_eq!(offs.iter().filter(|&&o| o == off2).count(), MAX_VIEWS_PER_PAGE - 1);
    assert_eq!(offs[MAX_VIEWS_PER_PAGE - 1], -1);
    assert_eq!(ctrl.count_of(off2), MAX_VIEWS_PER_PAGE);
}

#[test]
#[should_panic(expected = "neither 0 nor an address")]
fn fake_panics_on_bogus_guard_address() {
    let page = vec![0u8; VIEW_TILE];
    let (mut maker, _) = FakeViewMaker::new();
    let mut offs = Vec::new();
    let mut refused = Vec::new();
    maker
        .map(&[MapReq { cpu: page.as_ptr() as usize, at: 0x1_0000_0000, bytes: VIEW_TILE }], &mut offs)
        .unwrap();
    let _ = maker.drop_views(
        &[DropReq { guard_at: 0x9_9999_0000, offset: offs[0], bytes: VIEW_TILE }],
        &mut refused,
    );
}

#[test]
fn fake_panics_on_unfinished_unmap_or_premature_drop_fence() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP device");
        }
        let dev = dev.expect("D3D12 device");
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
        let page = vec![0x5Au8; VIEW_TILE];
        let cpu = page.as_ptr() as usize;
        let at = 0x3_0000_0000u64;

        // 1) MAP at `at` while an unmap fence on `at` has not completed must panic.
        let (mut maker, ctrl) = FakeViewMaker::new();
        ctrl.note_unmap_queued(at, gate.clone(), 1);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut offs = Vec::new();
            let _ = maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs);
        }));
        assert!(res.is_err(), "expected panic on MAP with unfinished unmap");

        // Once the unmap fence reaches 1, MAP succeeds.
        let (mut maker, ctrl) = FakeViewMaker::new();
        ctrl.note_unmap_queued(at, gate.clone(), 1);
        gate.Signal(1).expect("signal 1");
        let mut offs = Vec::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        assert!(off > 0);

        // 2) DROP before the drop fence reaches 2 must panic.
        ctrl.note_unmapped(at);
        ctrl.note_drop_fence(off, gate.clone(), 2);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut refused = Vec::new();
            let _ = maker.drop_views(&[DropReq { guard_at: at, offset: off, bytes: VIEW_TILE }], &mut refused);
        }));
        assert!(res.is_err(), "expected panic on premature DROP before fence");

        // Once fence reaches 2, DROP succeeds.
        let (mut maker, ctrl) = FakeViewMaker::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off2 = offs[0];
        ctrl.note_unmapped(at);
        ctrl.note_drop_fence(off2, gate.clone(), 2);
        gate.Signal(2).expect("signal 2");
        let mut refused = Vec::new();
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: at, offset: off2, bytes: VIEW_TILE }], &mut refused),
            Ok(0)
        );
        assert_eq!(ctrl.count_of(off2), 0);

        // 3) Device-lost sentinel (`u64::MAX`) never counts as reached -> DROP panics.
        let (mut maker, ctrl) = FakeViewMaker::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off3 = offs[0];
        ctrl.note_unmapped(at);
        ctrl.note_drop_fence(off3, gate.clone(), u64::MAX);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut refused = Vec::new();
            let _ = maker.drop_views(&[DropReq { guard_at: at, offset: off3, bytes: VIEW_TILE }], &mut refused);
        }));
        assert!(res.is_err(), "expected panic on DROP with u64::MAX fence");
    }
}

#[test]
fn fake_gpu_backed_map_shows_cpu_bytes_on_reserved_buffer() {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    use windows::core::Interface;

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP device");
        }
        let dev = dev.expect("D3D12 device");

        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (2 * VIEW_TILE) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut reserved: Option<ID3D12Resource> = None;
        if dev
            .CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .is_err()
        {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        }
        let reserved = reserved.expect("reserved buffer");
        let res_va = reserved.GetGPUVirtualAddress();

        let (mut maker, ctrl) = FakeViewMaker::with_gpu(
            dev.clone(),
            vec![(res_va, (2 * VIEW_TILE) as u64, reserved.clone())],
        );

        // Prepare a 64 KiB CPU page with a distinct pattern and MAP it onto tile 1.
        let mut cpu_page = vec![0u32; VIEW_TILE / 4];
        for (i, w) in cpu_page.iter_mut().enumerate() {
            *w = 0x51A7_0000 ^ (i as u32).wrapping_mul(0x9E37_79B1);
        }
        let tile1_at = res_va + VIEW_TILE as u64;
        let mut offs = Vec::new();
        maker
            .map(
                &[MapReq { cpu: cpu_page.as_ptr() as usize, at: tile1_at, bytes: VIEW_TILE }],
                &mut offs,
            )
            .unwrap();
        let off = offs[0];
        assert!(off > 0);

        // Copy tile 1 of the reserved buffer to a readback buffer on a separate queue and check GPU bytes.
        let rb_queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("rb queue");
        let rb_alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("rb alloc");
        let rb_list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rb_alloc, None)
            .expect("rb list");
        let rb_desc = D3D12_RESOURCE_DESC { Width: VIEW_TILE as u64, ..buf_desc };
        let mut rb_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &rb_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb_buf,
        )
        .expect("readback buffer");
        let rb_buf = rb_buf.expect("readback buffer");
        rb_list.CopyBufferRegion(&rb_buf, 0, &reserved, VIEW_TILE as u64, VIEW_TILE as u64);
        rb_list.Close().expect("rb close");
        rb_queue.ExecuteCommandLists(&[Some(rb_list.cast::<ID3D12CommandList>().unwrap())]);

        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("rb fence");
        let event = CreateEventW(None, false, false, None).expect("rb event");
        super::super::real::native_queue_signal(&rb_queue, &fence, 1).expect("rb signal");
        if super::super::real::fence_completed(&fence) < 1 {
            fence.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            WaitForSingleObject(event, INFINITE);
        }
        let mut mapped: *mut c_void = std::ptr::null_mut();
        rb_buf.Map(0, None, Some(&mut mapped)).expect("rb map");
        let gpu_words = std::slice::from_raw_parts(mapped as *const u32, VIEW_TILE / 4);
        assert_eq!(gpu_words, cpu_page.as_slice(), "GPU tile 1 bytes did not match CPU page");
        rb_buf.Unmap(0, None);

        // Unmap tile 1 to NULL on `rb_queue`, record queued unmap behind fence 2, wait, then DROP.
        let coord = D3D12_TILED_RESOURCE_COORDINATE { X: 1, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NULL;
        let count = 1u32;
        super::super::real::send_tile_mapping(&rb_queue, || {
            rb_queue.UpdateTileMappings(
                &reserved,
                1,
                Some(&coord),
                Some(&region),
                None::<&ID3D12Heap>,
                1,
                Some(&flag),
                None,
                Some(&count),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        ctrl.note_unmap_queued(tile1_at, fence.clone(), 2);
        super::super::real::native_queue_signal(&rb_queue, &fence, 2).expect("unmap signal");
        if super::super::real::fence_completed(&fence) < 2 {
            fence.SetEventOnCompletion(2, event).expect("SetEventOnCompletion");
            WaitForSingleObject(event, INFINITE);
        }
        let _ = CloseHandle(event);

        let mut refused = Vec::new();
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: tile1_at, offset: off, bytes: VIEW_TILE }], &mut refused),
            Ok(0)
        );
        assert_eq!(ctrl.count_of(off), 0);
        assert_eq!(ctrl.info().held_bytes, 0);
    }
}

#[test]
#[should_panic(expected = "still mapped at")]
fn fake_panics_on_guard_zero_drop_of_last_mapped_view() {
    let page = vec![0x33u8; VIEW_TILE];
    let (mut maker, _) = FakeViewMaker::new();
    let mut offs = Vec::new();
    let mut refused = Vec::new();
    maker
        .map(&[MapReq { cpu: page.as_ptr() as usize, at: 0x1_0000_0000, bytes: VIEW_TILE }], &mut offs)
        .unwrap();
    let _ = maker.drop_views(&[DropReq { guard_at: 0, offset: offs[0], bytes: VIEW_TILE }], &mut refused);
}

#[test]
fn fake_accepts_guard_zero_under_younger_view() {
    let page = vec![0x44u8; VIEW_TILE];
    let cpu = page.as_ptr() as usize;
    let at = 0x1_0000_0000u64;
    let (mut maker, ctrl) = FakeViewMaker::new();
    let mut offs = Vec::new();
    let mut refused = Vec::new();

    maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
    let off = offs[0];
    ctrl.note_unmapped(at);
    maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
    assert_eq!(offs[0], off);
    assert_eq!(ctrl.count_of(off), 2);

    // Older record dropped with guard 0 while younger record stays mapped at `at`.
    assert_eq!(
        maker.drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut refused),
        Ok(0)
    );
    assert_eq!((refused.as_slice(), ctrl.count_of(off)), (&[false][..], 1));

    // Once the younger view unmaps, dropping it with guard `at` brings count to 0.
    ctrl.note_unmapped(at);
    assert_eq!(
        maker.drop_views(&[DropReq { guard_at: at, offset: off, bytes: VIEW_TILE }], &mut refused),
        Ok(0)
    );
    assert_eq!(ctrl.count_of(off), 0);
}

#[test]
fn fake_drops_older_record_while_younger_one_waits() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP device");
        }
        let dev = dev.expect("D3D12 device");
        let page = vec![0x66u8; VIEW_TILE];
        let cpu = page.as_ptr() as usize;
        let at = 0x4_0000_0000u64;

        // Part 1 + Part 2: batch 1 drops at gate=1 while batch 2 waits on gate=2; a second
        // drop before gate=2 panics.
        let gate1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate1");
        let (mut maker, ctrl) = FakeViewMaker::new();
        let mut offs = Vec::new();
        let mut refused = Vec::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        ctrl.note_unmapped(at);
        ctrl.note_drop_fences(off, vec![(gate1.clone(), 1)]);
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        assert_eq!(offs[0], off);
        assert_eq!(ctrl.count_of(off), 2);
        ctrl.note_unmap_queued(at, gate1.clone(), 2);
        ctrl.note_drop_fences(off, vec![(gate1.clone(), 2)]);

        gate1.Signal(1).expect("signal 1");
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut refused),
            Ok(0)
        );
        assert_eq!(ctrl.count_of(off), 1);

        let early = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ref2 = Vec::new();
            let _ = maker.drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut ref2);
        }));
        assert!(early.is_err(), "expected panic on premature drop of younger batch 2");

        // Part 3: after gate reaches 2, batch 2 drops cleanly with guard `at`.
        let gate2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate2");
        let (mut maker, ctrl) = FakeViewMaker::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        ctrl.note_unmapped(at);
        ctrl.note_drop_fences(off, vec![(gate2.clone(), 1)]);
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        ctrl.note_unmap_queued(at, gate2.clone(), 2);
        ctrl.note_drop_fences(off, vec![(gate2.clone(), 2)]);
        gate2.Signal(1).expect("signal 1");
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut refused),
            Ok(0)
        );
        gate2.Signal(2).expect("signal 2");
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: at, offset: off, bytes: VIEW_TILE }], &mut refused),
            Ok(0)
        );
        assert_eq!(ctrl.count_of(off), 0);

        // Part 4: younger view still live at `at`, older view waiting on gate=1 (at 0) ->
        // DROP with guard 0 panics (live + open == 2, rem == 1).
        let gate3: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate3");
        let (mut maker, ctrl) = FakeViewMaker::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        ctrl.note_unmapped(at);
        ctrl.note_drop_fences(off, vec![(gate3.clone(), 1)]);
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let early_live = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ref3 = Vec::new();
            let _ = maker.drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut ref3);
        }));
        assert!(early_live.is_err(), "expected panic when younger view is still live and older fence is unreached");

        // Part 5: unmap queued without drop fences still blocks guard-0 DROP until fence completes.
        let gate4: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate4");
        let (mut maker, ctrl) = FakeViewMaker::new();
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        ctrl.note_unmap_queued(at, gate4.clone(), 1);
        let early_unmap = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ref4 = Vec::new();
            let _ = maker.drop_views(&[DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE }], &mut ref4);
        }));
        assert!(early_unmap.is_err(), "expected panic on guard-0 DROP while unmap fence is unreached");

        // Part 6: a guard-refused DROP must not consume a reached fence group.
        let gate5: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).expect("gate5");
        let (mut maker, ctrl) = FakeViewMaker::new();
        let at2 = at + VIEW_TILE as u64;
        maker.map(&[MapReq { cpu, at, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        ctrl.note_drop_fences(off, vec![(gate5.clone(), 1)]);
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: at, offset: off, bytes: VIEW_TILE }], &mut refused),
            Ok(1)
        );
        maker.map(&[MapReq { cpu, at: at2, bytes: VIEW_TILE }], &mut offs).unwrap();
        ctrl.note_unmapped(at2);
        ctrl.note_drop_fences(off, vec![(gate5.clone(), 2)]);
        ctrl.note_unmapped(at);
        assert_eq!(
            maker.drop_views(&[DropReq { guard_at: at, offset: off, bytes: VIEW_TILE }], &mut refused),
            Ok(0)
        );
        assert_eq!(ctrl.count_of(off), 1);
    }
}

#[test]
fn wine_maker_builds_the_calls_wine_expects() {
    #[derive(Default)]
    struct Recorded {
        class: u32,
        count: usize,
        bytes: u32,
        ranges: Vec<(usize, usize)>,
        entries_in: Vec<(u64, i64)>,
        write_offsets: Vec<i64>,
        status: i32,
    }
    thread_local! {
        static REC: std::cell::RefCell<Recorded> = std::cell::RefCell::new(Recorded::default());
    }
    unsafe extern "system" fn mock_nt(
        process: isize,
        class: u32,
        count: usize,
        ranges: *const Range,
        info: *mut c_void,
        bytes: u32,
    ) -> i32 {
        assert_eq!(process, THIS_PROCESS);
        REC.with(|cell| {
            let mut r = cell.borrow_mut();
            r.class = class;
            r.count = count;
            r.bytes = bytes;
            r.ranges = std::slice::from_raw_parts(ranges, count)
                .iter()
                .map(|x| (x.address, x.bytes))
                .collect();
            let entries = std::slice::from_raw_parts_mut(info as *mut Entry, count);
            r.entries_in = entries.iter().map(|e| (e.at, e.offset)).collect();
            if r.status == 0 {
                for (e, &out_off) in entries.iter_mut().zip(&r.write_offsets) {
                    e.offset = out_off;
                }
            }
            r.status
        })
    }

    let mut maker = WineViewMaker::with_call(mock_nt);
    let mut offs = Vec::new();
    let mut refused = Vec::new();

    // 1) MAP with two requests: first succeeds with offset 0x40000, second refused (-1).
    REC.with(|c| {
        let mut r = c.borrow_mut();
        r.status = 0;
        r.write_offsets = vec![0x4_0000, -1];
    });
    let map_reqs = [
        MapReq { cpu: 0x1000_0000, at: 0x2_0000_0000, bytes: VIEW_TILE },
        MapReq { cpu: 0x1001_0000, at: 0x2_0001_0000, bytes: VIEW_TILE },
    ];
    assert_eq!(maker.map(&map_reqs, &mut offs), Ok(()));
    assert_eq!(offs, vec![0x4_0000, -1]);
    REC.with(|c| {
        let r = c.borrow();
        assert_eq!((r.class, r.count, r.bytes), (CLASS_MAP, 2, 32));
        assert_eq!(r.ranges, vec![(0x1000_0000, VIEW_TILE), (0x1001_0000, VIEW_TILE)]);
        assert_eq!(r.entries_in, vec![(0x2_0000_0000, -1), (0x2_0001_0000, -1)]);
    });

    // 2) DROP with two requests: first accepted (-1 out), second refused (keeps offset).
    REC.with(|c| {
        let mut r = c.borrow_mut();
        r.status = 0;
        r.write_offsets = vec![-1, 0x8_0000];
    });
    let drop_reqs = [
        DropReq { guard_at: 0x2_0000_0000, offset: 0x4_0000, bytes: VIEW_TILE },
        DropReq { guard_at: 0, offset: 0x8_0000, bytes: VIEW_TILE },
    ];
    assert_eq!(maker.drop_views(&drop_reqs, &mut refused), Ok(1));
    assert_eq!(refused, vec![false, true]);
    REC.with(|c| {
        let r = c.borrow();
        assert_eq!((r.class, r.count, r.bytes), (CLASS_DROP, 2, 32));
        assert_eq!(r.ranges, vec![(0x2_0000_0000, VIEW_TILE), (0, VIEW_TILE)]);
        assert_eq!(r.entries_in, vec![(0, 0x4_0000), (0, 0x8_0000)]);
    });

    // 3) Error NTSTATUS returns Err(status) and leaves output vectors empty.
    let err_status = 0xC000_000Du32 as i32;
    REC.with(|c| c.borrow_mut().status = err_status);
    assert_eq!(maker.map(&map_reqs, &mut offs), Err(err_status));
    assert!(offs.is_empty());
    assert_eq!(maker.drop_views(&drop_reqs, &mut refused), Err(err_status));
    assert!(refused.is_empty());
}

#[test]
fn wine_maker_read_neither_faults_nor_commits() {
    use windows_sys::Win32::System::Memory as mem;

    let maker = WineViewMaker::new();
    unsafe {
        let plain = mem::VirtualAlloc(std::ptr::null(), VIEW_TILE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let marked = mem::VirtualAlloc(std::ptr::null(), VIEW_TILE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(plain != 0 && marked != 0);
        crate::hle::kernelx::lazy::mark_sparse(marked, VIEW_TILE);
        assert!(crate::hle::kernelx::lazy::uncommitted(marked));

        let mut out = [0xAAu8; 64];
        assert!(!maker.read(plain as u64, &mut out), "read of reserved page must return false");
        assert!(!maker.read(marked as u64, &mut out), "read of lazy-marked page must return false");

        for addr in [plain, marked] {
            let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(mem::VirtualQuery(addr as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)), 0);
            assert_eq!(mbi.State, mem::MEM_RESERVE, "WineViewMaker::read committed reserved page {addr:#x}");
        }
        assert!(
            crate::hle::kernelx::lazy::uncommitted(marked),
            "WineViewMaker::read cleared lazy mark on {marked:#x}"
        );

        crate::hle::kernelx::lazy::unmark_sparse(marked, VIEW_TILE);
        assert_ne!(mem::VirtualFree(plain as *mut c_void, 0, mem::MEM_RELEASE), 0);
        assert_ne!(mem::VirtualFree(marked as *mut c_void, 0, mem::MEM_RELEASE), 0);
    }
}

#[test]
fn fake_records_maps_and_drops_with_guards() {
    let p1 = vec![0x11u8; VIEW_TILE];
    let p2 = vec![0x22u8; VIEW_TILE];
    let (c1, c2) = (p1.as_ptr() as usize, p2.as_ptr() as usize);
    let at = 0x5_0000_0000u64;

    let (mut maker, ctrl) = FakeViewMaker::new();
    let mut offs = Vec::new();
    let mut refused = Vec::new();
    maker.map(&[MapReq { cpu: c1, at, bytes: VIEW_TILE }], &mut offs).unwrap();
    let off1 = offs[0];
    ctrl.note_unmapped(at);
    maker.map(&[MapReq { cpu: c2, at, bytes: VIEW_TILE }], &mut offs).unwrap();
    let off2 = offs[0];
    assert_eq!(
        ctrl.take_maps(),
        vec![
            (MapReq { cpu: c1, at, bytes: VIEW_TILE }, off1),
            (MapReq { cpu: c2, at, bytes: VIEW_TILE }, off2),
        ]
    );
    assert!(ctrl.take_maps().is_empty());

    let req = DropReq { guard_at: at, offset: off1, bytes: VIEW_TILE };
    assert_eq!(maker.drop_views(&[req], &mut refused), Ok(0));
    assert_eq!(ctrl.take_drops(), vec![(req, false)]);
    assert_eq!(ctrl.count_of(off2), 1);

    // Fresh fake with guard 0 produces the same counters, distinguishable only via `take_drops`.
    let (mut maker2, ctrl2) = FakeViewMaker::new();
    maker2.map(&[MapReq { cpu: c1, at, bytes: VIEW_TILE }], &mut offs).unwrap();
    let off1b = offs[0];
    ctrl2.note_unmapped(at);
    maker2.map(&[MapReq { cpu: c2, at, bytes: VIEW_TILE }], &mut offs).unwrap();
    let req0 = DropReq { guard_at: 0, offset: off1b, bytes: VIEW_TILE };
    assert_eq!(maker2.drop_views(&[req0], &mut refused), Ok(0));
    assert_eq!(ctrl2.take_drops(), vec![(req0, false)]);
}

#[test]
fn fake_gpu_syncs_cpu_and_gpu_writes_and_keeps_second_map_intact() {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    use windows::core::Interface;

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP device");
        }
        let dev = dev.expect("D3D12 device");

        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (2 * VIEW_TILE) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut reserved: Option<ID3D12Resource> = None;
        if dev
            .CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .is_err()
        {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        }
        let reserved = reserved.expect("reserved buffer");
        let res_va = reserved.GetGPUVirtualAddress();
        let (at0, at1) = (res_va, res_va + VIEW_TILE as u64);

        let (mut maker, ctrl) = FakeViewMaker::with_gpu(
            dev.clone(),
            vec![(res_va, (2 * VIEW_TILE) as u64, reserved.clone())],
        );

        let q: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("queue");
        let alloc: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.Close().expect("close");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let event = CreateEventW(None, false, false, None).expect("event");
        let mut fv = 0u64;

        let tile_desc = D3D12_RESOURCE_DESC { Width: VIEW_TILE as u64, ..buf_desc };
        let mut rb_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tile_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb_buf,
        )
        .expect("rb");
        let rb_buf = rb_buf.expect("rb");
        let mut up_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tile_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up_buf,
        )
        .expect("up");
        let up_buf = up_buf.expect("up");

        let read_tile = |tile_idx: u64, fv: &mut u64| -> Vec<u8> {
            alloc.Reset().unwrap();
            list.Reset(&alloc, None).unwrap();
            list.CopyBufferRegion(&rb_buf, 0, &reserved, tile_idx * VIEW_TILE as u64, VIEW_TILE as u64);
            list.Close().unwrap();
            q.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            *fv += 1;
            super::super::real::native_queue_signal(&q, &fence, *fv).unwrap();
            if super::super::real::fence_completed(&fence) < *fv {
                fence.SetEventOnCompletion(*fv, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            rb_buf.Map(0, None, Some(&mut ptr)).unwrap();
            let out = std::slice::from_raw_parts(ptr as *const u8, VIEW_TILE).to_vec();
            rb_buf.Unmap(0, None);
            out
        };

        let write_tile = |tile_idx: u64, byte: u8, fv: &mut u64| {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            up_buf.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::write_bytes(ptr as *mut u8, byte, VIEW_TILE);
            up_buf.Unmap(0, None);
            alloc.Reset().unwrap();
            list.Reset(&alloc, None).unwrap();
            list.CopyBufferRegion(&reserved, tile_idx * VIEW_TILE as u64, &up_buf, 0, VIEW_TILE as u64);
            list.Close().unwrap();
            q.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            *fv += 1;
            super::super::real::native_queue_signal(&q, &fence, *fv).unwrap();
            if super::super::real::fence_completed(&fence) < *fv {
                fence.SetEventOnCompletion(*fv, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
        };

        let mut cpu_page = vec![0xAAu8; VIEW_TILE];
        let cpu = cpu_page.as_ptr() as usize;
        let mut offs = Vec::new();
        let mut refused = Vec::new();

        // 1) MAP at tile 0, write pattern B on CPU, call `cpu_to_gpu()`, verify tile 0 has B.
        maker.map(&[MapReq { cpu, at: at0, bytes: VIEW_TILE }], &mut offs).unwrap();
        let off = offs[0];
        cpu_page.fill(0xBB);
        ctrl.cpu_to_gpu();
        assert!(read_tile(0, &mut fv).iter().all(|&b| b == 0xBB));

        // 2) Write pattern C into tile 0 on GPU; MAP same page at tile 1 WITHOUT re-uploading
        //    old CPU bytes -> both tiles must read C.
        write_tile(0, 0xCC, &mut fv);
        maker.map(&[MapReq { cpu, at: at1, bytes: VIEW_TILE }], &mut offs).unwrap();
        assert_eq!(offs[0], off);
        assert!(read_tile(0, &mut fv).iter().all(|&b| b == 0xCC));
        assert!(read_tile(1, &mut fv).iter().all(|&b| b == 0xCC));

        // 3) `gpu_to_cpu()` copies C into the CPU page.
        ctrl.gpu_to_cpu();
        assert!(cpu_page.iter().all(|&b| b == 0xCC));

        // 4) Unmap both tiles while keeping both records; write D on CPU, call `cpu_to_gpu()`,
        //    re-MAP at tile 0 -> tile 0 must read D (covers non-mapped held offsets too).
        ctrl.note_unmapped(at0);
        ctrl.note_unmapped(at1);
        cpu_page.fill(0xDD);
        ctrl.cpu_to_gpu();
        maker.map(&[MapReq { cpu, at: at0, bytes: VIEW_TILE }], &mut offs).unwrap();
        assert_eq!(offs[0], off);
        assert!(read_tile(0, &mut fv).iter().all(|&b| b == 0xDD));

        // 5) Orphan the offset (`decommit_cpu`), write E on CPU, call `gpu_to_cpu()`: CPU page
        //    must keep E (orphaned tile must never overwrite new memory).
        ctrl.decommit_cpu(cpu);
        cpu_page.fill(0xEE);
        ctrl.gpu_to_cpu();
        assert!(cpu_page.iter().all(|&b| b == 0xEE));

        // Clean up all three references cleanly.
        ctrl.note_unmapped(at0);
        assert_eq!(
            maker.drop_views(
                &[
                    DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE },
                    DropReq { guard_at: 0, offset: off, bytes: VIEW_TILE },
                    DropReq { guard_at: at0, offset: off, bytes: VIEW_TILE },
                ],
                &mut refused
            ),
            Ok(0)
        );
        let _ = CloseHandle(event);
    }
}

#[test]
fn fake_gpu_wait_idle_times_out_when_queue_is_held() {
    use std::sync::mpsc;
    use std::time::Duration;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP device");
        }
        let dev = dev.expect("D3D12 device");

        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (2 * VIEW_TILE) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut reserved: Option<ID3D12Resource> = None;
        if dev
            .CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .is_err()
        {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        }
        let reserved = reserved.expect("reserved buffer");
        let res_va = reserved.GetGPUVirtualAddress();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");

        let (mut maker, ctrl) = FakeViewMaker::with_gpu(
            dev.clone(),
            vec![(res_va, (2 * VIEW_TILE) as u64, reserved.clone())],
        );
        ctrl.set_wait_limit_ms(200);
        ctrl.hold_queue(&gate, 1);

        let page = vec![0x42u8; VIEW_TILE];
        let cpu = page.as_ptr() as usize;
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _defer_off = super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let mut offs = Vec::new();
                let _ = maker.map(&[MapReq { cpu, at: res_va, bytes: VIEW_TILE }], &mut offs);
            }));
            let msg = res.err().map(|p| {
                p.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_default()
            });
            let _ = tx.send(msg);
        });

        let result = rx.recv_timeout(Duration::from_secs(5));
        let _ = gate.Signal(1);
        let _ = worker.join();
        let msg = result
            .expect("wait_idle should have timed out well before 5 s")
            .expect("expected timeout panic");
        assert!(
            msg.contains("wait_idle timed out")
                && msg.contains("the fake's queue is held")
                && msg.contains(&format!("{res_va:#x}")),
            "unexpected timeout panic message: {msg}"
        );
    }
}
