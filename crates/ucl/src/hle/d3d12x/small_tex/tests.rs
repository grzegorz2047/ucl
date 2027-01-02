#![cfg(feature = "t-d3d12x-vram")]
use super::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC};

/// Units go first fit and come back: a freed run is taken again, a run longer than any gap is not.
#[test]
fn units_are_taken_first_fit_and_given_back() {
    let mut u = Units::new();
    assert_eq!(u.take(1), Some((0, false)));
    assert_eq!(u.take(4), Some((1, false)));
    assert_eq!(u.take(1), Some((5, false)));
    u.give_dirty(1, 4);
    assert_eq!(u.take(2), Some((1, true)));
    assert_eq!(u.take(3), Some((6, false)), "the 2-unit gap left at 3 is too small");
    assert_eq!(u.take(2), Some((3, true)));
    let mut full = Units::new();
    assert_eq!(full.take(UNITS), Some((0, false)));
    assert_eq!(full.take(1), None);
    full.give_dirty(UNITS - 2, 2);
    assert_eq!(full.take(3), None);
    assert_eq!(full.take(2), Some((UNITS - 2, true)));
    // Rollback must not mark clean units dirty.
    let mut rb = Units::new();
    assert_eq!(rb.take(4), Some((0, false)));
    rb.give_rollback(0, 4);
    assert_eq!(rb.take(4), Some((0, false)));
}

/// What is known about a full heap changes no place: 20000 random takes and frees against a
/// plain walk, and a heap without room says so without one.
#[test]
fn units_go_where_a_plain_first_fit_puts_them() {
    let (mut u, mut plain, mut live) = (Units::new(), vec![false; UNITS], Vec::new());
    let (mut x, mut known) = (0x9E37_79B9_7F4A_7C15u64, 0);
    for step in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let n = 1 + (x >> 8) as usize % 16;
        if (x >> 20) % 8 < 5 {
            known += usize::from(n >= u.no_run);
            let want = (0..=UNITS - n).find(|&i| plain[i..i + n].iter().all(|&b| !b));
            assert_eq!(u.take(n).map(|(f, _)| f), want, "step {step}, {n} units");
            if let Some(i) = want {
                plain[i..i + n].fill(true);
                live.push((i, n));
            }
        } else if !live.is_empty() {
            let (i, n) = live.swap_remove((x >> 30) as usize % live.len());
            plain[i..i + n].fill(false);
            u.give_dirty(i, n);
        }
    }
    assert!(known > 500, "the heap was known to be full {known} times");
}

#[test]
fn small_textures_defaults_on_under_wine_and_honors_override() {
    assert!(!enabled_for(None, false));
    assert!(enabled_for(None, true));
    assert!(enabled_for(Some("1"), false));
    assert!(!enabled_for(Some("0"), true));
    assert!(!enabled_for(Some("off"), true));
}

#[test]
fn small_textures_defaults_on_for_low_vram_budget_and_honors_override() {
    const GIB: u64 = 1 << 30;
    assert!(!enabled_for_budget(None, false, None));
    assert!(!enabled_for_budget(None, false, Some(0)));
    assert!(!enabled_for_budget(None, false, Some(LOW_VRAM_BUDGET_BYTES)));
    assert!(!enabled_for_budget(None, false, Some(12 * GIB)));
    assert!(enabled_for_budget(None, false, Some(LOW_VRAM_BUDGET_BYTES - 1)));
    assert!(enabled_for_budget(None, false, Some(7 * GIB)));
    assert!(!enabled_for_budget(Some("0"), false, Some(7 * GIB)));
    assert!(!enabled_for_budget(Some("false"), false, Some(7 * GIB)));
    assert!(!enabled_for_budget(Some("off"), false, Some(7 * GIB)));
    assert!(enabled_for_budget(Some("1"), false, Some(16 * GIB)));
    assert!(enabled_for_budget(None, true, Some(16 * GIB)));
}

#[test]
fn pool_stays_available_while_a_heap_is_being_created() {
    const CHILD: &str = "UCL_TEST_SMALL_TEXTURE_HEAP_CREATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::small_tex::tests::pool_stays_available_while_a_heap_is_being_created",
            CHILD,
            "small textures release and reuse during heap creation",
        );
        return;
    }

    use std::sync::{mpsc, Arc, OnceLock};
    use std::time::Duration;

    #[repr(C)]
    struct MockHeap {
        vtable: *const usize,
        released: Arc<AtomicU64>,
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let heap = Box::from_raw(this.cast::<MockHeap>());
        let unlocked = POOL.try_lock().is_ok();
        heap.released.store(if unlocked { 1 } else { 2 }, Ordering::Relaxed);
        0
    }

    fn mock_heap(released: Arc<AtomicU64>) -> ID3D12Heap {
        // The pool only reads the raw handle and drops the owner.
        static VTABLE: OnceLock<[usize; 3]> = OnceLock::new();
        let vtable = VTABLE.get_or_init(|| [0, 0, release as usize]).as_ptr();
        let heap = Box::into_raw(Box::new(MockHeap { vtable, released }));
        unsafe { ID3D12Heap::from_raw(heap.cast()) }
    }

    // The test alone runs in this child, so neither the setting nor the pool leaks to other tests.
    std::env::set_var("UCL_SMALL_TEXTURES", "1");
    const DEVICE: usize = 1;
    const RESOURCE: usize = 2;
    let wait = Duration::from_secs(2);
    for retry in [false, true] {
        let existing = mock_heap(Arc::new(AtomicU64::new(0)));
        let existing_raw = existing.as_raw() as usize;
        let mut units = Units::new();
        assert_eq!(units.take(UNITS), Some((0, false)));
        *POOL.lock().unwrap() = Some(Pool {
            dev: DEVICE,
            heaps: vec![Some(PoolHeap { heap: existing, units, bytes: HEAP_BYTES, is_l0: false })],
            free_slots: Vec::new(),
            live: HashMap::from([(RESOURCE, LivePlacement { heap_idx: 0, first: 0, units: 1, title_key: RESOURCE, eager_1d3d: false, fmt: 0, width: 0, height: 0, mips: 0 })]),
            units_live: 1,
        });

        let (entered_tx, entered_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let candidate_released = Arc::new(AtomicU64::new(0));
        let released = candidate_released.clone();
        let creator = std::thread::spawn(move || {
            let mut attempts = 0;
            let mut reclaims = 0;
            let placed = take_units(
                DEVICE,
                1,
                || {
                    attempts += 1;
                    if retry && attempts == 1 {
                        return None;
                    }
                    let _ = entered_tx.send(());
                    resume_rx.recv_timeout(Duration::from_secs(10)).ok()?;
                    Some(mock_heap(released.clone()))
                },
                || reclaims += 1,
            );
            (placed, attempts, reclaims)
        });

        let entered = entered_rx.recv_timeout(wait);
        let (observed_tx, observed_rx) = mpsc::channel();
        let observer = std::thread::spawn(move || {
            let live_before = is_placed(RESOURCE);
            gone(RESOURCE);
            let _ = observed_tx.send((live_before, is_placed(RESOURCE), heap_bytes_for(DEVICE)));
        });
        let observed = observed_rx.recv_timeout(wait);
        let _ = resume_tx.send(());
        let (placed, attempts, reclaims) = creator.join().unwrap();
        observer.join().unwrap();

        let pool = POOL.lock().unwrap().take().unwrap();
        assert!(entered.is_ok(), "expected heap creation to start (retry: {retry})");
        assert_eq!(
            observed,
            Ok((true, false, HEAP_BYTES)),
            "placement checks, release and accounting must finish while heap creation is parked (retry: {retry})",
        );
        assert_eq!((attempts, reclaims), (1 + usize::from(retry), usize::from(retry)));
        assert_eq!(placed, Some((existing_raw, 0, 0)), "reuse the first fitting heap after the release");
        assert_eq!(pool.heaps.len(), 1);
        assert_eq!(pool.units_live, 0);
        assert_eq!(candidate_released.load(Ordering::Relaxed), 1, "drop the unused heap with POOL unlocked");
    }
}

fn tex(dim: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: dim,
        Alignment: 0,
        Width: w,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    }
}

/// The PC's rules decide: a tiny 1D or 2D sampled texture is placed on 4 KiB, a render target
/// or a texture over 64 KiB is not, and a buffer is never.
#[test]
fn only_textures_the_pc_places_on_4_kib_are_taken() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    }
    let dev = dev.unwrap();
    unsafe {
        // 256 texels of RGBA8: 1 KiB of texels, on a 4 KiB placement of the driver's size (8 KiB
        // on an RTX 5070 Ti with driver 610.74)
        let n = units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 256, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE));
        assert!(n.is_some_and(|n| (1..=16).contains(&n)), "{n:?}");
        // 64x64 RGBA8: 16 KiB
        let n = units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE));
        assert!(n.is_some_and(|n| (4..=16).contains(&n)), "{n:?}");
        assert_eq!(units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)), None);
        assert_eq!(units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE)), None);
        let mut buf = tex(D3D12_RESOURCE_DIMENSION_BUFFER, 4096, 1, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE);
        buf.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        assert_eq!(units_for(&dev, &buf), None);
    }
}

#[test]
fn pool_packs_fullest_partial_heap_first_and_reclaims_empty_heaps() {
    use std::sync::OnceLock;
    let _compact = super::super::vram::set_test_vram_compact_enabled(true);

    unsafe extern "system" fn noop_release(_this: *mut c_void) -> u32 {
        0
    }

    fn dummy_heap() -> ID3D12Heap {
        static VTABLE: OnceLock<[usize; 3]> = OnceLock::new();
        let vt = VTABLE.get_or_init(|| [0, 0, noop_release as usize]).as_ptr();
        let ptr = Box::into_raw(Box::new(vt));
        unsafe { ID3D12Heap::from_raw(ptr.cast()) }
    }

    let mut u0 = Units::new();
    let mut u1 = Units::new();
    let u2 = Units::new();
    assert_eq!(u0.take(10), Some((0, false))); // 10 used (partial)
    assert_eq!(u1.take(200), Some((0, false))); // 200 used (fuller partial)
    // u2 is completely empty (0 used)

    let mut pool = Pool {
        dev: 1,
        heaps: vec![
            Some(PoolHeap { heap: dummy_heap(), units: u0, bytes: HEAP_BYTES, is_l0: false }),
            Some(PoolHeap { heap: dummy_heap(), units: u1, bytes: HEAP_BYTES, is_l0: false }),
            Some(PoolHeap { heap: dummy_heap(), units: u2, bytes: HEAP_BYTES, is_l0: false }),
        ],
        free_slots: Vec::new(),
        live: HashMap::new(),
        units_live: 210,
    };

    // Must pack into fuller partial heap 1 (200 used) instead of nearly-empty heap 0 or empty heap 2.
    let (_, chosen_k, first, _) = pool.take(8).expect("takes from fuller partial heap");
    assert_eq!((chosen_k, first), (1, 200));

    // Freeing all units of heap 0 leaves only heaps 0 (empty) and 2 (empty); with keep_spare = 1,
    // reclaiming detaches one empty heap and keeps slot reuse intact.
    pool.heaps[0].as_mut().unwrap().units.give_dirty(0, 10);
    assert!(pool.heaps[0].as_ref().unwrap().units.is_empty());
    assert!(pool.heaps[2].as_ref().unwrap().units.is_empty());
    let mut detached = Vec::new();
    let mut kept = 0usize;
    for k in 0..pool.heaps.len() {
        if pool.heaps[k].as_ref().is_some_and(|ph| ph.units.is_empty()) {
            if kept < 1 {
                kept += 1;
            } else if let Some(ph) = pool.heaps[k].take() {
                pool.free_slots.push(k);
                detached.push(ph.heap);
            }
        }
    }
    assert_eq!(detached.len(), 1);
    assert_eq!(pool.heaps.iter().filter(|h| h.is_some()).count(), 2);
    // Slot 2 was freed and is reused on next push_heap without growing `heaps.len()`.
    let reused_slot = pool.push_heap(detached.pop().unwrap(), Units::new(), HEAP_BYTES, false);
    assert_eq!(reused_slot, 2);
    assert_eq!(pool.heaps.len(), 3);
    // Drop dummy heap boxes cleanly via leaked pointers avoided only when real D3D12 COM objects are used.
    std::mem::forget(pool);
}

#[test]
fn small_tex_l0_spill_eligibility_rejects_rt_ds_uav_buffers_and_respects_guards() {
    assert!(!parse_l0_spill_enabled(None));
    assert!(!parse_l0_spill_enabled(Some("")));
    assert!(!parse_l0_spill_enabled(Some("0")));
    assert!(!parse_l0_spill_enabled(Some("false")));
    assert!(!parse_l0_spill_enabled(Some("off")));
    assert!(!parse_l0_spill_enabled(Some("bogus")));
    assert!(parse_l0_spill_enabled(Some("1")));
    assert!(parse_l0_spill_enabled(Some("true")));
    assert!(parse_l0_spill_enabled(Some("on")));

    {
        let _off = set_test_l0_spill_enabled(false);
        assert!(!l0_spill_enabled());
        let _on = set_test_l0_spill_enabled(true);
        assert!(l0_spill_enabled());
    }

    let cold_2d = tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        64,
        64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let cold_1d = tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        256,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        D3D12_RESOURCE_FLAG_NONE,
    );
    assert!(is_cold_sampled_small_tex_desc(&cold_2d));
    assert!(is_cold_sampled_small_tex_desc(&cold_1d));

    // Reject RT, DS, UAV, MSAA, and buffers cleanly.
    for hot_flag in [
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ] {
        let hot = tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, hot_flag);
        assert!(!is_cold_sampled_small_tex_desc(&hot));
        assert!(!should_prefer_l0_heap(&hot, true, true, true, false, false, false));
    }
    let mut msaa = cold_2d;
    msaa.SampleDesc.Count = 4;
    assert!(!is_cold_sampled_small_tex_desc(&msaa));
    assert!(!should_prefer_l0_heap(&msaa, true, true, true, false, false, false));

    let mut buf = tex(
        D3D12_RESOURCE_DIMENSION_BUFFER,
        4096,
        1,
        windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        D3D12_RESOURCE_FLAG_NONE,
    );
    buf.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    assert!(!is_cold_sampled_small_tex_desc(&buf));
    assert!(!should_prefer_l0_heap(&buf, true, true, true, false, false, false));

    // Cold sampled texture prefers L0 ONLY when spill is opted in, local VRAM is under pressure,
    // the strict 1024 MiB / 92% host headroom gate holds, and host RAM, combined residency, and
    // non-local headroom all hold.
    assert!(should_prefer_l0_heap(&cold_2d, true, true, true, false, false, false));
    assert!(!should_prefer_l0_heap(&cold_2d, false, true, true, false, false, false), "toggle off");
    assert!(!should_prefer_l0_heap(&cold_2d, true, false, true, false, false, false), "no local pressure");
    assert!(!should_prefer_l0_heap(&cold_2d, true, true, false, false, false, false), "strict 1024 MiB / 92% host gate");
    assert!(!should_prefer_l0_heap(&cold_2d, true, true, true, true, false, false), "host phys low");
    assert!(!should_prefer_l0_heap(&cold_2d, true, true, true, false, true, false), "hard total pressure");
    assert!(!should_prefer_l0_heap(&cold_2d, true, true, true, false, false, true), "non-local headroom low");
}

#[test]
fn small_tex_l0_pool_tier_separation_accounting_and_reclaim_untrack() {
    const CHILD: &str = "UCL_TEST_SMALL_TEXTURE_L0_TIER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::small_tex::tests::small_tex_l0_pool_tier_separation_accounting_and_reclaim_untrack",
            CHILD,
            "small textures L0 tier separation, live_l0 accounting, and empty-heap reclaim",
        );
        return;
    }

    use std::sync::OnceLock;

    unsafe extern "system" fn noop_release(_this: *mut c_void) -> u32 {
        0
    }

    fn dummy_heap() -> ID3D12Heap {
        static VTABLE: OnceLock<[usize; 3]> = OnceLock::new();
        let vt = VTABLE.get_or_init(|| [0, 0, noop_release as usize]).as_ptr();
        let ptr = Box::into_raw(Box::new(vt));
        unsafe { ID3D12Heap::from_raw(ptr.cast()) }
    }

    std::env::set_var("UCL_SMALL_TEXTURES", "1");
    let _compact = super::super::vram::set_test_vram_compact_enabled(true);
    let _budget = super::super::vram::set_test_local_budget(Some(5000 << 20), None);
    super::super::vram::reset_global_local_budget_for_test();

    const DEV: usize = 0x5555;
    let l1_h = dummy_heap();
    let l1_raw = l1_h.as_raw() as usize;
    let mut l1_u = Units::new();
    assert_eq!(l1_u.take(4), Some((0, false)));

    *POOL.lock().unwrap() = Some(Pool {
        dev: DEV,
        heaps: vec![Some(PoolHeap { heap: l1_h, units: l1_u, bytes: HEAP_BYTES, is_l0: false })],
        free_slots: Vec::new(),
        live: HashMap::new(),
        units_live: 4,
    });
    assert_eq!(heap_bytes_for(DEV), HEAP_BYTES);
    assert_eq!(l0_heap_bytes_for(DEV), 0);

    // Under local pressure (`prefer_l0 = true`), installing a new 4 MiB L0 heap keeps L1 bytes
    // unchanged and separates L0 accounting cleanly.
    let (l0_raw, l0_idx, l0_first, installed_l0) = take_units_with_tier(
        DEV,
        8,
        true,
        |want_l0| {
            assert!(want_l0);
            Some((dummy_heap(), true))
        },
        || panic!("must not reclaim when L0 creation succeeds"),
    )
    .expect("L0 placement");
    assert_eq!((l0_idx, l0_first), (1, 0));
    assert_eq!(installed_l0, Some(l0_raw));
    assert_ne!(l0_raw, l1_raw);
    super::super::vram::track_small_tex_l0_resource(l0_raw, HEAP_BYTES);
    assert_eq!(heap_bytes_for(DEV), HEAP_BYTES, "L0 heap must not inflate L1 Video heap bytes");
    assert_eq!(l0_heap_bytes_for(DEV), HEAP_BYTES);
    assert_eq!(super::super::vram::small_tex_live_l0_bytes(), HEAP_BYTES);
    assert_eq!(super::super::vram::live_l0_bytes(), 0, "small_tex L0 heap must not consume deferred soft-L0 quota");

    // Subsequent pressure placement packs into the existing L0 heap (0 new heap allocs).
    let (reused_raw, reused_idx, reused_first, newly_made) = take_units_with_tier(
        DEV,
        4,
        true,
        |_| panic!("must reuse existing L0 heap"),
        || panic!("must not reclaim"),
    )
    .expect("pack into existing L0 heap");
    assert_eq!((reused_raw, reused_idx, reused_first, newly_made), (l0_raw, 1, 8, None));

    // Fill the remaining L0 heap units so the next pressure placement must ask for a new L0 heap,
    // and verify that withholding L0 (e.g. soft-L0 cap or host RAM floor) falls back cleanly to
    // existing L1 heap space at zero new VRAM cost.
    let (fb_raw, fb_idx, fb_first, fb_new_l0) = take_units_with_tier(
        DEV,
        2,
        true,
        |_| panic!("existing L0 heap still has room"),
        || panic!("must not reclaim"),
    )
    .expect("takes remaining L0 units");
    assert_eq!((fb_raw, fb_idx, fb_first, fb_new_l0), (l0_raw, 1, 12, None));
    {
        let mut g = POOL.lock().unwrap();
        let l0_units = &mut g.as_mut().unwrap().heaps[1].as_mut().unwrap().units;
        assert_eq!(l0_units.take(UNITS - 14), Some((14, false)));
    }
    let (fb2_raw, fb2_idx, fb2_first, fb2_new_l0) = take_units_with_tier(
        DEV,
        2,
        true,
        |want_l0| {
            assert!(want_l0);
            None
        },
        || panic!("existing L1 heap has room; must not reclaim"),
    )
    .expect("withheld L0 falls back to existing L1 heap");
    assert_eq!((fb2_raw, fb2_idx, fb2_first, fb2_new_l0), (l1_raw, 0, 4, None));

    // Freeing all units in both heaps and reclaiming with keep_spare=1:
    // keeps the 1 L1 spare heap, ALWAYS detaches the empty L0 heap (bytes=0 for local reclaim
    // accounting), and untracks `live_l0_bytes` back to 0!
    {
        let mut g = POOL.lock().unwrap();
        let p = g.as_mut().unwrap();
        p.heaps[0].as_mut().unwrap().units.give_dirty(0, 6);
        p.heaps[1].as_mut().unwrap().units.give_dirty(0, UNITS);
    }
    let detached = reclaim_empty_heaps(DEV, 1);
    assert_eq!(detached.len(), 1, "empty L0 heap must detach even with keep_spare=1");
    assert!(detached[0].is_l0);
    assert_eq!(detached[0].bytes, 0, "L0 heap detachment must report 0 local VRAM bytes");
    assert_eq!(heap_bytes_for(DEV), HEAP_BYTES, "1 spare L1 heap kept");
    assert_eq!(l0_heap_bytes_for(DEV), 0);
    assert_eq!(super::super::vram::small_tex_live_l0_bytes(), 0, "detached L0 heap must untrack small_tex L0 quota");
    assert_eq!(super::super::vram::live_l0_bytes(), 0);

    // Restoring detached L0 heap on failed retirement re-tracks small_tex L0 quota cleanly.
    restore_heaps(DEV, detached);
    assert_eq!(l0_heap_bytes_for(DEV), HEAP_BYTES);
    assert_eq!(super::super::vram::small_tex_live_l0_bytes(), HEAP_BYTES);
    assert_eq!(super::super::vram::live_l0_bytes(), 0);

    let pool = POOL.lock().unwrap().take();
    std::mem::forget(pool);
    super::super::vram::reset_global_local_budget_for_test();
}

#[test]
fn tight_vram_uses_2mib_small_tex_heaps_and_parses_always_proactive_mode() {
    const GIB: u64 = 1 << 30;
    assert_eq!(heap_bytes_for_vram(Some(5 * GIB)), TIGHT_VRAM_HEAP_BYTES);
    assert_eq!(heap_bytes_for_vram(Some(6 * GIB)), TIGHT_VRAM_HEAP_BYTES);
    assert_eq!(heap_bytes_for_vram(Some(8 * GIB)), HEAP_BYTES);
    assert_eq!(heap_bytes_for_vram(None), HEAP_BYTES);
    assert_eq!(heap_bytes_for_vram(Some(0)), HEAP_BYTES);

    let mut tight = Units::new_with_bytes(TIGHT_VRAM_HEAP_BYTES);
    assert_eq!(tight.used.len(), 512);
    assert_eq!(tight.take(513), None);
    assert_eq!(tight.take(512), Some((0, false)));
    assert_eq!(tight.take(1), None);

    assert_eq!(parse_l0_spill_mode(Some("2")), SmallTexL0SpillMode::AlwaysProactive);
    assert_eq!(parse_l0_spill_mode(Some("proactive")), SmallTexL0SpillMode::AlwaysProactive);
    assert_eq!(parse_l0_spill_mode(Some("always")), SmallTexL0SpillMode::AlwaysProactive);
    assert_eq!(parse_l0_spill_mode(Some("1")), SmallTexL0SpillMode::PressureOrProactive);
    assert_eq!(parse_l0_spill_mode(Some("0")), SmallTexL0SpillMode::Off);
}

#[test]
fn wine_uses_2mib_small_tex_heaps_regardless_of_reported_vram() {
    const GIB: u64 = 1 << 30;
    assert_eq!(heap_bytes_for_host(Some(8 * GIB), true), TIGHT_VRAM_HEAP_BYTES);
    assert_eq!(heap_bytes_for_host(Some(16 * GIB), true), TIGHT_VRAM_HEAP_BYTES);
    assert_eq!(heap_bytes_for_host(None, true), TIGHT_VRAM_HEAP_BYTES);
    assert_eq!(heap_bytes_for_host(Some(8 * GIB), false), HEAP_BYTES);
    assert_eq!(heap_bytes_for_host(Some(6 * GIB), false), TIGHT_VRAM_HEAP_BYTES);
}

#[test]
fn parse_defer_small_tex_defaults_off() {
    assert!(!parse_defer_small_tex(None));
    assert!(!parse_defer_small_tex(Some("")));
    assert!(!parse_defer_small_tex(Some("0")));
    assert!(!parse_defer_small_tex(Some("off")));
    assert!(!parse_defer_small_tex(Some("false")));
    assert!(parse_defer_small_tex(Some("1")));
    assert!(parse_defer_small_tex(Some("on")));
    assert!(parse_defer_small_tex(Some("true")));
}

#[test]
fn reuse_owner_splits_shared_by_real_and_shared_by_placeholder() {
    let lookup = |key: usize| match key {
        0x100 => 2,
        0x200 => 5,
        0x300 => 3,
        _ => 0,
    };
    // Eager texture (`title_key == real_raw`): all names count under `shared_by_real`, never placeholder.
    assert_eq!(split_reuse_owner_shared_names(0x100, 0x100, lookup), (2, 0));
    assert_eq!(split_reuse_owner_shared_names(0x999, 0x999, lookup), (0, 0));
    // Deferred texture (`title_key != real_raw`): real and placeholder counted independently.
    assert_eq!(split_reuse_owner_shared_names(0x200, 0x100, lookup), (2, 5));
    assert_eq!(split_reuse_owner_shared_names(0x300, 0x999, lookup), (0, 3));
    assert_eq!(split_reuse_owner_shared_names(0x999, 0x100, lookup), (2, 0));
}

#[test]
fn small_tex_oom_rest_records_failed_heap_pass_despite_committed_fallback() {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    let mut deferred_rest = super::super::vram::OomRest::new();
    let mut now = Instant::now();
    let pass_len = Duration::from_millis(300);
    let mut passes = 0u32;
    let mut committed_ok = 0u32;

    for _ in 0..100 {
        let took = Cell::new(None);
        // Simulate heap creation failing both before and after reclaim, while the committed
        // fallback always succeeds (so no subsequent caller reports failure).
        if deferred_rest.may_run(now) {
            passes += 1;
            now += pass_len;
            took.set(Some(pass_len));
        }
        let placed = false;
        report_small_tex_oom_outcome(took.get(), placed, |d, helped| {
            deferred_rest.done(now, d, helped);
        });
        // Committed fallback always works:
        committed_ok += 1;
        now += Duration::from_millis(3);
    }

    assert_eq!(committed_ok, 100);
    assert!(passes <= 2, "100 failing small_tex heap allocs ran {passes} passes (expected <= 2)");
    assert!(deferred_rest.skipped() >= 98);

    // When a heap creation eventually succeeds after a pass, the rest clears immediately.
    let took = Cell::new(Some(pass_len));
    report_small_tex_oom_outcome(took.get(), true, |d, helped| {
        deferred_rest.done(now, d, helped);
    });
    assert!(deferred_rest.may_run(now));
}
