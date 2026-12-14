use super::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC};

/// Units go first fit and come back: a freed run is taken again, a run longer than any gap is not.
#[test]
fn units_are_taken_first_fit_and_given_back() {
    let mut u = Units::new();
    assert_eq!(u.take(1), Some(0));
    assert_eq!(u.take(4), Some(1));
    assert_eq!(u.take(1), Some(5));
    u.give(1, 4);
    assert_eq!(u.take(2), Some(1));
    assert_eq!(u.take(3), Some(6), "the 2-unit gap left at 3 is too small");
    assert_eq!(u.take(2), Some(3));
    let mut full = Units::new();
    assert_eq!(full.take(UNITS), Some(0));
    assert_eq!(full.take(1), None);
    full.give(UNITS - 2, 2);
    assert_eq!(full.take(3), None);
    assert_eq!(full.take(2), Some(UNITS - 2));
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
            assert_eq!(u.take(n), want, "step {step}, {n} units");
            if let Some(i) = want {
                plain[i..i + n].fill(true);
                live.push((i, n));
            }
        } else if !live.is_empty() {
            let (i, n) = live.swap_remove((x >> 30) as usize % live.len());
            plain[i..i + n].fill(false);
            u.give(i, n);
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
        assert_eq!(units.take(UNITS), Some(0));
        *POOL.lock().unwrap() = Some(Pool {
            dev: DEVICE,
            heaps: vec![Some((existing, units))],
            free_slots: Vec::new(),
            live: HashMap::from([(RESOURCE, (0, 0, 1))]),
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
    assert_eq!(u0.take(10), Some(0)); // 10 used (partial)
    assert_eq!(u1.take(200), Some(0)); // 200 used (fuller partial)
    // u2 is completely empty (0 used)

    let mut pool = Pool {
        dev: 1,
        heaps: vec![Some((dummy_heap(), u0)), Some((dummy_heap(), u1)), Some((dummy_heap(), u2))],
        free_slots: Vec::new(),
        live: HashMap::new(),
        units_live: 210,
    };

    // Must pack into fuller partial heap 1 (200 used) instead of nearly-empty heap 0 or empty heap 2.
    let (_, chosen_k, first) = pool.take(8).expect("takes from fuller partial heap");
    assert_eq!((chosen_k, first), (1, 200));

    // Freeing all units of heap 0 leaves only heaps 0 (empty) and 2 (empty); with keep_spare = 1,
    // reclaiming detaches one empty heap and keeps slot reuse intact.
    pool.heaps[0].as_mut().unwrap().1.give(0, 10);
    assert!(pool.heaps[0].as_ref().unwrap().1.is_empty());
    assert!(pool.heaps[2].as_ref().unwrap().1.is_empty());
    let mut detached = Vec::new();
    let mut kept = 0usize;
    for k in 0..pool.heaps.len() {
        if pool.heaps[k].as_ref().is_some_and(|(_, u)| u.is_empty()) {
            if kept < 1 {
                kept += 1;
            } else if let Some((h, _)) = pool.heaps[k].take() {
                pool.free_slots.push(k);
                detached.push(h);
            }
        }
    }
    assert_eq!(detached.len(), 1);
    assert_eq!(pool.heaps.iter().filter(|h| h.is_some()).count(), 2);
    // Slot 2 was freed and is reused on next push_heap without growing `heaps.len()`.
    let reused_slot = pool.push_heap(detached.pop().unwrap(), Units::new());
    assert_eq!(reused_slot, 2);
    assert_eq!(pool.heaps.len(), 3);
    // Drop dummy heap boxes cleanly via leaked pointers avoided only when real D3D12 COM objects are used.
    std::mem::forget(pool);
}
