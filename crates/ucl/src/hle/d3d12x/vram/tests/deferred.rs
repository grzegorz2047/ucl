use super::*;

#[test]
fn ps5_manual_launch_defers_empty_textures_like_the_explicit_memory_profile() {
    let manual = deferred_policy(true, None, None);
    assert_eq!(manual, (true, Some(16 * 1024)));
    assert_eq!(manual, deferred_policy(true, Some("1"), Some("16")));
    assert_eq!(deferred_policy(false, None, None), (false, None));
    assert_eq!(deferred_policy(false, None, Some("16")), (false, None));
    assert_eq!(deferred_policy(false, Some("1"), Some("16")), manual);
}

#[test]
fn deferred_texture_policy_respects_explicit_opt_out_and_thresholds() {
    for ps5 in [false, true] {
        for off in ["0", "", "off", "invalid"] {
            assert_eq!(deferred_policy(ps5, Some(off), Some("16")), (false, None));
        }
        assert_eq!(deferred_policy(ps5, Some(" 1 "), None), (true, None));
        assert_eq!(deferred_policy(ps5, Some("1"), Some("64")), (true, Some(64 * 1024)));
    }
    assert_eq!(deferred_policy(true, None, Some("0")), (true, None));
    assert_eq!(deferred_policy(true, None, Some("invalid")), (true, None));
    assert_eq!(deferred_policy(true, None, Some("32")), (true, Some(32 * 1024)));
}

#[test]
fn deferred_placeholder_desc_handles_2d_arrays_cubes_and_rejects_unsupported() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    let base = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 2048,
        Height: 2048,
        DepthOrArraySize: 1,
        MipLevels: 12,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let single = deferred_placeholder_desc(&base).expect("single-slice 2D");
    assert_eq!((single.Dimension, single.Width, single.Height, single.DepthOrArraySize, single.MipLevels, single.Format, single.Layout, single.Flags),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 4, 1, 1, DXGI_FORMAT_BC7_UNORM, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE));

    let small_arr = deferred_placeholder_desc(&D3D12_RESOURCE_DESC { DepthOrArraySize: 3, Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..base }).expect("3-slice 2D array");
    assert_eq!((small_arr.Width, small_arr.Height, small_arr.DepthOrArraySize, small_arr.MipLevels), (4, 4, 1, 1));

    let cube = deferred_placeholder_desc(&D3D12_RESOURCE_DESC { DepthOrArraySize: 6, ..base }).expect("cubemap");
    assert_eq!(cube.DepthOrArraySize, 6);
    let cube_arr = deferred_placeholder_desc(&D3D12_RESOURCE_DESC { DepthOrArraySize: 12, ..base }).expect("cube array");
    assert_eq!(cube_arr.DepthOrArraySize, 6);

    assert!(deferred_placeholder_desc(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..base }).is_none());
    assert!(deferred_placeholder_desc(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D, ..base }).is_none());
    assert!(deferred_placeholder_desc(&D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..base }).is_none());
    assert!(deferred_placeholder_desc(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..base }).is_none());
    assert!(deferred_placeholder_desc(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..base }).is_none());
    assert!(deferred_placeholder_desc(&D3D12_RESOURCE_DESC { DepthOrArraySize: 0, ..base }).is_none());
}

#[test]
fn clamp_deferred_srv_desc_clamps_2d_array_cube_and_null_descs() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    let single_res = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1024,
        Height: 1024,
        DepthOrArraySize: 1,
        MipLevels: 11,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let null_2d = clamp_deferred_srv_desc(&single_res, 1, None).expect("null 2D SRV");
    assert_eq!(null_2d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
    assert_eq!(null_2d.Format, DXGI_FORMAT_BC7_UNORM);
    unsafe {
        assert_eq!((null_2d.Anonymous.Texture2D.MostDetailedMip, null_2d.Anonymous.Texture2D.MipLevels), (0, 1));
    }

    let arr_res = D3D12_RESOURCE_DESC { DepthOrArraySize: 3, Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..single_res };
    let null_arr = clamp_deferred_srv_desc(&arr_res, 1, None).expect("null 2DArray SRV");
    assert_eq!(null_arr.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
    unsafe {
        let a = null_arr.Anonymous.Texture2DArray;
        assert_eq!((a.MostDetailedMip, a.MipLevels, a.FirstArraySlice, a.ArraySize), (0, 1, 0, 1));
    }

    let srv_2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 4,
                MipLevels: 6,
                PlaneSlice: 1,
                ResourceMinLODClamp: 2.5,
            },
        },
    };
    let clamped_2d = clamp_deferred_srv_desc(&single_res, 1, Some(&srv_2d)).expect("clamped 2D");
    assert_eq!(clamped_2d.Format, DXGI_FORMAT_BC7_UNORM);
    assert_eq!(clamped_2d.Shader4ComponentMapping, 0x1688);
    unsafe {
        let t = clamped_2d.Anonymous.Texture2D;
        assert_eq!((t.MostDetailedMip, t.MipLevels, t.PlaneSlice), (0, 1, 1));
        assert_eq!(t.ResourceMinLODClamp, 0.0);
    }

    let srv_arr = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 2,
                MipLevels: 5,
                FirstArraySlice: 2,
                ArraySize: 4,
                PlaneSlice: 0,
                ResourceMinLODClamp: 1.0,
            },
        },
    };
    let clamped_arr = clamp_deferred_srv_desc(&arr_res, 1, Some(&srv_arr)).expect("clamped 2DArray");
    unsafe {
        let a = clamped_arr.Anonymous.Texture2DArray;
        assert_eq!((a.MostDetailedMip, a.MipLevels, a.FirstArraySlice, a.ArraySize), (0, 1, 0, 1));
    }

    let srv_cube_arr = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_BC7_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                MostDetailedMip: 3,
                MipLevels: 4,
                First2DArrayFace: 6,
                NumCubes: 2,
                ResourceMinLODClamp: 1.5,
            },
        },
    };
    assert!(clamp_deferred_srv_desc(&single_res, 1, Some(&srv_cube_arr)).is_none(), "cube array needs 6-slice placeholder");
    let cube_res = D3D12_RESOURCE_DESC { DepthOrArraySize: 12, ..single_res };
    let clamped_cube = clamp_deferred_srv_desc(&cube_res, 6, Some(&srv_cube_arr)).expect("clamped CubeArray");
    unsafe {
        let c = clamped_cube.Anonymous.TextureCubeArray;
        assert_eq!((c.MostDetailedMip, c.MipLevels, c.First2DArrayFace, c.NumCubes), (0, 1, 0, 1));
    }

    let srv_3d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    assert!(clamp_deferred_srv_desc(&single_res, 1, Some(&srv_3d)).is_none());
}

/// With a zero limit, `flush_deferred_srv_rewrites_with` returns immediately while a
/// shared-view receipt is pending and keeps textures queued; once the receipt completes, the
/// next flush drains and rewrites them. Disabled and poisoned epochs behave cleanly.
#[test]
fn flush_deferred_srv_rewrites_zero_wait_defers_while_busy_and_rewrites_when_quiet() {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_evict = SRV_TRACKING_FOR_TEST.swap(false, Ordering::SeqCst);
    let fake_res = 0x710C_0001usize;

    struct Cleanup {
        prev_deferred: bool,
        prev_evict: bool,
        fake_res: usize,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.prev_deferred, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.prev_evict, Ordering::SeqCst);
            if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
                if m.remove(&self.fake_res).is_some() {
                    DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
                }
            }
            if let Some(p) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
                p.remove(&self.fake_res);
                if p.is_empty() {
                    PENDING_DEFERRED_REWRITES_ANY.store(false, Ordering::Release);
                }
            }
            let mut ep = SHARED_VIEW_EPOCHS.lock().unwrap();
            ep.pending.clear();
            ep.poisoned = false;
        }
    }
    let _cleanup = Cleanup { prev_deferred, prev_evict, fake_res };

    {
        let mut ep = SHARED_VIEW_EPOCHS.lock().unwrap();
        ep.pending.clear();
        ep.poisoned = false;
    }
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(
            fake_res,
            DeferredEntry {
                dev_key: 0x710C,
                va: 0x1000_0000,
                desc: D3D12_RESOURCE_DESC::default(),
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(64 << 10),
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
            is_castable_alias: false,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 64 << 10,
                committed_bytes: 0,
                materialized: None,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
        DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    let enqueue = |since: Instant| {
        PENDING_DEFERRED_REWRITES
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(fake_res, since);
        PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);
    };

    let mut pending_views = vec![fake_res];
    let mut rewritten_views = Vec::new();

    // 1. Pending receipt: zero-wait flush returns immediately and leaves the views pending.
    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
    let epoch = reserve_shared_view_epoch();
    attach_shared_view_epoch(epoch, receipt);
    let since = Instant::now() - Duration::from_millis(25);
    enqueue(since);
    let not_quiet_before = REWRITE_WAITS[3].load(Ordering::Relaxed);
    let t0 = Instant::now();
    let res = unsafe {
        flush_deferred_srv_rewrites_with(Duration::ZERO, |targets, _| {
            let mut n = 0u64;
            pending_views.retain(|r| {
                if targets.contains_key(r) {
                    rewritten_views.push(*r);
                    n += 1;
                    false
                } else {
                    true
                }
            });
            n
        })
    };
    assert_eq!(res, Err(QuiesceError::TimedOut));
    assert!(t0.elapsed() < Duration::from_millis(100), "zero-wait flush must return immediately");
    assert_eq!(REWRITE_WAITS[3].load(Ordering::Relaxed), not_quiet_before + 1);
    assert_eq!(pending_views, vec![fake_res], "views must stay pending while receipt is in flight");
    assert!(rewritten_views.is_empty());
    let (waiting, oldest_ms) = pending_rewrite_snapshot();
    assert!(waiting >= 1, "pending texture must stay queued when not quiet");
    assert!(oldest_ms >= 20, "oldest waiting texture age must be preserved");

    // 2. Once the receipt completes, the next zero-wait flush rewrites the views and drains the queue.
    completed.store(1, Ordering::Release);
    let res = unsafe {
        flush_deferred_srv_rewrites_with(Duration::ZERO, |targets, _| {
            let mut n = 0u64;
            pending_views.retain(|r| {
                if targets.contains_key(r) {
                    rewritten_views.push(*r);
                    n += 1;
                    false
                } else {
                    true
                }
            });
            n
        })
    };
    assert_eq!(res, Ok(1));
    assert!(pending_views.is_empty(), "views must be rewritten once receipt completes");
    assert_eq!(rewritten_views, vec![fake_res]);
    assert!(
        !PENDING_DEFERRED_REWRITES.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&fake_res)),
        "completed flush must drain queued texture"
    );

    // 3. Disabled tracking returns Disabled without blocking or rewriting.
    DEFERRED_LAZY_FOR_TEST.store(false, Ordering::SeqCst);
    enqueue(Instant::now());
    let mut called = false;
    assert_eq!(
        unsafe {
            flush_deferred_srv_rewrites_with(Duration::ZERO, |_, _| {
                called = true;
                1
            })
        },
        Err(QuiesceError::Disabled)
    );
    assert!(!called);
    DEFERRED_LAZY_FOR_TEST.store(true, Ordering::SeqCst);

    // 4. Poisoned epoch returns Poisoned without blocking or rewriting, and summary notes it.
    let poison_ep = reserve_shared_view_epoch();
    poison_shared_view_epoch(poison_ep);
    enqueue(Instant::now());
    assert_eq!(
        unsafe {
            flush_deferred_srv_rewrites_with(Duration::ZERO, |_, _| {
                called = true;
                1
            })
        },
        Err(QuiesceError::Poisoned)
    );
    assert!(!called);
    DEFERRED_STATS[2].fetch_add(1, Ordering::Relaxed);
    let poisoned_summary = deferred_lazy_summary().expect("summary with poisoned epoch");
    DEFERRED_STATS[2].fetch_sub(1, Ordering::Relaxed);
    assert!(
        poisoned_summary.contains("rewrites suspended"),
        "poisoned epoch must report suspended rewrites: {poisoned_summary}"
    );
}

#[test]
fn with_quiescent_epochs_wait_waits_for_pending_receipt_and_handles_timeout_and_poison() {
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    use std::time::{Duration, Instant};

    let epochs: Arc<Mutex<SharedViewEpochs<Arc<AtomicBool>>>> = Arc::new(Mutex::new(SharedViewEpochs::new()));
    assert_eq!(
        with_quiescent_epochs_wait(false, &epochs, |r| r.load(Ordering::Acquire), Duration::ZERO, || 1),
        Err(QuiesceError::Disabled),
    );
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::ZERO, || 42),
        Ok(42),
    );

    // Zero limit with a pending receipt returns TimedOut immediately and runs mutation once complete.
    let done_zero = Arc::new(AtomicBool::new(false));
    let ep0 = epochs.lock().unwrap().reserve();
    epochs.lock().unwrap().attach(ep0, Arc::clone(&done_zero));
    let t0 = Instant::now();
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::ZERO, || 55),
        Err(QuiesceError::TimedOut),
    );
    assert!(t0.elapsed() < Duration::from_millis(50));
    done_zero.store(true, Ordering::Release);
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::ZERO, || 56),
        Ok(56),
    );

    // Pending receipt completes asynchronously while we wait outside the lock (comparison full-wait mode).
    let done = Arc::new(AtomicBool::new(false));
    let ep = epochs.lock().unwrap().reserve();
    epochs.lock().unwrap().attach(ep, Arc::clone(&done));
    let done_bg = Arc::clone(&done);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(8));
        done_bg.store(true, Ordering::Release);
    });
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::from_millis(200), || 99),
        Ok(99),
    );
    handle.join().unwrap();

    // Never-completing receipt times out cleanly.
    let stuck = Arc::new(AtomicBool::new(false));
    let ep2 = epochs.lock().unwrap().reserve();
    epochs.lock().unwrap().attach(ep2, Arc::clone(&stuck));
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::from_millis(15), || 7),
        Err(QuiesceError::TimedOut),
    );
    stuck.store(true, Ordering::Release);
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::from_millis(15), || 8),
        Ok(8),
    );

    // Poisoned epoch fails immediately without blocking.
    let ep3 = epochs.lock().unwrap().reserve();
    epochs.lock().unwrap().poison(ep3);
    assert_eq!(
        with_quiescent_epochs_wait(true, &epochs, |r| r.load(Ordering::Acquire), Duration::ZERO, || 9),
        Err(QuiesceError::Poisoned),
    );
}

#[test]
fn deferred_lazy_tracking_tracks_unmaterialized_deferred_only_when_evict_off() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, std::sync::atomic::Ordering::SeqCst);
    let prev_evict = SRV_TRACKING_FOR_TEST.swap(false, std::sync::atomic::Ordering::SeqCst);
    struct Reset(bool, bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.0, std::sync::atomic::Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let _reset = Reset(prev_deferred, prev_evict);

    let deferred_res = 0xD000_1000usize;
    let regular_placed = 0xD000_2000usize;
    PLACED_TEXTURES.insert(deferred_res, ());
    PLACED_TEXTURES.insert(regular_placed, ());
    DEFERRED.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(
        deferred_res,
        DeferredEntry {
            dev_key: 0x1,
            va: 0x4000_0000,
            desc: D3D12_RESOURCE_DESC::default(),
            initial_state: 0,
            console_bytes: Some(1 << 20),
            placeholder_array: 1,
            prefer_committed: false,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: 1 << 20,
            committed_bytes: 0,
            materialized: None,
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: 0,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        },
    );
    DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_STATS[2].fetch_add(1, std::sync::atomic::Ordering::SeqCst);

    let make_slot = |k: u32| super::super::super::console_heap::Slot {
        generation: 777,
        at: 0x1000 + (k as usize) * 32,
        index: 100 + 2 * k,
        pc_srv: 0x2000 + (k as u64) * 64,
        pc_uav: 0x2000 + (k as u64) * 64 + 32,
        pc_gpu_uav: 0,
        sampler: false,
        shared_srv: 0x3000 + (k as u64) * 64,
        k,
        remaining: 8,
    };
    let s0 = make_slot(0);
    let s1 = make_slot(1);
    let words = [100, 1, 2, 0x8000_0000, 0, 0, 0, 0];
    track_srv(0x1, deferred_res, &s0, None, words);
    track_srv(0x1, regular_placed, &s1, None, words);

    {
        let tracked = TRACKED_SRVS.lock().unwrap();
        let tracked = tracked.as_ref().expect("tracked map");
        assert!(tracked.by_slot.contains_key(&SrvSlot::of(&s0)), "unmaterialized deferred SRV must be tracked");
        if !budget_evict_enabled() {
            assert!(!tracked.by_slot.contains_key(&SrvSlot::of(&s1)), "non-deferred placed texture skips tracking when evict is off");
        }
    }
    let summary = deferred_lazy_summary().expect("deferred summary");
    assert!(summary.contains("deferred lazy textures:"), "{summary}");

    // Clean up synthetic test entries.
    forget_srv_heap(777);
    assert!(forget_deferred(deferred_res).is_none());
    PLACED_TEXTURES.remove(regular_placed);
    assert!(!is_deferred(deferred_res));
}

#[test]
fn deferred_barrier_reasons_and_untracked_descriptor_copies() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, std::sync::atomic::Ordering::SeqCst);
    let prev_evict = SRV_TRACKING_FOR_TEST.swap(false, std::sync::atomic::Ordering::SeqCst);
    struct Reset(bool, bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.0, std::sync::atomic::Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let _reset = Reset(prev_deferred, prev_evict);
    assert_eq!(MaterializeWhy::NAMES.len(), MaterializeWhy::GpuWrite as usize + 1);

    let deferred_res = 0xD000_3000usize;
    PLACED_TEXTURES.insert(deferred_res, ());
    DEFERRED.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(
        deferred_res,
        DeferredEntry {
            dev_key: 0x1,
            va: 0x4100_0000,
            desc: D3D12_RESOURCE_DESC::default(),
            initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            console_bytes: Some(1 << 20),
            placeholder_array: 1,
            prefer_committed: false,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: 1 << 20,
            committed_bytes: 0,
            materialized: None,
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: 0,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        },
    );
    DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_STATS[2].fetch_add(1, std::sync::atomic::Ordering::SeqCst);

    // Transitions are counted apart when they only read: whole resource, unsplit.
    let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    let ps = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32;
    let both = (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) as u32;
    assert_eq!(barrier_why(0, all, 0, ps), MaterializeWhy::BarrierReadOnly);
    assert_eq!(barrier_why(0, all, ps, both), MaterializeWhy::BarrierReadOnly);
    assert_eq!(barrier_why(0, 3, both, ps), MaterializeWhy::Barrier);
    assert_eq!(barrier_why(D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 as u32, all, both, ps), MaterializeWhy::Barrier);
    assert_eq!(barrier_why(0, all, both, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32), MaterializeWhy::Barrier);
    assert_eq!(barrier_why(0, all, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32, ps), MaterializeWhy::Barrier);

    // A tracked view of the placeholder copied into a slot without a shared-heap place is
    // found (that copy is not tracked); copies into shared slots and copies of stale words
    // are not.
    let make_slot = |k: u32, shared: bool| super::super::super::console_heap::Slot {
        generation: 778,
        at: 0x1000 + (k as usize) * 32,
        index: 100 + 2 * k,
        pc_srv: 0x2000 + (k as u64) * 64,
        pc_uav: 0x2000 + (k as u64) * 64 + 32,
        pc_gpu_uav: 0,
        sampler: false,
        shared_srv: if shared { 0x3000 + (k as u64) * 64 } else { 0 },
        k,
        remaining: 8,
    };
    let words = [100, 1, 2, 0x8000_0000, 0, 0, 0, 0];
    track_srv(0x1, deferred_res, &make_slot(0, true), None, words);
    let copies = [
        (make_slot(0, true), make_slot(1, true), words, words),
        (make_slot(0, true), make_slot(2, false), words, words),
        (make_slot(0, true), make_slot(3, false), [7; 8], words),
    ];
    let found = untracked_deferred_copies(&copies);
    assert_eq!(found.iter().map(|&(pc, res, _)| (pc, res)).collect::<Vec<_>>(), vec![(make_slot(2, false).pc_srv, deferred_res)]);

    let summary = deferred_lazy_summary().expect("deferred summary");
    assert!(summary.contains("materialized by: upload "), "{summary}");
    assert!(summary.contains(", barrier-read-only "), "{summary}");
    assert!(summary.contains("srv-rewrite flushes"), "{summary}");

    forget_srv_heap(778);
    assert!(forget_deferred(deferred_res).is_none());
    assert!(untracked_deferred_copies(&copies).is_empty(), "nothing deferred: nothing to rebind");
    assert!(!is_deferred(deferred_res));
}

#[test]
fn deferred_small_threshold_eligibility_and_telemetry() {
    use super::super::super::title_textures::CommittedReason;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(deferred_small_min_bytes_for(None), None);
    assert_eq!(deferred_small_min_bytes_for(Some("")), None);
    assert_eq!(deferred_small_min_bytes_for(Some("0")), None);
    assert_eq!(deferred_small_min_bytes_for(Some("bogus")), None);
    assert_eq!(deferred_small_min_bytes_for(Some("64")), Some(64 * 1024));
    assert_eq!(deferred_small_min_bytes_for(Some(" 128 ")), Some(128 * 1024));

    let tex2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 9,
        Format: DXGI_FORMAT_BC1_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let min_64k = Some(64 * 1024);
    // Eligible: BelowThreshold, >= small_min, read-only sampled 2D, no clear, no aliasing.
    assert!(deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex2d, Some(128 * 1024), true, false, false, || false));
    // Opt-in disabled or size below small_min.
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, None, &tex2d, Some(128 * 1024), true, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex2d, Some(32 * 1024), true, false, false, || false));
    // Aliasing, clear value, non-lazy, or non-BelowThreshold reasons must be rejected.
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex2d, Some(128 * 1024), true, false, true, || false));
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex2d, Some(128 * 1024), true, true, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex2d, Some(128 * 1024), false, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::LazyCap, min_64k, &tex2d, Some(128 * 1024), true, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::NoZeroHeap, min_64k, &tex2d, Some(128 * 1024), true, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::TargetFlags, min_64k, &tex2d, Some(128 * 1024), true, false, false, || false));
    // Target-flagged, MSAA, or 3D textures must be rejected.
    let rt = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..tex2d };
    let uav = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..tex2d };
    let msaa = D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..tex2d };
    let tex3d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..tex2d };
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &rt, Some(128 * 1024), true, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &uav, Some(128 * 1024), true, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &msaa, Some(128 * 1024), true, false, false, || false));
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex3d, Some(128 * 1024), true, false, false, || false));
    // One `small_tex` puts on 4 KiB units stays the caller's: committed on its own it would
    // take 64 KiB or more.
    assert!(!deferred_small_eligible(CommittedReason::BelowThreshold, min_64k, &tex2d, Some(128 * 1024), true, false, false, || true));
    // (asked last: no driver call for a texture the cheaper checks turn away)
    assert!(!deferred_small_eligible(CommittedReason::LazyCap, min_64k, &tex2d, Some(128 * 1024), true, false, false, || unreachable!()));

    // Verify separate small vs large telemetry accounting and saved_2m exclusion.
    let small_key = 0xD000_4000usize;
    let small_bytes = 256 * 1024u64;
    DEFERRED.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(
        small_key,
        DeferredEntry {
            dev_key: 0x1,
            va: 0x4200_0000,
            desc: tex2d,
            initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            console_bytes: Some(small_bytes),
            placeholder_array: 1,
            prefer_committed: true,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: small_bytes,
            committed_bytes: 0,
            materialized: None,
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: 0,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        },
    );
    DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_SMALL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_SMALL_STATS[2].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    DEFERRED_SMALL_STATS[5].fetch_add(small_bytes, std::sync::atomic::Ordering::SeqCst);

    // A small deferred texture is no texture on the title's pages (`title_textures` keeps
    // same-range format aliases of it both in step, an aliasing barrier names it with the
    // wildcard), but its views are tracked until it materializes, with
    // `UCL_TEXTURE_BUDGET_EVICT` too.
    assert!(is_small_deferred(small_key));
    assert!(!is_placed_texture(small_key));
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(budget_evict_enabled());
    assert!(tracks_srvs_of(small_key), "views of a small deferred texture must be tracked under budget eviction");
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(tracks_srvs_of(small_key));
    assert_eq!(deferred_small_committed_bytes_for(0x1), 0, "a deferred small texture has no committed bytes yet");

    let summary = deferred_lazy_summary().expect("deferred summary with small entry");
    assert!(summary.contains("small->committed: live 1 never-mat"), "{summary}");
    assert!(summary.contains("(~0x2M VA saved)"), "small->committed must not inflate large 2M VA saved: {summary}");
    assert!(forget_deferred(small_key).is_none());
    assert!(!is_deferred(small_key));
    assert_eq!(DEFERRED_SMALL_STATS[0].load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(DEFERRED_SMALL_STATS[5].load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn memory_census_sums_by_what_became_of_the_titles_memory() {
    const MB: u64 = 1 << 20;
    let line = memory_census_report([(0, false, 3 * MB), (0, true, MB), (3, false, 2 * MB), (3, false, 5 * MB), (4, true, 7 * MB), (7, false, MB)].into_iter());
    assert_eq!(
        line,
        "deferred textures by the title's memory: memory there: 1 reserved (3 MB), 1 committed (1 MB); given back: 2 reserved (7 MB), 0 committed (0 MB); taken over, still mapped: 0 reserved (0 MB), 1 committed (7 MB); paged, no page left: 1 reserved (1 MB), 0 committed (0 MB)"
    );
}

#[test]
fn materialized_va_report_buckets_textures_by_2m_blocks_of_va() {
    // (tiles of 64 KiB, tiles with pages)
    let tiles = [(4, 4), (32, 1), (33, 2), (64, 8), (100, 0), (300, 30)];
    let line = materialized_va_report(&tiles, (3, 3 << 20), 1);
    // 6 textures: 4+32+33+64+100+300 = 533 tiles = 33.3 MB of VA; blocks 1+1+2+2+4+10 = 20
    assert!(line.starts_with("deferred materialized VA: 6 reserved textures hold 33 MB of VA in 20 x2M blocks, 2 MB resident (8%)"), "{line}");
    assert!(line.contains("1 block: 2 (2 MB VA, 0 MB resident)"), "{line}");
    assert!(line.contains("2: 2 (6 MB VA, 0 MB resident)"), "{line}");
    assert!(line.contains("3-4: 1 (6 MB VA, 0 MB resident)"), "{line}");
    assert!(line.contains("5-8: 0 (0 MB VA, 0 MB resident)"), "{line}");
    assert!(line.contains("9+: 1 (18 MB VA, 1 MB resident)"), "{line}");
    assert!(line.ends_with("committed: 3 small (3 MB), 1 fallback"), "{line}");
    assert!(materialized_va_report(&[], (0, 0), 0).contains("0 reserved textures hold 0 MB of VA in 0 x2M blocks, 0 MB resident (0%)"));
}

#[test]
fn materialized_shared_deferred_copies_skips_slot_whose_words_changed() {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering};

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_evict = SRV_TRACKING_FOR_TEST.swap(false, Ordering::SeqCst);

    #[repr(C)]
    struct FakeResource {
        vt: *const usize,
        refs: AtomicU32,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *mut FakeResource)).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *mut FakeResource)).refs.fetch_sub(1, Ordering::Relaxed) - 1
    }
    let mut vt = [0usize; 4];
    vt[1] = add_ref as usize;
    vt[2] = release as usize;
    // Declared before `cleanup` so `cleanup` releases `DEFERRED`'s COM reference while `real_obj` is live.
    let mut real_obj = FakeResource { vt: vt.as_ptr(), refs: AtomicU32::new(1) };

    let placeholder = 0xD000_5000usize;
    struct Cleanup {
        prev_deferred: bool,
        prev_evict: bool,
        placeholder: usize,
        heap_gen: u64,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            forget_srv_heap(self.heap_gen);
            let _ = forget_deferred(self.placeholder);
            PLACED_TEXTURES.remove(self.placeholder);
            DEFERRED_LAZY_FOR_TEST.store(self.prev_deferred, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.prev_evict, Ordering::SeqCst);
        }
    }
    let _cleanup = Cleanup { prev_deferred, prev_evict, placeholder, heap_gen: 779 };

    let real_raw = (&mut real_obj as *mut FakeResource).cast::<c_void>();
    PLACED_TEXTURES.insert(placeholder, ());
    DEFERRED.lock().unwrap().get_or_insert_with(HashMap::new).insert(
        placeholder,
        DeferredEntry {
            dev_key: 0x1,
            va: 0x4300_0000,
            desc: D3D12_RESOURCE_DESC::default(),
            initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            console_bytes: Some(1 << 20),
            placeholder_array: 1,
            prefer_committed: false,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: 1 << 20,
            committed_bytes: 0,
            materialized: None,
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: 0,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        },
    );
    DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::SeqCst);
    DEFERRED_STATS[0].fetch_add(1, Ordering::SeqCst);

    let make_slot = |k: u32, shared: bool| super::super::super::console_heap::Slot {
        generation: 779,
        at: 0x1000 + (k as usize) * 32,
        index: 200 + 2 * k,
        pc_srv: 0x2000 + (k as u64) * 64,
        pc_uav: 0x2000 + (k as u64) * 64 + 32,
        pc_gpu_uav: 0,
        sampler: false,
        shared_srv: if shared { 0x3000 + (k as u64) * 64 } else { 0 },
        k,
        remaining: 8,
    };
    let tracked_words = [200, 0x1111, 0x2222, 0x9000_0000, 0, 0, 0, 0];
    let mut changed_words = tracked_words;
    changed_words[1] ^= 1;

    // Track the SRV while the texture is still deferred, then materialize it before the copy.
    track_srv(0x1, placeholder, &make_slot(0, true), None, tracked_words);
    let real_res = unsafe {
        real_obj.refs.fetch_add(1, Ordering::Relaxed);
        ID3D12Resource::from_raw(real_raw)
    };
    {
        let mut d = DEFERRED.lock().unwrap();
        d.as_mut().unwrap().get_mut(&placeholder).unwrap().materialized = Some(real_res);
    }
    DEFERRED_STATS[0].fetch_sub(1, Ordering::SeqCst);
    DEFERRED_STATS[1].fetch_add(1, Ordering::SeqCst);
    let copies = [
        (make_slot(0, true), make_slot(1, true), tracked_words, tracked_words),
        (make_slot(0, true), make_slot(2, true), changed_words, changed_words),
        (make_slot(0, true), make_slot(3, false), tracked_words, tracked_words),
    ];
    let direct = materialized_shared_deferred_copies(&copies);
    let matched: Vec<(u32, usize, usize)> = direct
        .iter()
        .map(|(dst, res, real, _)| (dst.k, *res, real.as_raw() as usize))
        .collect();
    assert_eq!(
        matched,
        vec![(1, placeholder, real_raw as usize)],
        "only a shared copy whose source words match the tracked entry gets the real view",
    );
    drop(direct);
    drop(_cleanup);
    assert_eq!(real_obj.refs.load(Ordering::Relaxed), 1, "no leaked COM references to fake resource");
}

#[test]
fn srv_rewrite_wait_limit_escalates_aged_pending_and_respects_cooldown_and_switches() {
    use std::time::{Duration, Instant};

    assert_eq!(parse_escalate_ms(None), DEFAULT_REWRITE_ESCALATE_MS);
    assert_eq!(parse_escalate_ms(Some("0")), 0);
    assert_eq!(parse_escalate_ms(Some(" 250\n")), 250);
    assert_eq!(parse_escalate_ms(Some("invalid")), DEFAULT_REWRITE_ESCALATE_MS);

    let t0 = Instant::now();
    let mut last = None;

    // Explicit full-wait override always requests FULL_REWRITE_WAIT.
    assert_eq!(
        select_rewrite_wait_limit(t0, None, true, DEFAULT_REWRITE_ESCALATE_MS, &mut last),
        FULL_REWRITE_WAIT
    );
    assert!(last.is_none());

    // Opt-out (escalate_ms == 0) keeps zero-wait even for very old pending textures.
    assert_eq!(
        select_rewrite_wait_limit(t0, Some(Duration::from_secs(60)), false, 0, &mut last),
        Duration::ZERO
    );
    assert!(last.is_none());

    // Empty or fresh pending textures stay zero-wait.
    assert_eq!(
        select_rewrite_wait_limit(t0, None, false, DEFAULT_REWRITE_ESCALATE_MS, &mut last),
        Duration::ZERO
    );
    assert_eq!(
        select_rewrite_wait_limit(
            t0,
            Some(Duration::from_millis(DEFAULT_REWRITE_ESCALATE_MS - 1)),
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
            &mut last,
        ),
        Duration::ZERO
    );
    assert!(last.is_none());

    // Once age reaches escalate_ms, escalate to ESCALATED_REWRITE_WAIT and record timestamp.
    assert_eq!(
        select_rewrite_wait_limit(
            t0,
            Some(Duration::from_millis(DEFAULT_REWRITE_ESCALATE_MS)),
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
            &mut last,
        ),
        ESCALATED_REWRITE_WAIT
    );
    assert_eq!(last, Some(t0));

    // Within ESCALATE_COOLDOWN, stay zero-wait so consecutive submits cannot stall back-to-back.
    assert_eq!(
        select_rewrite_wait_limit(
            t0 + Duration::from_millis(100),
            Some(Duration::from_secs(5)),
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
            &mut last,
        ),
        Duration::ZERO
    );
    assert_eq!(last, Some(t0));

    // Once ESCALATE_COOLDOWN elapses, another bounded escalation is permitted.
    let t1 = t0 + ESCALATE_COOLDOWN;
    assert_eq!(
        select_rewrite_wait_limit(
            t1,
            Some(Duration::from_secs(5)),
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
            &mut last,
        ),
        ESCALATED_REWRITE_WAIT
    );
    assert_eq!(last, Some(t1));
}

#[test]
fn flush_deferred_srv_rewrites_escalated_wait_drains_when_receipt_completes_mid_wait() {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_evict = SRV_TRACKING_FOR_TEST.swap(false, Ordering::SeqCst);
    let fake_res = 0x710C_0099usize;

    struct Cleanup {
        prev_deferred: bool,
        prev_evict: bool,
        fake_res: usize,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.prev_deferred, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.prev_evict, Ordering::SeqCst);
            if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
                if m.remove(&self.fake_res).is_some() {
                    DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
                }
            }
            if let Some(p) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
                p.remove(&self.fake_res);
                if p.is_empty() {
                    PENDING_DEFERRED_REWRITES_ANY.store(false, Ordering::Release);
                }
            }
            let mut ep = SHARED_VIEW_EPOCHS.lock().unwrap();
            ep.pending.clear();
            ep.poisoned = false;
        }
    }
    let _cleanup = Cleanup { prev_deferred, prev_evict, fake_res };

    {
        let mut ep = SHARED_VIEW_EPOCHS.lock().unwrap();
        ep.pending.clear();
        ep.poisoned = false;
    }
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(
            fake_res,
            DeferredEntry {
                dev_key: 0x710C,
                va: 0x1000_0000,
                desc: D3D12_RESOURCE_DESC::default(),
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(64 << 10),
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
            is_castable_alias: false,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 64 << 10,
                committed_bytes: 0,
                materialized: None,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
        DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(fake_res, Instant::now() - Duration::from_millis(DEFAULT_REWRITE_ESCALATE_MS));
    PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);

    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
    let epoch = reserve_shared_view_epoch();
    attach_shared_view_epoch(epoch, receipt);

    let finisher = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        completed.store(1, Ordering::Release);
    });

    let mut rewritten = 0u64;
    let res = unsafe {
        flush_deferred_srv_rewrites_with(ESCALATED_REWRITE_WAIT, |targets, _| {
            if targets.contains_key(&fake_res) {
                rewritten += 1;
                1
            } else {
                0
            }
        })
    };
    finisher.join().unwrap();

    assert_eq!(res, Ok(1), "escalated bounded wait must drain pending SRV once in-flight receipt completes");
    assert_eq!(rewritten, 1);
    assert!(!PENDING_DEFERRED_REWRITES_ANY.load(Ordering::Acquire));
}

#[test]
fn srv_rewrite_exponential_backoff_and_present_frame_end_drain() {
    use std::time::{Duration, Instant};

    let t0 = Instant::now();
    let mut state = EscalateBackoff::default();
    let aged = Some(Duration::from_secs(5));

    assert_eq!(effective_escalate_cooldown(0), Duration::from_millis(500));
    assert_eq!(effective_escalate_cooldown(1), Duration::from_millis(1000));
    assert_eq!(effective_escalate_cooldown(2), Duration::from_millis(2000));
    assert_eq!(effective_escalate_cooldown(3), Duration::from_millis(4000));
    assert_eq!(effective_escalate_cooldown(10), Duration::from_millis(4000));

    // First escalation runs immediately, then simulate a timeout -> consecutive_timeouts = 1 (1s cooldown).
    assert_eq!(
        select_rewrite_wait_limit_with_backoff(t0, aged, false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        ESCALATED_REWRITE_WAIT
    );
    state.consecutive_timeouts = 1;
    // At +500 ms (old fixed cooldown), backoff keeps mid-frame probe at ZERO.
    assert_eq!(
        select_rewrite_wait_limit_with_backoff(
            t0 + Duration::from_millis(500),
            aged,
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
            &mut state,
        ),
        Duration::ZERO
    );
    // At +1000 ms, next escalated attempt is permitted.
    let t1 = t0 + Duration::from_millis(1000);
    assert_eq!(
        select_rewrite_wait_limit_with_backoff(t1, aged, false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        ESCALATED_REWRITE_WAIT
    );
    // Simulate quiet success -> reset backoff back to 500 ms.
    state.consecutive_timeouts = 0;
    assert_eq!(
        select_rewrite_wait_limit_with_backoff(
            t1 + Duration::from_millis(500),
            aged,
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
            &mut state,
        ),
        ESCALATED_REWRITE_WAIT
    );

    // Frame-end PresentX drain probes with zero wait when fresh, and escalates to PRESENT_REWRITE_WAIT
    // once oldest_age reaches DEFAULT_PRESENT_REWRITE_ESCALATE_MS.
    assert_eq!(
        select_present_rewrite_wait_limit(Some(Duration::from_millis(500)), false, DEFAULT_REWRITE_ESCALATE_MS),
        Duration::ZERO
    );
    assert_eq!(
        select_present_rewrite_wait_limit(
            Some(Duration::from_millis(DEFAULT_PRESENT_REWRITE_ESCALATE_MS)),
            false,
            DEFAULT_REWRITE_ESCALATE_MS,
        ),
        PRESENT_REWRITE_WAIT
    );
    assert_eq!(
        select_present_rewrite_wait_limit(Some(Duration::from_secs(10)), false, 0),
        Duration::ZERO
    );
}

#[test]
fn present_drain_backoff_and_prune_untracked_pending_rewrites() {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    // 1. PresentX drain exponential backoff (`2 s -> 4 s -> 8 s`, capped at 8 s).
    assert_eq!(effective_present_drain_cooldown(0), Duration::from_millis(2000));
    assert_eq!(effective_present_drain_cooldown(1), Duration::from_millis(4000));
    assert_eq!(effective_present_drain_cooldown(2), Duration::from_millis(8000));
    assert_eq!(effective_present_drain_cooldown(5), Duration::from_millis(8000));

    let t0 = Instant::now();
    let mut state = EscalateBackoff::default();
    let aged = Some(Duration::from_millis(DEFAULT_PRESENT_REWRITE_ESCALATE_MS));
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t0, Some(Duration::from_millis(500)), false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t0, aged, false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        PRESENT_REWRITE_WAIT
    );
    state.consecutive_timeouts = 1;
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t0 + Duration::from_millis(2000), aged, false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        Duration::ZERO
    );
    let t1 = t0 + Duration::from_millis(4000);
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t1, aged, false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        PRESENT_REWRITE_WAIT
    );
    state.consecutive_timeouts = 0;
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t1 + Duration::from_millis(2000), aged, false, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        PRESENT_REWRITE_WAIT
    );
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t1 + Duration::from_secs(10), aged, false, 0, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_rewrite_wait_limit_with_backoff(t1, None, true, DEFAULT_REWRITE_ESCALATE_MS, &mut state),
        FULL_REWRITE_WAIT
    );

    // 2. Pruning dead and aged-untracked entries in `PENDING_DEFERRED_REWRITES` without GPU wait.
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let res_dead = 0x710C_0101usize;
    let res_untracked_old = 0x710C_0102usize;
    let res_untracked_fresh = 0x710C_0103usize;
    let res_tracked_old = 0x710C_0104usize;
    let test_slot = SrvSlot { heap_generation: 9901, slot: 7 };

    struct Cleanup {
        keys: [usize; 4],
        slot: SrvSlot,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
                for &k in &self.keys {
                    if m.remove(&k).is_some() {
                        DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
                    }
                }
            }
            if let Some(t) = TRACKED_SRVS.lock().unwrap().as_mut() {
                t.remove_slot(&self.slot);
            }
            if let Some(p) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
                for &k in &self.keys {
                    p.remove(&k);
                }
                if p.is_empty() {
                    PENDING_DEFERRED_REWRITES_ANY.store(false, Ordering::Release);
                }
            }
        }
    }
    let _cleanup = Cleanup {
        keys: [res_dead, res_untracked_old, res_untracked_fresh, res_tracked_old],
        slot: test_slot,
    };

    let make_entry = || DeferredEntry {
        dev_key: 0x710C,
        va: 0x1000_0000,
        desc: D3D12_RESOURCE_DESC::default(),
        initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
        console_bytes: Some(64 << 10),
        placeholder_array: 1,
        prefer_committed: false,
        prefer_small_tex: false,
        is_castable_alias: false,
        ever_materialized: false,
        ended_saved_bytes: 0,
        oom_retry_after: None,
        deferred_bytes: 64 << 10,
        committed_bytes: 0,
        materialized: None,
        materialized_reserved: false,
        materialized_l0: false,
        texels: None,
        touch_mask: 0,
        min_srv_mip: None,
        whole_upload_due: false,
        fallback_reason: None,
        fallback_uploaded: false,
        fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
    };
    {
        let mut d = DEFERRED.lock().unwrap();
        let m = d.get_or_insert_with(HashMap::new);
        for k in [res_untracked_old, res_untracked_fresh, res_tracked_old] {
            m.insert(k, make_entry());
            DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    {
        let mut t = TRACKED_SRVS.lock().unwrap();
        t.get_or_insert_with(TrackedSrvs::default).write(
            test_slot,
            Some(TrackedSrv {
                generation: 0,
                device: 1,
                resource: res_tracked_old,
                pc_srv: 0x500,
                shared_srv: 0x501,
                index: 5,
                desc: None,
                words: [0; 8],
                created_ms: 0,
                points_at_placeholder: false,
            }),
        );
    }

    let now = Instant::now();
    {
        let mut p = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let m = p.get_or_insert_with(HashMap::new);
        m.insert(res_dead, now - Duration::from_millis(10));
        m.insert(res_untracked_old, now - Duration::from_millis(200));
        m.insert(res_untracked_fresh, now);
        m.insert(res_tracked_old, now - Duration::from_millis(500));
        PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);
    }

    let oldest = prune_pending_deferred_rewrites_and_oldest(now).expect("tracked + fresh entries must remain");
    assert!(oldest >= Duration::from_millis(500), "oldest remaining age must reflect res_tracked_old");
    {
        let p = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let m = p.as_ref().unwrap();
        assert!(!m.contains_key(&res_dead), "dead deferred entry must be pruned");
        assert!(!m.contains_key(&res_untracked_old), "aged entry with 0 tracked SRVs must be pruned");
        assert!(m.contains_key(&res_untracked_fresh), "fresh entry inside grace window must be kept");
        assert!(m.contains_key(&res_tracked_old), "aged entry with live tracked SRV must be kept");
    }

    // Once the last tracked SRV is cleared and the fresh entry passes grace, pruning empties the map.
    TRACKED_SRVS.lock().unwrap().as_mut().unwrap().remove_slot(&test_slot);
    let later = now + Duration::from_millis(200);
    assert!(prune_pending_deferred_rewrites_and_oldest(later).is_none());
    assert!(!PENDING_DEFERRED_REWRITES_ANY.load(Ordering::Acquire));
}

#[test]
fn flush_deferred_srv_rewrites_timeout_retains_placed_non_deferred_textures() {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_evict = SRV_TRACKING_FOR_TEST.swap(false, Ordering::SeqCst);
    let res_deferred = 0x710C_0201usize;
    let res_placed = 0x710C_0202usize;
    let res_dead = 0x710C_0203usize;

    struct Cleanup {
        prev_deferred: bool,
        prev_evict: bool,
        res_deferred: usize,
        res_placed: usize,
        res_dead: usize,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.prev_deferred, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.prev_evict, Ordering::SeqCst);
            if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
                if m.remove(&self.res_deferred).is_some() {
                    DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
                }
            }
            PLACED_TEXTURES.remove(self.res_placed);
            if let Some(p) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
                for k in [self.res_deferred, self.res_placed, self.res_dead] {
                    p.remove(&k);
                }
                if p.is_empty() {
                    PENDING_DEFERRED_REWRITES_ANY.store(false, Ordering::Release);
                }
            }
            let mut ep = SHARED_VIEW_EPOCHS.lock().unwrap();
            ep.pending.clear();
            ep.poisoned = false;
        }
    }
    let _cleanup = Cleanup { prev_deferred, prev_evict, res_deferred, res_placed, res_dead };

    {
        let mut ep = SHARED_VIEW_EPOCHS.lock().unwrap();
        ep.pending.clear();
        ep.poisoned = false;
    }
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(
            res_deferred,
            DeferredEntry {
                dev_key: 0x710C,
                va: 0x1200_0000,
                desc: D3D12_RESOURCE_DESC::default(),
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(64 << 10),
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
                is_castable_alias: false,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 64 << 10,
                committed_bytes: 0,
                materialized: None,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
        DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    PLACED_TEXTURES.insert(res_placed, ());

    let now = Instant::now();
    {
        let mut p = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let m = p.get_or_insert_with(HashMap::new);
        m.insert(res_deferred, now - Duration::from_millis(50));
        m.insert(res_placed, now - Duration::from_millis(40));
        m.insert(res_dead, now - Duration::from_millis(30));
        PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);
    }

    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
    let epoch = reserve_shared_view_epoch();
    attach_shared_view_epoch(epoch, receipt);

    let res = unsafe {
        flush_deferred_srv_rewrites_with(Duration::ZERO, |_, _| {
            panic!("rewrite callback must not run while epoch is incomplete");
        })
    };
    assert_eq!(res, Err(QuiesceError::TimedOut));
    assert!(PENDING_DEFERRED_REWRITES_ANY.load(Ordering::Acquire));

    {
        let p = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let m = p.as_ref().expect("pending rewrites map");
        assert!(m.contains_key(&res_deferred), "live deferred placeholder must be re-queued on TimedOut");
        assert!(m.contains_key(&res_placed), "live placed non-deferred texture must be re-queued on TimedOut");
        assert!(!m.contains_key(&res_dead), "dead non-deferred non-placed key must be dropped on TimedOut");
    }
    completed.store(1, Ordering::Release);
}

/// Claude #4165 (e), (g), (h): `overlapping_deferred_placeholders` skips `prefer_small_tex`,
/// OOM retry backoff stops spin loops until `free_epoch` advances, and `never_materialized` vs
/// `ended` counters stay separated.
#[test]
fn defer_small_tex_skips_overlap_scan_and_tracks_oom_and_ended_separately() {
    use std::sync::atomic::Ordering;
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let key_stx = 0x7E57_5710usize;
    let key_norm = 0x7E57_5711usize;
    let dev_key = 0x7E57_5700usize;
    let make_e = |va: usize, prefer_small_tex: bool| DeferredEntry {
        dev_key,
        va,
        desc: D3D12_RESOURCE_DESC::default(),
        initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
        console_bytes: Some(PAGE as u64),
        placeholder_array: 1,
        prefer_committed: false,
        prefer_small_tex,
        is_castable_alias: false,
        ever_materialized: false,
        ended_saved_bytes: 0,
        oom_retry_after: Some((
            Instant::now() + Duration::from_millis(250),
            crate::hle::d3d12x::vram::local_budget::reclaim_open_epoch(),
            super::super::super::small_tex::free_epoch(),
        )),
        deferred_bytes: PAGE as u64,
        committed_bytes: 0,
        materialized: None,
        materialized_reserved: false,
        materialized_l0: false,
        texels: None,
        touch_mask: 0,
        min_srv_mip: None,
        whole_upload_due: false,
        fallback_reason: None,
        fallback_uploaded: false,
        fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
    };
    {
        let mut d = DEFERRED.lock().unwrap();
        let m = d.get_or_insert_with(HashMap::new);
        m.insert(key_stx, make_e(0x4000_0000, true));
        m.insert(key_norm, make_e(0x4000_0000, false));
        DEFERRED_LIVE_COUNT.fetch_add(2, Ordering::Relaxed);
        DEFERRED_STATS[0].fetch_add(1, Ordering::Relaxed);
    }
    let targets = HashSet::from([0x4000_0000usize]);
    let hits = overlapping_deferred_placeholders(dev_key, &targets);
    assert!(!hits.contains(&key_stx), "prefer_small_tex must be skipped by overlapping_deferred_placeholders");
    assert!(hits.contains(&key_norm), "regular deferred entry must still be returned");

    // OOM backoff skips immediate retry while epochs are unchanged and backoff hasn't expired.
    let before_oom = DEFERRED_SMALL_TEX_STATS[10].load(Ordering::Relaxed);
    let res = unsafe { materialize_deferred(key_stx, false, MaterializeWhy::Upload) };
    assert!(res.is_none());
    assert_eq!(
        DEFERRED_SMALL_TEX_STATS[10].load(Ordering::Relaxed),
        before_oom,
        "backoff hit must return None in O(1) without re-attempting placement"
    );

    // Separate never_mat vs ended accounting on `forget_deferred_with_bytes`.
    DEFERRED_SMALL_TEX_STATS[0].fetch_add(1, Ordering::Relaxed);
    DEFERRED_SMALL_TEX_STATS[1].fetch_add(PAGE as u64, Ordering::Relaxed);
    let nmat_before = DEFERRED_SMALL_TEX_STATS[0].load(Ordering::Relaxed);
    let ended_before = DEFERRED_SMALL_TEX_STATS[2].load(Ordering::Relaxed);
    assert!(forget_deferred_with_bytes(key_stx).is_none());
    assert_eq!(DEFERRED_SMALL_TEX_STATS[0].load(Ordering::Relaxed), nmat_before - 1);
    assert_eq!(DEFERRED_SMALL_TEX_STATS[2].load(Ordering::Relaxed), ended_before);

    // Insert an ended `prefer_small_tex` entry and verify destroy subtracts from `ended`, not `never_mat`.
    let mut ended_e = make_e(0x4001_0000, true);
    ended_e.ever_materialized = true;
    ended_e.ended_saved_bytes = 2 * PAGE as u64;
    DEFERRED.lock().unwrap().as_mut().unwrap().insert(key_stx, ended_e);
    DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
    DEFERRED_SMALL_TEX_STATS[2].fetch_add(1, Ordering::Relaxed);
    DEFERRED_SMALL_TEX_STATS[3].fetch_add(2 * PAGE as u64, Ordering::Relaxed);
    let nmat_mid = DEFERRED_SMALL_TEX_STATS[0].load(Ordering::Relaxed);
    let ended_mid = DEFERRED_SMALL_TEX_STATS[2].load(Ordering::Relaxed);
    assert!(forget_deferred_with_bytes(key_stx).is_none());
    assert_eq!(DEFERRED_SMALL_TEX_STATS[0].load(Ordering::Relaxed), nmat_mid);
    assert_eq!(DEFERRED_SMALL_TEX_STATS[2].load(Ordering::Relaxed), ended_mid - 1);

    // Cleanup `key_norm`.
    let _ = forget_deferred_with_bytes(key_norm);
}

/// Claude #4168-8: verify `overlapping_deferred_placeholders` skips `prefer_small_tex` and that
/// `title_textures::retire_overlapping` retires its entry just like an eager `small_tex` texture.
#[test]
fn q8_target_placement_skips_prefer_small_tex_in_overlap_and_retires_in_title_textures() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev_key = 0x710D_0001usize;
    let key_stx = 0x710D_0002usize;
    let va = 0x4500_0000usize;
    let e = DeferredEntry {
        dev_key,
        va,
        desc: D3D12_RESOURCE_DESC::default(),
        initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
        console_bytes: Some(PAGE as u64),
        placeholder_array: 1,
        prefer_committed: false,
        prefer_small_tex: true,
        is_castable_alias: false,
        ever_materialized: false,
        ended_saved_bytes: 0,
        oom_retry_after: None,
        deferred_bytes: PAGE as u64,
        committed_bytes: 0,
        materialized: None,
        materialized_reserved: false,
        materialized_l0: false,
        texels: None,
        touch_mask: 0,
        min_srv_mip: None,
        whole_upload_due: false,
        fallback_reason: None,
        fallback_uploaded: false,
        fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
    };
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(key_stx, e);
        DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[1].fetch_add(PAGE as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let targets = HashSet::from([va]);
    assert!(
        !overlapping_deferred_placeholders(dev_key, &targets).contains(&key_stx),
        "prefer_small_tex placeholder must not be force-materialized by overlapping_deferred_placeholders"
    );

    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&3u32.to_le_bytes());
    d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
    let tex = std::sync::Arc::new(crate::hle::xg::Texture::new(&d).unwrap());
    crate::hle::d3d12x::title_textures::register_test_active_entry(
        key_stx,
        va,
        tex,
        false,
        D3D12_RESOURCE_STATE_COMMON,
    );
    assert!(!crate::hle::d3d12x::title_textures::overlapping(va, PAGE).is_empty());
    unsafe { crate::hle::d3d12x::title_textures::retire_overlapping(va, PAGE) };
    assert!(
        crate::hle::d3d12x::title_textures::overlapping(va, PAGE).is_empty(),
        "retire_overlapping must retire CPU-upload tracking of overlapping prefer_small_tex entry"
    );
    let _ = forget_deferred_with_bytes(key_stx);
}

#[test]
fn deferred_placeholder_desc_keeps_4x4_for_1x1_non_bc_texture() {
    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_TYPELESS,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let ph = deferred_placeholder_desc(&desc).expect("1x1 R32G32_TYPELESS must be deferrable");
    assert_eq!((ph.Width, ph.Height, ph.DepthOrArraySize), (4, 4, 1));
    desc.DepthOrArraySize = 6;
    let ph_cube = deferred_placeholder_desc(&desc).expect("cube must be deferrable");
    assert_eq!((ph_cube.Width, ph_cube.Height, ph_cube.DepthOrArraySize), (4, 4, 6));
}

/// A tracked SRV of `resource` for as long as this lives. A queued texture without one is pruned
/// once it has waited for `PRUNE_UNTRACKED_GRACE`, if anything in the process ever tracked an SRV.
struct TrackedView(SrvSlot);

impl TrackedView {
    fn of(resource: usize) -> Self {
        let slot = SrvSlot { heap_generation: resource as u64, slot: 0 };
        TRACKED_SRVS.lock().unwrap().get_or_insert_with(TrackedSrvs::default).write(
            slot,
            Some(TrackedSrv {
                generation: 0,
                device: 1,
                resource,
                pc_srv: 0x500,
                shared_srv: 0x501,
                index: 5,
                desc: None,
                words: [0; 8],
                created_ms: 0,
                points_at_placeholder: false,
            }),
        );
        TrackedView(slot)
    }
}

impl Drop for TrackedView {
    fn drop(&mut self) {
        if let Some(t) = TRACKED_SRVS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            t.remove_slot(&self.0);
        }
    }
}

/// `rev#4219` (d): armed GPU wait that never completes + old texture (>= 2 s) must still wait
/// up to the bounded limit (`~25 ms`) instead of skipping at 0 ms, return `TimedOut` without
/// deadlocking, and leave the texture queued.
#[test]
fn present_srv_rewrite_with_never_completing_armed_wait_and_old_texture_returns_within_limit_and_stays_queued() {
    use std::sync::atomic::Ordering;
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no GPU for armed-wait SRV rewrite test");
        return;
    };
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_srv = SRV_TRACKING_FOR_TEST.swap(true, Ordering::SeqCst);
    struct FlagsGuard(bool, bool);
    impl Drop for FlagsGuard {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.0, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.1, Ordering::SeqCst);
        }
    }
    let _flags = FlagsGuard(prev_deferred, prev_srv);
    let fake_res = 0x7E57_A001usize;
    let _view = TrackedView::of(fake_res);
    let test_va = 0x7E57_A001_0000u64;
    let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    super::super::super::list_x::arm_test_gpu_wait(test_va, fence, 1);
    assert!(super::super::super::list_x::has_armed_gpu_waits());

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(
            fake_res,
            DeferredEntry {
                dev_key: 0x7E57_A001,
                va: fake_res,
                desc,
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(64 << 10),
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
                is_castable_alias: false,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 64 << 10,
                committed_bytes: 0,
                materialized: None,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
        DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(fake_res, Instant::now() - Duration::from_secs(3));
    PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);

    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
    let epoch = reserve_shared_view_epoch();
    attach_shared_view_epoch(epoch, receipt);

    let start = Instant::now();
    let res = unsafe {
        flush_deferred_srv_rewrites_at_present_for_test(Duration::from_millis(25), |_, _| {
            panic!("must not rewrite while epoch is incomplete");
        })
    };
    let elapsed = start.elapsed();

    completed.store(1, Ordering::Release);
    let queued = PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|m| m.contains_key(&fake_res));
    if let Some(m) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
        m.remove(&fake_res);
    }
    if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
        if m.remove(&fake_res).is_some() {
            DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
        }
    }
    super::super::super::list_x::clear_test_gpu_wait(test_va);

    assert_eq!(res, Err(QuiesceError::TimedOut));
    assert!(queued, "old texture must remain queued after bounded wait timeout");
    assert!(
        elapsed >= Duration::from_millis(15),
        "old texture (>=2s) with armed wait must actually wait up to limit instead of skipping at 0ms (got {elapsed:?})"
    );
    assert!(elapsed < Duration::from_millis(500), "must return promptly within bound (got {elapsed:?})");
}

/// `rev#4219` (d): armed GPU wait whose fence has ALREADY completed must be pruned before the
/// rewrite gate check, allowing even a fresh (< 2 s) texture to rewrite immediately.
#[test]
fn present_srv_rewrite_prunes_already_completed_armed_wait_and_rewrites_texture() {
    use std::sync::atomic::Ordering;
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no GPU for completed armed-wait SRV rewrite test");
        return;
    };
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_srv = SRV_TRACKING_FOR_TEST.swap(true, Ordering::SeqCst);
    struct FlagsGuard(bool, bool);
    impl Drop for FlagsGuard {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.0, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.1, Ordering::SeqCst);
        }
    }
    let _flags = FlagsGuard(prev_deferred, prev_srv);
    let fake_res = 0x7E57_A002usize;
    let _view = TrackedView::of(fake_res);
    let test_va = 0x7E57_A002_0000u64;
    let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    unsafe { fence.Signal(1) }.unwrap();
    let pruned_before = super::super::super::list_x::stale_armed_waits_pruned();
    super::super::super::list_x::arm_test_gpu_wait(test_va, fence, 1);
    assert!(super::super::super::list_x::test_gpu_wait_armed(test_va));

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(
            fake_res,
            DeferredEntry {
                dev_key: 0x7E57_A002,
                va: fake_res,
                desc,
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(64 << 10),
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
                is_castable_alias: false,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 64 << 10,
                committed_bytes: 0,
                materialized: None,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
        DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(fake_res, Instant::now() - Duration::from_millis(300));
    PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);

    let res = unsafe {
        flush_deferred_srv_rewrites_at_present_for_test(Duration::from_millis(25), |targets, _| {
            u64::from(targets.contains_key(&fake_res))
        })
    };
    let still_armed = super::super::super::list_x::test_gpu_wait_armed(test_va);
    let pruned_after = super::super::super::list_x::stale_armed_waits_pruned();
    let queued = PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|m| m.contains_key(&fake_res));
    if let Some(m) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
        m.remove(&fake_res);
    }
    if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
        if m.remove(&fake_res).is_some() {
            DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
        }
    }
    super::super::super::list_x::clear_test_gpu_wait(test_va);

    assert_eq!(res, Ok(1), "fresh texture must rewrite once completed armed wait is pruned");
    assert!(!still_armed, "completed armed wait must be pruned");
    assert!(pruned_after > pruned_before, "stale_armed_waits_pruned counter must advance");
    assert!(!queued, "rewritten texture must leave pending queue");
}

/// `rev#4223` Commit A: creating a new SRV on an already-ended deferred placeholder must return
/// `NeedMaterialize` (not `Deferred`), increment `srv_on_ended_placeholder_count()`, and once
/// `materialize_deferred(..., MaterializeWhy::View)` runs, resolve to `Materialized(real_res)`.
#[test]
fn new_srv_after_end_returns_need_materialize_and_revives_to_real_resource() {
    use std::sync::atomic::Ordering;
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no GPU for new_srv_after_end test");
        return;
    };
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_srv = SRV_TRACKING_FOR_TEST.swap(true, Ordering::SeqCst);
    struct FlagsGuard(bool, bool);
    impl Drop for FlagsGuard {
        fn drop(&mut self) {
            DEFERRED_LAZY_FOR_TEST.store(self.0, Ordering::SeqCst);
            SRV_TRACKING_FOR_TEST.store(self.1, Ordering::SeqCst);
        }
    }
    let _flags = FlagsGuard(prev_deferred, prev_srv);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut ph: Option<ID3D12Resource> = None;
    let mut real: Option<ID3D12Resource> = None;
    unsafe {
        dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut ph).unwrap();
        dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut real).unwrap();
    }
    let ph = ph.unwrap();
    let real = real.unwrap();
    let fake_res = ph.as_raw() as usize;
    let dev_key = dev.as_raw() as usize;
    {
        let mut d = DEFERRED.lock().unwrap();
        d.get_or_insert_with(HashMap::new).insert(
            fake_res,
            DeferredEntry {
                dev_key,
                va: fake_res,
                desc,
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(16 << 10),
                placeholder_array: 1,
                prefer_committed: true,
                prefer_small_tex: false,
                is_castable_alias: false,
                ever_materialized: true,
                ended_saved_bytes: 16 << 10,
                oom_retry_after: None,
                deferred_bytes: 16 << 10,
                committed_bytes: 0,
                materialized: None,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
        DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    let before = srv_on_ended_placeholder_count();
    let action_ended = resolve_deferred_for_srv(fake_res, None);
    let after = srv_on_ended_placeholder_count();
    let action_retry = resolve_deferred_for_srv_counting(fake_res, None, false);
    let after_retry = srv_on_ended_placeholder_count();

    // Simulate materialization completing and verify resolve returns Materialized(real).
    if let Some(e) = DEFERRED.lock().unwrap().as_mut().and_then(|m| m.get_mut(&fake_res)) {
        e.materialized = Some(real.clone());
    }
    let action_mat = resolve_deferred_for_srv(fake_res, None);

    if let Some(m) = DEFERRED.lock().unwrap().as_mut() {
        if m.remove(&fake_res).is_some() {
            DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
        }
    }
    assert!(matches!(action_ended, DeferredSrvAction::NeedMaterialize));
    assert!(matches!(action_retry, DeferredSrvAction::NeedMaterialize));
    assert_eq!(after, before + 1);
    assert_eq!(after_retry, after, "retry check must not double-count ended SRV");
    assert!(matches!(action_mat, DeferredSrvAction::Materialized(r) if r.as_raw() == real.as_raw()));
}

#[test]
fn deferred_fallback_table_reports_title_mapped_and_per_mip_bytes() {
    let runs = [(0u64, 2 << 20), (4 << 20, 6 << 20)];
    assert_eq!(overlap_bytes_with_runs(&runs, 0, 8 << 20), 4 << 20);
    assert_eq!(overlap_bytes_with_runs(&runs, 1 << 20, 4 << 20), 2 << 20);
    assert_eq!(overlap_bytes_with_runs(&runs, 2 << 20, 2 << 20), 0);

    let key = FallbackGroupKey {
        reason: "ReservedCreateRefused(0x80070057)".to_string(),
        layers: 6,
        levels: 10,
        format_class: "BC6H".to_string(),
    };
    let mut acc = FallbackGroupAcc {
        count: 5,
        bytes: 20 << 20,
        uploaded: 4,
        req_levels_sum: 50,
        coh_count: 1,
        coh_bytes: 4 << 20,
        shadowed_count: 1,
        shadowed_bytes: 4 << 20,
        no_layout_count: 1,
        no_layout_bytes: 4 << 20,
        title_mapped: 3 << 20,
        title_total: 8 << 20,
        mip_mapped: [0; 16],
        mip_total: [0; 16],
    };
    acc.mip_total[0] = 4 << 20;
    acc.mip_mapped[0] = 1 << 20;
    acc.mip_total[1] = 2 << 20;
    acc.mip_mapped[1] = 1 << 20;
    acc.mip_total[2] = 1 << 20;
    acc.mip_mapped[2] = 1 << 20;
    acc.mip_total[3] = 1 << 20;
    acc.mip_mapped[3] = 0;
    let line = format_deferred_fallback_table(&[(key, acc)], 12).expect("table line");
    assert!(line.contains("TOTAL n=5 20 MB uploaded=4/5 req_mips_avg=10.0 title_map=3/8 MB by_mip(map/tot MB): m0=1/4 m1=1/2 m2=1/1 m3=0/1 coh=1/4MB sh=1/4MB no_lay=1/4MB;"), "{line}");
    assert!(line.contains("title_map=3/8MB mips=m0:1/4,m1:1/2,m2:1/1,m3+:0/1 coh=1/4MB sh=1/4MB no_lay=1/4MB"), "{line}");
    assert!(line.ends_with("(counted in 12 ms)"), "{line}");
}
