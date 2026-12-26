#![cfg(feature = "t-d3d12x-vram")]
use super::*;

#[test]
fn remainder_and_partial_query_failure_are_explicit() {
    const M: u64 = 1 << 20;
    let s = Snapshot {
        commit: Some(10_000 * M),
        local: Some(Segment { usage: 9_000 * M, budget: 11_000 * M }),
        non_local: None,
        parts: vec![
            Part::new("UMA window", Kind::Commit, 4_096 * M),
            Part::new("target pages", Kind::Video, 5_000 * M),
            Part::new("upload staging", Kind::NonLocal, 400 * M),
        ],
        aside_allocators: None,
        live_psos: None,
        view_at_textures: None,
    };
    assert_eq!(s.other(Kind::Video), Some(4_000 * M as i64));
    assert_eq!(s.other(Kind::NonLocal), None);
    assert_eq!(s.line(), "memory by owner (MB): commit 10000 (UMA window 4096, other (driver + unnamed) 5904); video memory 9000 of a 11000 budget (target pages 5000, other (driver + unnamed) 4000); non-local unknown (upload staging 400)");
    let over = Snapshot { non_local: Some(Segment { usage: 300 * M, budget: 16_000 * M }), ..s };
    assert_eq!(over.other(Kind::NonLocal), Some(-(100 * M as i64)));
    let unknown = Snapshot { commit: None, ..over };
    assert!(unknown.line().contains("commit unknown (UMA window 4096)"));

    let reverse = Snapshot {
        local: None,
        non_local: Some(Segment { usage: 700 * M, budget: 2_000 * M }),
        ..unknown
    };
    let line = reverse.line();
    assert!(line.contains("video memory unknown (target pages 5000)"), "{line}");
    assert!(line.contains("non-local 700 of a 2000 budget (upload staging 400, other (driver + unnamed) 300)"), "{line}");
}

#[test]
fn signed_remainders_truncate_and_saturate() {
    let tiny = Snapshot {
        local: Some(Segment { usage: (1 << 20) - 1, budget: 1 << 20 }),
        parts: vec![Part::new("one MiB", Kind::Video, 1 << 20)],
        ..Default::default()
    };
    assert_eq!(tiny.other(Kind::Video), Some(-1));
    assert!(tiny.line().contains("other (driver + unnamed) 0"), "{}", tiny.line());

    let large = Snapshot {
        commit: Some(0),
        parts: vec![
            Part::new("large", Kind::Commit, u64::MAX),
            Part::new("saturated", Kind::Commit, 1),
        ],
        ..Default::default()
    };
    assert_eq!(large.counted(Kind::Commit), u64::MAX);
    assert_eq!(large.other(Kind::Commit), Some(i64::MIN));
}

#[test]
fn heap_charge_and_uma_measurement_cover_all_three_cases() {
    const M: u64 = 1 << 20;
    // Case 1 (PS5): imported window NOT counted by driver in either segment (delta 0, 0).
    let ps5_local = Some(Segment { usage: 4_464 * M, budget: 4_464 * M });
    let ps5_nl = Some(Segment { usage: 0, budget: 0 });
    assert_eq!(classify_uma_dxgi_charge(3_072 * M, Some(100 * M), Some(0), Some(100 * M), Some(0)), (0, 0));
    assert_eq!(heap_charge(ps5_local, ps5_nl, 0, 0), 4_464 * M);
    let ps5_snap = Snapshot {
        commit: None, // Wine/PS5 PrivateUsage == 0 treated as unknown
        local: ps5_local,
        non_local: ps5_nl,
        parts: vec![
            Part::new("UMA window", Kind::Commit, 3_072 * M),
            Part::new("D3D12 heaps", Kind::Commit, heap_charge(ps5_local, ps5_nl, 0, 0)),
            Part::new("named video owners", Kind::Video, 3_405 * M),
        ],
        aside_allocators: None,
        live_psos: None,
        view_at_textures: None,
    };
    assert_eq!(ps5_snap.other(Kind::Video), Some(1_059 * M as i64));
    assert_eq!(ps5_snap.other(Kind::NonLocal), Some(0));
    assert!(ps5_snap.line().contains("commit unknown (UMA window 3072, D3D12 heaps 4464)"));

    // Case 2 (PC discrete GPU): driver counts coherent UMA window in non-local.
    let pc_local = Some(Segment { usage: 1_392 * M, budget: 8_192 * M });
    let pc_nl = Some(Segment { usage: 3_584 * M, budget: 16_384 * M });
    let (dnl, dl) = classify_uma_dxgi_charge(3_072 * M, Some(1_392 * M), Some(512 * M), Some(1_392 * M), Some(3_584 * M));
    assert_eq!((dnl, dl), (3_072 * M, 0));
    assert_eq!(heap_charge(pc_local, pc_nl, dnl, dl), 1_904 * M);
    // Integrated / driver-counted local case.
    assert_eq!(classify_uma_dxgi_charge(3_072 * M, Some(100 * M), Some(0), Some(3_172 * M), Some(0)), (0, 3_072 * M));

    // Missing query before or after must count nothing rather than treating unknown as 0.
    assert_eq!(classify_uma_dxgi_charge(3_072 * M, None, Some(0), Some(2_048 * M), Some(0)), (0, 0));
    assert_eq!(classify_uma_dxgi_charge(3_072 * M, Some(0), None, Some(0), Some(2_048 * M)), (0, 0));
    assert_eq!(classify_uma_dxgi_charge(3_072 * M, Some(0), Some(0), None, Some(2_048 * M)), (0, 0));
    assert_eq!(classify_uma_dxgi_charge(3_072 * M, Some(0), Some(0), Some(2_048 * M), None), (0, 0));

    // Case 3 (Clamped): over-count in non-local clamps non-local to 0 WITHOUT borrowing from local.
    assert_eq!(heap_charge(pc_local, pc_nl, 4_096 * M, 0), 1_392 * M);
    // Unknown segment -> 0 charge.
    assert_eq!(heap_charge(pc_local, None, 3_072 * M, 0), 0);
    assert_eq!(heap_charge(None, pc_nl, 3_072 * M, 0), 0);
}

#[test]
fn snapshot_does_not_initialize_uma() {
    const CHILD: &str = "UCL_TEST_MEMORY_SNAPSHOT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::memory_report::tests::snapshot_does_not_initialize_uma",
            CHILD,
            "memory snapshot child test failed",
        );
        return;
    }
    assert!(crate::gpu::uma::existing().is_none());
    let s = snapshot();
    assert!(crate::gpu::uma::existing().is_none(), "a memory snapshot allocated the UMA window");
    assert_eq!(s.parts.iter().find(|p| p.kind == Kind::Commit && p.owner == "UMA window").unwrap().bytes, 0);
}

#[test]
fn device_snapshot_has_budget_and_all_owners() {
    if super::super::backend() != super::super::Backend::Real {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    }
    let s = snapshot();
    assert!(s.local.expect("local video memory").budget > 0, "{}", s.line());
    assert!(s.commit.is_some());
    for owner in [
        "UMA window",
        "sparse CPU copy",
        "D3D12 heaps",
        "target pages",
        "target pools empty",
        "target slack incl cooling",
        "target pools retired",
        "arenas",
        "arena slack",
        "sparse tiles",
        "sparse pools empty",
        "sparse pool fragments",
        "sparse pools retired",
        "tracked committed sampled textures",
        "deferred fallback committed",
        "two-pass buffers",
        "split scratch",
        "small-texture heaps",
        "depth twins",
        "late_release",
        "title heaps",
        "internal helper heaps",
        "internal committed DEFAULT",
        "other committed DEFAULT",
        "L0 spilled textures",
        "small-texture L0 heaps",
        "texture upload staging",
        "sparse staging/readback",
        "title non-DEFAULT heaps",
        "non-DEFAULT committed",
        "aligned CBV ring",
    ] {
        assert!(s.parts.iter().any(|p| p.owner == owner), "{owner} missing: {}", s.line());
    }
    let expected_staging_kind = staging_kind_for(s.non_local);
    for owner in [
        "L0 spilled textures",
        "small-texture L0 heaps",
        "texture upload staging",
        "sparse staging/readback",
        "title non-DEFAULT heaps",
        "non-DEFAULT committed",
        "aligned CBV ring",
    ] {
        assert!(
            s.parts.iter().any(|p| p.kind == expected_staging_kind && p.owner == owner),
            "{expected_staging_kind:?} {owner} missing: {}",
            s.line()
        );
    }
    // Exact byte identity: sum(named owners) + other == total for every known segment.
    for (kind, total) in [
        (Kind::Commit, s.commit),
        (Kind::Video, s.local.map(|seg| seg.usage)),
        (Kind::NonLocal, s.non_local.map(|seg| seg.usage)),
    ] {
        if let Some(total_bytes) = total {
            let other = s.other(kind).expect("other must be Some when total is Some");
            assert_eq!(
                i128::from(s.counted(kind)) + i128::from(other),
                i128::from(total_bytes),
                "exact byte identity failed for {kind:?}: {}",
                s.line()
            );
        }
    }
    assert!(s.aside_allocators.is_some());
    assert!(s.line().contains("; put-aside PC allocators "), "{}", s.line());
    assert!(s.live_psos.is_some());
    assert!(s.line().contains("; live PSOs "), "{}", s.line());
    let (uma_nl, uma_l) = super::super::real::uma_dxgi_bytes_for(super::super::real::device_raw() as usize);
    if uma_nl > 0 {
        assert!(s.parts.iter().any(|p| p.kind == Kind::NonLocal && p.owner == "UMA window"), "non-local UMA window missing: {}", s.line());
    }
    if uma_l > 0 {
        assert!(s.parts.iter().any(|p| p.kind == Kind::Video && p.owner == "UMA window (local)"), "local UMA window missing: {}", s.line());
    }
}

#[test]
fn non_local_owners_account_for_l0_upload_and_sparse_without_double_counting() {
    const M: u64 = 1 << 20;
    let s = Snapshot {
        local: Some(Segment { usage: 4_000 * M, budget: 6_000 * M }),
        non_local: Some(Segment { usage: 5_000 * M, budget: 8_000 * M }),
        parts: vec![
            Part::new("UMA window", Kind::NonLocal, 3_584 * M),
            Part::new("L0 spilled textures", Kind::NonLocal, 320 * M),
            Part::new("texture upload staging", Kind::NonLocal, 128 * M),
            Part::new("sparse staging/readback", Kind::NonLocal, 96 * M),
        ],
        ..Default::default()
    };
    assert_eq!(s.counted(Kind::NonLocal), 4_128 * M);
    assert_eq!(s.other(Kind::NonLocal), Some((872 * M) as i64));
    assert_eq!(s.counted(Kind::Video), 0);
    let line = s.line();
    assert!(
        line.contains(
            "non-local 5000 of a 8000 budget (UMA window 3584, L0 spilled textures 320, texture upload staging 128, sparse staging/readback 96, other (driver + unnamed) 872)"
        ),
        "{line}"
    );

    // Live snapshot_for_device exposes all three Kind::NonLocal rows and tracks live_l0_bytes()
    // without touching Kind::Video committed sampled textures.
    let _global = super::super::vram::test_local_budget_global_lock();
    let _budget = super::super::vram::set_test_local_budget(Some(4_096 * M), None);
    let fake_key = 0x7100_A100usize;
    struct ReleaseL0(usize);
    impl Drop for ReleaseL0 {
        fn drop(&mut self) {
            super::super::vram::release_local_budget_live_l0(self.0);
        }
    }
    let before = snapshot_for_device(std::ptr::null_mut());
    let find = |snap: &Snapshot, kind: Kind, owner: &str| {
        snap.parts.iter().find(|p| p.kind == kind && p.owner == owner).map(|p| p.bytes)
    };
    let l0_before = find(&before, Kind::NonLocal, "L0 spilled textures").expect("L0 row");
    assert!(find(&before, Kind::NonLocal, "texture upload staging").is_some());
    assert!(find(&before, Kind::NonLocal, "sparse staging/readback").is_some());
    let vid_before = before.counted(Kind::Video);

    super::super::vram::note_local_budget_live_l0(fake_key, 48 * M);
    let _release = ReleaseL0(fake_key);
    let during = snapshot_for_device(std::ptr::null_mut());
    assert_eq!(find(&during, Kind::NonLocal, "L0 spilled textures"), Some(l0_before + 48 * M));
    assert_eq!(during.counted(Kind::Video), vid_before, "L0 spill must not be counted in Kind::Video");
    drop(_release);
    let after = snapshot_for_device(std::ptr::null_mut());
    assert_eq!(find(&after, Kind::NonLocal, "L0 spilled textures"), Some(l0_before));
}

#[test]
fn two_pass_buffer_moves_to_late_release_without_double_counting() {
    const CHILD: &str = "UCL_TEST_MEMORY_REPORT_ADOPTED_DEVICE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Adopting the process-wide WARP device patches its COM vtable globally; isolate in
        // a child process so later WARP tests in the runner see an unadopted device.
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::memory_report::tests::two_pass_buffer_moves_to_late_release_without_double_counting",
            CHILD,
            "adopted-device memory report child test failed",
        );
        return;
    }
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    if !super::super::late_release::enabled() {
        crate::gpu::recomp::runner::child_skip("UCL_LATE_RELEASE=0");
    }
    if std::env::var("UCL_SPLIT_SCRATCH_RETIRED").is_ok_and(|v| v.trim() == "0") {
        crate::gpu::recomp::runner::child_skip("UCL_SPLIT_SCRATCH_RETIRED=0");
    }
    let _warp_guard = super::super::bind::lock_warp_tests_for_test();
    let _track_guard = super::super::real::ForceCommittedTrackingGuard::enter();
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::child_skip("no DXGI factory");
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::child_skip("no WARP adapter");
        };
        let mut dev: Option<ID3D12Device> = None;
        if windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::child_skip("no WARP D3D12 device");
        }
        let dev = dev.unwrap();
        let raw = dev.as_raw();
        // Adopt the device as in production so CreateCommittedResource hooks run and track bytes.
        super::super::real::adopt(raw, super::super::real::Kind::Device);
        let row = |snap: &Snapshot, name: &str| {
            snap.parts.iter().find(|p| p.kind == Kind::Video && p.owner == name).map_or(0, |p| p.bytes)
        };

        super::super::late_release::drain_known(true);
        let base = snapshot_for_device(raw);
        let base_tp = row(&base, "two-pass buffers");
        let base_sc = row(&base, "split scratch");
        let base_lr = row(&base, "late_release");
        let base_lr_held = super::super::late_release::held_bytes_for(raw as usize);
        let base_other = row(&base, "other committed DEFAULT");
        let base_total = base.counted(Kind::Video);

        // 1. Two-pass buffer across all four states on an adopted device:
        // alive -> let_go (Object held) -> Object dropped (adopted resource held) -> drained.
        const BYTES: u64 = 1 << 20;
        let pause = super::super::late_release::PauseReleaseThreadGuard::enter();
        std::thread::sleep(std::time::Duration::from_millis(12));

        super::super::bind::make_and_let_go_two_pass_for_test(&dev, BYTES, || {
            let live = snapshot_for_device(raw);
            assert_eq!(row(&live, "two-pass buffers"), base_tp + BYTES, "alive two-pass buffer must appear in two-pass buffers row");
            assert_eq!(row(&live, "late_release"), base_lr, "alive two-pass buffer must not be in late_release");
            assert_eq!(row(&live, "other committed DEFAULT"), base_other, "adopted two-pass buffer must not be double-counted in other committed DEFAULT");
            assert_eq!(live.counted(Kind::Video), base_total + BYTES, "no double-counting while alive");
        })
        .expect("make two-pass buffer");

        // State 2: Dead::Object waiting in late_release; bytes accounted once via CommittedOwner::LetGo.
        let held_obj = snapshot_for_device(raw);
        assert_eq!(row(&held_obj, "two-pass buffers"), base_tp, "released two-pass buffer must leave two-pass buffers row immediately");
        assert_eq!(row(&held_obj, "late_release"), base_lr + BYTES, "released two-pass buffer must move to late_release row");
        assert_eq!(row(&held_obj, "other committed DEFAULT"), base_other);
        assert_eq!(
            super::super::real::committed_default_bytes_for(raw as usize, super::super::real::CommittedOwner::LetGo),
            BYTES
        );
        assert_eq!(held_obj.counted(Kind::Video), base_total + BYTES, "sum across rows must stay exact during Object handoff");

        // State 3: Dead::Object dropped while release thread stays paused; adopted res_release moves bytes to late_release::pending.
        super::super::late_release::release_finished_for_test();
        let held_res = snapshot_for_device(raw);
        assert_eq!(row(&held_res, "two-pass buffers"), base_tp);
        assert_eq!(
            super::super::real::committed_default_bytes_for(raw as usize, super::super::real::CommittedOwner::LetGo),
            0,
            "adopted res_release must take bytes out of CommittedOwner::LetGo"
        );
        assert_eq!(
            super::super::late_release::held_bytes_for(raw as usize),
            base_lr_held + BYTES,
            "adopted res_release must transfer bytes into late_release"
        );
        assert_eq!(row(&held_res, "late_release"), base_lr + BYTES);
        assert_eq!(row(&held_res, "other committed DEFAULT"), base_other);
        assert_eq!(held_res.counted(Kind::Video), base_total + BYTES, "sum across rows must stay exact while adopted resource waits");

        // State 4: drained -> back to baseline.
        drop(pause);
        super::super::late_release::drain_known(true);
        let after_tp = snapshot_for_device(raw);
        assert_eq!(row(&after_tp, "two-pass buffers"), base_tp);
        assert_eq!(row(&after_tp, "late_release"), base_lr);
        assert_eq!(row(&after_tp, "other committed DEFAULT"), base_other);
        assert_eq!(after_tp.counted(Kind::Video), base_total);

        // 2. Split scratch buffer on the same adopted device: alive -> late_release -> drained.
        let pause = super::super::late_release::PauseReleaseThreadGuard::enter();
        std::thread::sleep(std::time::Duration::from_millis(12));
        assert_eq!(
            super::super::real::dispatch_chain::retired_bytes(),
            0,
            "no split scratch should be retired before test allocation"
        );
        {
            let _in_reset = super::super::late_release::InListReset::enter();
            super::super::real::dispatch_chain::make_and_drop_scratch_for_test(&dev, BYTES, || {
                let live = snapshot_for_device(raw);
                assert_eq!(row(&live, "split scratch"), base_sc + BYTES, "alive split scratch must appear in split scratch row");
                assert_eq!(row(&live, "other committed DEFAULT"), base_other, "adopted split scratch must not be double-counted in other committed DEFAULT");
                assert_eq!(row(&live, "late_release"), base_lr);
                assert_eq!(live.counted(Kind::Video), base_total + BYTES);
                assert_eq!(
                    super::super::real::dispatch_chain::retired_bytes(),
                    0,
                    "alive split scratch must not yet be retired"
                );
            })
            .expect("make split scratch");
        }

        let held_sc = snapshot_for_device(raw);
        assert_eq!(row(&held_sc, "split scratch"), base_sc);
        assert_eq!(row(&held_sc, "late_release"), base_lr + BYTES);
        assert_eq!(row(&held_sc, "other committed DEFAULT"), base_other);
        assert_eq!(held_sc.counted(Kind::Video), base_total + BYTES);
        assert_eq!(
            super::super::real::dispatch_chain::retired_bytes(),
            BYTES,
            "dropped adopted split scratch must stay retired while held in late_release"
        );

        drop(pause);
        super::super::late_release::drain_known(true);
        let after_sc = snapshot_for_device(raw);
        assert_eq!(row(&after_sc, "split scratch"), base_sc);
        assert_eq!(row(&after_sc, "late_release"), base_lr);
        assert_eq!(row(&after_sc, "other committed DEFAULT"), base_other);
        assert_eq!(after_sc.counted(Kind::Video), base_total);
        assert_eq!(
            super::super::real::dispatch_chain::retired_bytes(),
            0,
            "draining late_release must clear retired split scratch bytes"
        );

        // 3. TrackedSampledTexture bucket in COMMITTED_DEFAULT feeds the
        // "tracked committed sampled textures" row without double-counting in other committed DEFAULT.
        let fake_tex = 0x7100_9990usize;
        let base_tex = row(&after_sc, "tracked committed sampled textures");
        super::super::real::note_committed_default_for_test(fake_tex, raw as usize, 512 << 10);
        assert_eq!(
            super::super::real::claim_committed_default(fake_tex, super::super::real::CommittedOwner::TrackedSampledTexture),
            512 << 10
        );
        let with_tex = snapshot_for_device(raw);
        assert_eq!(row(&with_tex, "tracked committed sampled textures"), base_tex + (512 << 10));
        assert_eq!(row(&with_tex, "other committed DEFAULT"), base_other);
        assert_eq!(with_tex.counted(Kind::Video), base_total + (512 << 10));
        assert_eq!(super::super::real::take_committed_default_for_test(fake_tex), Some((raw as usize, 512 << 10)));
        let after_tex = snapshot_for_device(raw);
        assert_eq!(row(&after_tex, "tracked committed sampled textures"), base_tex);
        assert_eq!(after_tex.counted(Kind::Video), base_total);
    }
}

#[test]
fn committed_default_owner_reclassification_never_double_counts() {
    use super::super::real::CommittedOwner;
    let dev = 0x7100_0001usize;
    let r_twin = 0x7100_1001usize;
    let r_tex = 0x7100_1002usize;
    let r_other = 0x7100_1003usize;
    let r_tp = 0x7100_1004usize;
    let r_sc = 0x7100_1005usize;
    super::super::real::note_committed_default_for_test(r_twin, dev, 256 << 10);
    super::super::real::note_committed_default_for_test(r_tex, dev, 512 << 10);
    super::super::real::note_committed_default_for_test(r_other, dev, 128 << 10);
    super::super::real::note_committed_default_for_test(r_tp, dev, 1024 << 10);
    super::super::real::note_committed_default_for_test(r_sc, dev, 512 << 10);

    assert_eq!(super::super::real::other_committed_default_bytes_for(dev), 2432 << 10);
    assert_eq!(super::super::real::depth_twin_bytes_for(dev), 0);

    assert_eq!(super::super::real::claim_committed_default(r_twin, CommittedOwner::DepthTwin), 256 << 10);
    assert_eq!(super::super::real::claim_committed_default(r_tex, CommittedOwner::TrackedSampledTexture), 512 << 10);
    assert_eq!(super::super::real::claim_committed_default(r_tp, CommittedOwner::TwoPass), 1024 << 10);
    assert_eq!(super::super::real::claim_committed_default(r_sc, CommittedOwner::SplitScratch), 512 << 10);

    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::DepthTwin), 256 << 10);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::TrackedSampledTexture), 512 << 10);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::TwoPass), 1024 << 10);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::SplitScratch), 512 << 10);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::Other), 128 << 10);

    assert_eq!(super::super::real::claim_committed_default(r_tp, CommittedOwner::LetGo), 1024 << 10);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::TwoPass), 0);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::LetGo), 1024 << 10);
    assert_eq!(super::super::real::committed_default_bytes_for(dev, CommittedOwner::Other), 128 << 10);

    assert_eq!(super::super::real::take_committed_default_for_test(r_twin), Some((dev, 256 << 10)));
    assert_eq!(super::super::real::take_committed_default_for_test(r_tex), Some((dev, 512 << 10)));
    assert_eq!(super::super::real::take_committed_default_for_test(r_other), Some((dev, 128 << 10)));
    assert_eq!(super::super::real::take_committed_default_for_test(r_tp), Some((dev, 1024 << 10)));
    assert_eq!(super::super::real::take_committed_default_for_test(r_sc), Some((dev, 512 << 10)));
    assert_eq!(super::super::real::depth_twin_bytes_for(dev), 0);
    assert_eq!(super::super::real::other_committed_default_bytes_for(dev), 0);
}

#[test]
fn line_renders_put_aside_pc_allocators_when_present() {
    let s = Snapshot {
        aside_allocators: Some(7),
        ..Default::default()
    };
    assert!(s.line().ends_with("; put-aside PC allocators 7"), "{}", s.line());
}

#[test]
fn view_at_textures_is_a_sub_figure_not_added_to_video_total() {
    const M: u64 = 1 << 20;
    let s = Snapshot {
        local: Some(Segment { usage: 6_000 * M, budget: 8_000 * M }),
        parts: vec![
            Part::new("tracked committed sampled textures", Kind::Video, 1_200 * M),
            Part::new("small-texture heaps", Kind::Video, 500 * M),
        ],
        view_at_textures: Some(900 * M),
        ..Default::default()
    };
    assert_eq!(s.counted(Kind::Video), 1_700 * M);
    assert_eq!(s.other(Kind::Video), Some((4_300 * M) as i64));
    let line = s.line();
    assert!(line.contains("other (driver + unnamed) 4300"), "{line}");
    assert!(line.ends_with("; view-at textures 900"), "{line}");
}

#[test]
fn other_mem_sweep_disjoint_attribution_does_not_double_count() {
    use va_sweep::{KnownRanges, RawVaRegion, classify_va_regions};
    use std::collections::HashSet;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE,
    };

    const M: usize = 1 << 20;
    let known = KnownRanges {
        uma_committed: vec![(0x10_0000_0000, 100 * M)],
        uma_sparse: vec![(0x11_0000_0000, 64 * M)],
        // Aperture covers both committed and sparse plus an extra view window.
        uma_aperture: vec![(0x10_0000_0000, 3 * (1usize << 32))],
        // Overlapping kernelx region must not double-count bytes already attributed to UMA.
        kernelx_gpu_fallback: vec![(0x10_0000_0000, 10 * M), (0x20_0000_0000, 32 * M)],
        kernelx_cpu_plain: vec![(0x30_0000_0000, 24 * M)],
        kernelx_phys_pool: vec![(0x40_0000_0000, 16 * M)],
        ..Default::default()
    };
    let heap_roots = HashSet::from([0x60_0000_0000usize]);
    let regions = vec![
        RawVaRegion { base: 0x10_0000_0000, alloc_base: 0x10_0000_0000, size: 100 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x11_0000_0000, alloc_base: 0x11_0000_0000, size: 20 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x12_0000_0000, alloc_base: 0x12_0000_0000, size: 4 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x20_0000_0000, alloc_base: 0x20_0000_0000, size: 32 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x30_0000_0000, alloc_base: 0x30_0000_0000, size: 24 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x40_0000_0000, alloc_base: 0x40_0000_0000, size: 16 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        // Two unknown private bases (one split across two committed regions + reserve, one heap root).
        RawVaRegion { base: 0x50_0000_0000, alloc_base: 0x50_0000_0000, size: 40 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x50_0280_0000, alloc_base: 0x50_0000_0000, size: 10 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READONLY },
        RawVaRegion { base: 0x50_0320_0000, alloc_base: 0x50_0000_0000, size: 14 * M, state: MEM_RESERVE, mem_type: MEM_PRIVATE, protect: 0 },
        RawVaRegion { base: 0x60_0000_0000, alloc_base: 0x60_0000_0000, size: 30 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        // Large mapped and image regions.
        RawVaRegion { base: 0x70_0000_0000, alloc_base: 0x70_0000_0000, size: 48 * M, state: MEM_COMMIT, mem_type: MEM_MAPPED, protect: PAGE_READONLY },
        RawVaRegion { base: 0x80_0000_0000, alloc_base: 0x80_0000_0000, size: 12 * M, state: MEM_COMMIT, mem_type: MEM_IMAGE, protect: PAGE_READONLY },
    ];

    let s = classify_va_regions(&regions, &known, &heap_roots);
    let mb = |b: u64| b >> 20;
    assert_eq!(mb(s.uma_committed), 100);
    assert_eq!(mb(s.uma_sparse), 20);
    assert_eq!(mb(s.uma_other_aperture), 4);
    assert_eq!(mb(s.kernelx_gpu_fallback), 32);
    assert_eq!(mb(s.kernelx_cpu_plain), 24);
    assert_eq!(mb(s.kernelx_phys_pool), 16);
    assert_eq!(mb(s.unknown_private), 80);
    assert_eq!(
        s.uma_committed
            + s.uma_sparse
            + s.uma_other_aperture
            + s.kernelx_gpu_fallback
            + s.kernelx_cpu_plain
            + s.kernelx_phys_pool
            + s.unknown_private,
        s.va_commit_private
    );
    assert_eq!(mb(s.va_commit_mapped), 48);
    assert_eq!(mb(s.va_commit_image), 12);
    assert_eq!(s.unknown_private_base_count, 2);
    assert_eq!(s.top_unknown_bases.len(), 2);
    assert_eq!(s.top_unknown_bases[0].alloc_base, 0x50_0000_0000);
    assert_eq!(mb(s.top_unknown_bases[0].committed), 50);
    assert_eq!(mb(s.top_unknown_bases[0].reserved), 14);
    assert_eq!(s.top_unknown_bases[0].regions, 2);
    assert_eq!(s.top_unknown_bases[0].dominant_protect, PAGE_READWRITE);
    assert!(!s.top_unknown_bases[0].is_heap_root);
    assert_eq!(s.top_unknown_bases[1].alloc_base, 0x60_0000_0000);
    assert!(s.top_unknown_bases[1].is_heap_root);
    assert_eq!(s.top_mapped_bases.len(), 1);
    assert_eq!(mb(s.top_mapped_bases[0].committed), 48);

    let lines = s.format_lines("60s");
    assert!(lines[0].contains("other-mem sweep (60s,"), "{}", lines[0]);
    assert!(lines[0].contains("unknown_private 80 MB across 2 bases"), "{}", lines[0]);
    assert!(lines.iter().any(|l| l.contains("unknown priv #1: base=0x5000000000 commit=50 MB res=14 MB")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("unknown priv #2: base=0x6000000000") && l.contains("[heap-root]")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("large mapped #1: base=0x7000000000 commit=48 MB")), "{lines:?}");
}

#[test]
fn other_mem_sweep_live_process_captures_heaps_and_private_alloc() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const SIZE: usize = 16 << 20;
    struct FreeGuard(*mut std::ffi::c_void);
    impl Drop for FreeGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    VirtualFree(self.0, 0, MEM_RELEASE);
                }
            }
        }
    }

    let ptr = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!ptr.is_null(), "VirtualAlloc(16 MiB) failed");
    let _guard = FreeGuard(ptr);
    let base = ptr as usize;

    // Default (UCL_OTHER_MEM_SWEEP_HEAP unset): skips HeapSummary lock while still reporting
    // heap_count and full VA commit breakdown.
    let sweep = va_sweep::capture();
    assert!(sweep.heaps.heap_count > 0, "expected at least one Win32 process heap");
    assert!(
        sweep.heaps.default_heap.is_none(),
        "HeapSummary must be skipped by default unless UCL_OTHER_MEM_SWEEP_HEAP=1"
    );
    assert!(sweep.va_commit_private >= SIZE as u64);
    assert!(sweep.unknown_private >= SIZE as u64);
    let found = sweep.top_unknown_bases.iter().find(|b| b.alloc_base == base);
    assert!(
        found.is_some_and(|b| b.committed == SIZE as u64 && b.dominant_protect == PAGE_READWRITE),
        "16 MiB private VirtualAlloc base {base:#x} not found in top_unknown_bases: {:?}",
        sweep.top_unknown_bases
    );
    let lines = sweep.format_lines("test");
    assert!(lines.iter().any(|l| l.contains("other-mem sweep (test,")), "{lines:?}");

    // Its content: 256 pieces, one with mixed bytes, one filled with a value, one unreadable.
    const PIECE: usize = 64 << 10;
    let whole = found.unwrap().whole;
    assert_eq!(whole, Some((base, base + SIZE)));
    unsafe {
        *(ptr as *mut u8).add(3 * PIECE + 1) = 0xab;
        std::ptr::write_bytes((ptr as *mut u8).add(9 * PIECE), 0x55, PIECE);
        let mut old = 0;
        windows_sys::Win32::System::Memory::VirtualProtect(ptr, PIECE, windows_sys::Win32::System::Memory::PAGE_NOACCESS, &mut old);
    }
    let c = va_sweep::block_content(&crate::gpu::nv_shader_heap::Rpm, whole.unwrap(), SIZE, std::time::Duration::from_secs(60));
    assert_eq!((c.unread, c.zero, c.filled, c.mixed), (1, 253, 1, 1));
    assert_eq!((c.nonzero, c.scanned, c.skipped), (Some((3 * PIECE, 9 * PIECE)), SIZE, 0));

    // Opt-in (UCL_OTHER_MEM_SWEEP_HEAP=1): queries default-heap HeapSummary cleanly.
    let _heap_on = va_sweep::set_other_mem_sweep_heap_enabled_for_test(true);
    let sweep_heap = va_sweep::capture();
    let def = sweep_heap
        .heaps
        .default_heap
        .expect("HeapSummary should succeed on default process heap when opted in");
    assert!(def.committed > 0, "expected positive committed default-heap bytes");
}

/// Only a block whose unknown bytes are one whole region from its base on is read, and nothing
/// outside that region; the byte and the time budget end the reading.
#[test]
fn other_mem_sweep_reads_only_a_whole_unknown_block() {
    use va_sweep::{KnownRanges, RawVaRegion, block_content, classify_va_regions};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE, PAGE_READWRITE};

    const M: usize = 1 << 20;
    const PIECE: usize = 64 << 10;
    const LONG: std::time::Duration = std::time::Duration::from_secs(60);
    /// Zeros in `.0...1`; a read of anything else is a mistake.
    struct Only(usize, usize, std::cell::Cell<usize>);
    impl crate::gpu::nv_shader_heap::Mem for Only {
        fn read(&self, at: usize, out: &mut [u8]) -> bool {
            assert!(at >= self.0 && at + out.len() <= self.1, "read {at:#x} + {:#x}", out.len());
            self.2.set(self.2.get() + out.len());
            out.fill(0);
            true
        }
    }
    let region = |base, alloc_base, size, state| RawVaRegion { base, alloc_base, size, state, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE };
    let known = KnownRanges {
        // the first 4 MiB of one block, 4 MiB in the middle of another
        kernelx_phys_pool: vec![(0x20_0000_0000, 4 * M), (0x30_0100_0000, 4 * M)],
        ..Default::default()
    };
    let regions = vec![
        // 4 MiB reserved before the committed part
        region(0x10_0000_0000, 0x10_0000_0000, 4 * M, MEM_RESERVE),
        region(0x10_0040_0000, 0x10_0000_0000, 64 * M, MEM_COMMIT),
        region(0x20_0000_0000, 0x20_0000_0000, 60 * M, MEM_COMMIT),
        region(0x30_0000_0000, 0x30_0000_0000, 56 * M, MEM_COMMIT),
        // two regions
        region(0x40_0000_0000, 0x40_0000_0000, 30 * M, MEM_COMMIT),
        region(0x40_0200_0000, 0x40_0000_0000, 20 * M, MEM_COMMIT),
        // the smallest of them, and the only one to read
        region(0x50_0000_0000, 0x50_0000_0000, 16 * M, MEM_COMMIT),
        // too small
        region(0x60_0000_0000, 0x60_0000_0000, 8 * M, MEM_COMMIT),
    ];
    let s = classify_va_regions(&regions, &known, &Default::default());
    assert_eq!(s.top_unknown_bases.len(), 6);
    let (i, b, range) = s.content_block().expect("the whole block");
    assert_eq!((i, b.alloc_base, range), (4, 0x50_0000_0000, (0x50_0000_0000, 0x50_0000_0000 + 16 * M)));

    let mem = Only(range.0, range.1, Default::default());
    let c = block_content(&mem, range, 512 * M, LONG);
    assert_eq!((c.zero, c.nonzero, c.scanned, c.skipped, mem.2.get()), (256, None, 16 * M, 0, 16 * M));
    // a last piece shorter than 64 KiB
    let c = block_content(&mem, (range.0, range.0 + PIECE + 0x1000), 512 * M, LONG);
    assert_eq!((c.zero, c.scanned, c.skipped), (2, PIECE + 0x1000, 0));
    let c = block_content(&mem, range, 4 * M, LONG);
    assert_eq!((c.zero, c.scanned, c.skipped), (64, 4 * M, 12 * M), "the byte budget");
    let c = block_content(&mem, range, PIECE + 1, LONG);
    assert_eq!((c.zero, c.scanned, c.skipped), (2, PIECE + 1, 16 * M - PIECE - 1), "a budget that ends inside a piece");
    let c = block_content(&mem, range, 512 * M, std::time::Duration::ZERO);
    assert_eq!((c.zero, c.scanned, c.skipped), (0, 0, 16 * M), "the time budget");
}

#[test]
fn other_mem_sweep_breaks_down_unknown_private_by_protection() {
    use va_sweep::{KnownRanges, RawVaRegion, classify_va_regions};
    use std::collections::HashSet;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE,
        PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY,
    };

    const M: usize = 1 << 20;
    let known = KnownRanges {
        uma_committed: vec![(0x10_0000_0000, 20 * M)],
        ..Default::default()
    };
    let regions = vec![
        // Known UMA, reserved private, and mapped regions must not contribute to unknown_priv_*.
        RawVaRegion { base: 0x10_0000_0000, alloc_base: 0x10_0000_0000, size: 20 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x11_0000_0000, alloc_base: 0x11_0000_0000, size: 64 * M, state: MEM_RESERVE, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x12_0000_0000, alloc_base: 0x12_0000_0000, size: 16 * M, state: MEM_COMMIT, mem_type: MEM_MAPPED, protect: PAGE_READWRITE | PAGE_WRITECOMBINE },
        // RW (plain)
        RawVaRegion { base: 0x20_0000_0000, alloc_base: 0x20_0000_0000, size: 32 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        // RW+WC (0x404)
        RawVaRegion { base: 0x21_0000_0000, alloc_base: 0x21_0000_0000, size: 16 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE | PAGE_WRITECOMBINE },
        // RX / RWX / X / XWC -> unknown_priv_rx (8 + 4 + 2 + 1 = 15 MB)
        RawVaRegion { base: 0x22_0000_0000, alloc_base: 0x22_0000_0000, size: 8 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_EXECUTE_READ },
        RawVaRegion { base: 0x22_0080_0000, alloc_base: 0x22_0000_0000, size: 4 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_EXECUTE_READWRITE },
        RawVaRegion { base: 0x22_00C0_0000, alloc_base: 0x22_0000_0000, size: 2 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_EXECUTE },
        RawVaRegion { base: 0x22_00E0_0000, alloc_base: 0x22_0000_0000, size: 1 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_EXECUTE_WRITECOPY },
        // RO (plain)
        RawVaRegion { base: 0x23_0000_0000, alloc_base: 0x23_0000_0000, size: 10 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READONLY },
        // other: RW+NC, RO+WC, RW+G, WC_COPY, NA (5 + 3 + 2 + 1 + 1 = 12 MB)
        RawVaRegion { base: 0x24_0000_0000, alloc_base: 0x24_0000_0000, size: 5 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE | PAGE_NOCACHE },
        RawVaRegion { base: 0x24_0050_0000, alloc_base: 0x24_0000_0000, size: 3 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READONLY | PAGE_WRITECOMBINE },
        RawVaRegion { base: 0x24_0080_0000, alloc_base: 0x24_0000_0000, size: 2 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE | PAGE_GUARD },
        RawVaRegion { base: 0x24_00A0_0000, alloc_base: 0x24_0000_0000, size: 1 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_WRITECOPY },
        RawVaRegion { base: 0x24_00B0_0000, alloc_base: 0x24_0000_0000, size: 1 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_NOACCESS },
    ];

    let s = classify_va_regions(&regions, &known, &HashSet::new());
    let mb = |b: u64| b >> 20;
    assert_eq!(mb(s.unknown_priv_rw), 32);
    assert_eq!(mb(s.unknown_priv_rw_wc), 16);
    assert_eq!(mb(s.unknown_priv_rx), 15);
    assert_eq!(mb(s.unknown_priv_ro), 10);
    assert_eq!(mb(s.unknown_priv_other), 12);
    assert_eq!(
        s.unknown_priv_rw
            + s.unknown_priv_rw_wc
            + s.unknown_priv_rx
            + s.unknown_priv_ro
            + s.unknown_priv_other,
        s.unknown_private
    );
    assert_eq!(mb(s.unknown_private), 85);

    let lines = s.format_lines("60s");
    assert!(
        lines.iter().any(|l| l == "other-mem sweep (60s) unknown_priv_by_prot: RW 32 MB, RW+WC 16 MB, RX 15 MB, RO 10 MB, other 12 MB"),
        "{lines:?}"
    );
}

#[test]
fn parse_activity_env_treats_explicit_zero_and_off_as_disabled() {
    for off in [None, Some(""), Some("  "), Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some("no")] {
        assert!(!parse_activity_env(off), "expected disabled for {off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("true"), Some("yes"), Some("on")] {
        assert!(parse_activity_env(on), "expected enabled for {on:?}");
    }
}

#[test]
fn exact_byte_sum_identity_holds_for_all_kinds_and_uma_routing() {
    const M: u64 = 1 << 20;
    let commit_total = 10_000 * M + 123_456;
    let video_total = 4_382 * M + 777;
    let nl_total = 512 * M + 999_999;
    let s = Snapshot {
        commit: Some(commit_total),
        local: Some(Segment { usage: video_total, budget: 4_464 * M }),
        non_local: Some(Segment { usage: nl_total, budget: 8_192 * M }),
        parts: vec![
            Part::new("UMA window", Kind::Commit, 3_072 * M + 513),
            Part::new("D3D12 heaps", Kind::Commit, 4_894 * M + 1024),
            Part::counted("deferred fallback committed", Kind::Video, 240 * M + 333, 267),
            Part::counted("title heaps", Kind::Video, 52 * M + 7, 14),
            Part::counted("internal helper heaps", Kind::Video, 6 * M + 4096, 5),
            Part::counted("internal committed DEFAULT", Kind::Video, 12 * M + 111, 9),
            Part::counted("other committed DEFAULT", Kind::Video, 100 * M + 222, 42),
            Part::counted("aligned CBV ring", Kind::NonLocal, 64 * M + 1, 1),
            Part::counted("non-DEFAULT committed", Kind::NonLocal, 512 * M + 1000, 31),
        ],
        aside_allocators: Some(3),
        live_psos: Some((1234, 8 * M)),
        view_at_textures: None,
    };
    for (kind, total) in [
        (Kind::Commit, commit_total),
        (Kind::Video, video_total),
        (Kind::NonLocal, nl_total),
    ] {
        let other = s.other(kind).expect("other must be Some");
        assert_eq!(
            i128::from(s.counted(kind)) + i128::from(other),
            i128::from(total),
            "exact byte identity failed for {kind:?}"
        );
    }
    // Negative remainder still satisfies the exact byte identity.
    assert!(s.other(Kind::NonLocal).unwrap() < 0);
    let line = s.line();
    assert!(line.contains("deferred fallback committed 240 [n=267]"), "{line}");
    assert!(line.contains("title heaps 52 [n=14]"), "{line}");
    assert!(line.contains("internal committed DEFAULT 12 [n=9]"), "{line}");
    assert!(line.contains("UMA window 3072,"), "{line}");
    assert!(line.contains("; put-aside PC allocators 3; live PSOs 1234 (8 MB DXIL)"), "{line}");

    // Zero-budget UMA routes staging/non-DEFAULT/L0 rows into Kind::Video so non-local other == 0.
    assert_eq!(staging_kind_for(Some(Segment { usage: 0, budget: 0 })), Kind::Video);
    assert_eq!(staging_kind_for(Some(Segment { usage: 1, budget: 100 })), Kind::NonLocal);
    assert_eq!(staging_kind_for(None), Kind::NonLocal);
    let uma_snap = Snapshot {
        local: Some(Segment { usage: 4_382 * M, budget: 4_464 * M }),
        non_local: Some(Segment { usage: 0, budget: 0 }),
        parts: vec![
            Part::counted("aligned CBV ring", staging_kind_for(Some(Segment { usage: 0, budget: 0 })), 64 * M, 1),
            Part::new("texture upload staging", staging_kind_for(Some(Segment { usage: 0, budget: 0 })), 9 * M),
        ],
        ..Default::default()
    };
    assert_eq!(uma_snap.other(Kind::NonLocal), Some(0));
    assert_eq!(i128::from(uma_snap.counted(Kind::Video)) + i128::from(uma_snap.other(Kind::Video).unwrap()), i128::from(4_382 * M));
}

#[test]
fn named_trackers_account_and_shrink_without_double_counting() {
    use super::super::real::{
        CommittedOwner, claim_committed_default, committed_default_stats_for,
        committed_non_default_stats_for, exclude_committed_non_default,
        forget_tracked_heap_for_test, note_committed_default_for_test,
        note_committed_non_default_for_test, note_tracked_heap_for_test,
        take_committed_default_for_test, take_committed_non_default_for_test,
        title_heap_stats_for,
    };
    const M: u64 = 1 << 20;
    let dev = 0x7777_4353_0001usize;
    let r_def = 0x7777_4353_1001usize;
    let r_nd1 = 0x7777_4353_2001usize;
    let r_nd2 = 0x7777_4353_2002usize;
    let h_vid = 0x7777_4353_3001usize;
    let h_nl = 0x7777_4353_3002usize;

    // 1. CommittedOwner::InternalHelper moves out of Other with zero double-counting and shrinks to 0.
    note_committed_default_for_test(r_def, dev, 12 * M);
    assert_eq!(committed_default_stats_for(dev, CommittedOwner::Other), (12 * M, 1));
    assert_eq!(committed_default_stats_for(dev, CommittedOwner::InternalHelper), (0, 0));
    assert_eq!(claim_committed_default(r_def, CommittedOwner::InternalHelper), 12 * M);
    assert_eq!(committed_default_stats_for(dev, CommittedOwner::Other), (0, 0));
    assert_eq!(committed_default_stats_for(dev, CommittedOwner::InternalHelper), (12 * M, 1));
    assert_eq!(take_committed_default_for_test(r_def), Some((dev, 12 * M)));
    assert_eq!(committed_default_stats_for(dev, CommittedOwner::InternalHelper), (0, 0));

    // 2. Non-DEFAULT committed tracker increments, excludes L0-promoted resources, and shrinks to 0.
    note_committed_non_default_for_test(r_nd1, dev, 8 * M);
    note_committed_non_default_for_test(r_nd2, dev, 16 * M);
    assert_eq!(committed_non_default_stats_for(dev), (24 * M, 2));
    exclude_committed_non_default(r_nd1);
    assert_eq!(committed_non_default_stats_for(dev), (16 * M, 1));
    assert_eq!(take_committed_non_default_for_test(r_nd2), Some((dev, 16 * M)));
    assert_eq!(committed_non_default_stats_for(dev), (0, 0));

    // 3. Title heap tracker splits video vs non-DEFAULT and shrinks cleanly to 0.
    note_tracked_heap_for_test(h_vid, dev, 32 * M, true);
    note_tracked_heap_for_test(h_nl, dev, 20 * M, false);
    assert_eq!(title_heap_stats_for(dev), ((32 * M, 1), (20 * M, 1)));
    forget_tracked_heap_for_test(h_vid);
    forget_tracked_heap_for_test(h_nl);
    assert_eq!(title_heap_stats_for(dev), ((0, 0), (0, 0)));
}

#[test]
fn va_sweep_names_known_ranges_buckets_all_unknowns_and_reports_threads_xmem() {
    use va_sweep::{KnownRanges, RawVaRegion, classify_va_regions};
    use std::collections::HashSet;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE};

    const M: usize = 1 << 20;
    const K: usize = 1 << 10;
    let known = KnownRanges {
        // title_window is nested inside uma_committed; must partition cleanly without double-counting.
        title_window: vec![(0x20_0000_0000, 128 * M)],
        uma_committed: vec![(0x20_0000_0000, 512 * M)],
        program_image: vec![(0x10_1000_0000, 176 * M)],
        audio: vec![(0x14_4200_0000, 251 * M)],
        ballast: vec![(0x14_8400_0000, 32 * M)],
        ..Default::default()
    };
    let mut regions = vec![
        RawVaRegion { base: 0x20_0000_0000, alloc_base: 0x20_0000_0000, size: 512 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x10_1000_0000, alloc_base: 0x10_1000_0000, size: 176 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x14_4200_0000, alloc_base: 0x14_4200_0000, size: 251 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
        RawVaRegion { base: 0x14_8400_0000, alloc_base: 0x14_8400_0000, size: 32 * M, state: MEM_COMMIT, mem_type: MEM_PRIVATE, protect: PAGE_READWRITE },
    ];
    // Add 25 unknown private bases (> TOP_UNKNOWN_LIMIT = 20) spanning multiple size buckets.
    let sizes = [
        70 * M, 40 * M, 32 * M, 20 * M, 16 * M,
        15 * M, 15 * M, 12 * M, 8 * M, 6 * M,
        4 * M, 3 * M, 2 * M, 2 * M, 1 * M,
        512 * K, 512 * K, 256 * K, 128 * K, 128 * K,
        64 * K, 32 * K, 16 * K, 8 * K, 4 * K,
    ];
    assert_eq!(sizes.len(), 25);
    for (i, sz) in sizes.into_iter().enumerate() {
        let base = 0x50_0000_0000 + i * 0x1000_0000;
        regions.push(RawVaRegion {
            base,
            alloc_base: base,
            size: sz,
            state: MEM_COMMIT,
            mem_type: MEM_PRIVATE,
            protect: PAGE_READWRITE,
        });
    }

    let mut s = classify_va_regions(&regions, &known, &HashSet::new());
    s.thread_count = Some(42);
    s.xmem_live_bytes = 17 * M as u64;

    assert_eq!(s.title_window, 128 * M as u64);
    assert_eq!(s.uma_committed, 384 * M as u64);
    assert_eq!(s.program_image, 176 * M as u64);
    assert_eq!(s.audio, 251 * M as u64);
    assert_eq!(s.ballast, 32 * M as u64);

    let accounted = s.title_window
        + s.uma_committed
        + s.uma_sparse
        + s.uma_other_aperture
        + s.kernelx_gpu_fallback
        + s.kernelx_cpu_plain
        + s.kernelx_phys_pool
        + s.program_image
        + s.audio
        + s.ballast
        + s.unknown_private;
    assert_eq!(accounted, s.va_commit_private);

    assert_eq!(s.top_unknown_bases.len(), 20);
    assert_eq!(s.unknown_private_base_count, 25);
    let bucket_count: usize = s.unknown_priv_by_size.iter().map(|b| b.count).sum();
    let bucket_bytes: u64 = s.unknown_priv_by_size.iter().map(|b| b.bytes).sum();
    assert_eq!(bucket_count, 25);
    assert_eq!(bucket_bytes, s.unknown_private);
    assert_eq!(s.unknown_priv_by_size[0].count, 1); // >=64M (70M)
    assert_eq!(s.unknown_priv_by_size[1].count, 2); // 32-64M (40M, 32M)
    assert_eq!(s.unknown_priv_by_size[2].count, 2); // 16-32M (20M, 16M)
    assert_eq!(s.unknown_priv_by_size[3].count, 4); // 8-16M (15, 15, 12, 8)
    assert_eq!(s.unknown_priv_by_size[4].count, 2); // 4-8M (6, 4)
    assert_eq!(s.unknown_priv_by_size[5].count, 4); // 1-4M (3, 2, 2, 1)
    assert_eq!(s.unknown_priv_by_size[6].count, 3); // 256K-1M (512K, 512K, 256K)
    assert_eq!(s.unknown_priv_by_size[7].count, 3); // 64-256K (128K, 128K, 64K)
    assert_eq!(s.unknown_priv_by_size[8].count, 4); // <64K (32K, 16K, 8K, 4K)

    let lines = s.format_lines("test");
    assert!(lines[0].contains("title_window 128 MB"), "{}", lines[0]);
    assert!(lines[0].contains("program_image 176 MB"), "{}", lines[0]);
    assert!(lines[0].contains("audio 251 MB"), "{}", lines[0]);
    assert!(lines[0].contains("ballast 32 MB"), "{}", lines[0]);
    assert!(lines[0].contains("threads 42; xmem_live 17 MB"), "{}", lines[0]);
    assert!(lines.iter().any(|l| l.starts_with("other-mem sweep (test) unknown_priv_by_size:") && l.contains("[total 25 bases,")), "{lines:?}");

    let live = va_sweep::capture();
    assert!(live.thread_count.is_some_and(|n| n >= 1), "expected live thread count >= 1, got {:?}", live.thread_count);
}

#[test]
fn real_device_named_owners_grow_by_exact_size_and_return_on_release() {
    const CHILD: &str = "UCL_TEST_MEMORY_REPORT_REAL_OWNERS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::memory_report::tests::real_device_named_owners_grow_by_exact_size_and_return_on_release",
            CHILD,
            "real-device named-owners memory report child test failed",
        );
        return;
    }
    use std::collections::BTreeMap;
    use windows::core::Interface;
    use windows::Win32::Foundation::E_INVALIDARG;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    if !super::super::late_release::enabled() {
        crate::gpu::recomp::runner::child_skip("UCL_LATE_RELEASE=0");
    }
    let _warp_guard = super::super::bind::lock_warp_tests_for_test();
    let _track_guard = super::super::real::ForceCommittedTrackingGuard::enter();
    let _global = super::super::vram::test_local_budget_global_lock();
    let _budget = super::super::vram::set_test_local_budget(Some(4_096 << 20), None);
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::child_skip("no DXGI factory");
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::child_skip("no WARP adapter");
        };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::child_skip("no WARP D3D12 device");
        }
        let dev = dev.unwrap();
        let raw = dev.as_raw();
        super::super::real::adopt(raw, super::super::real::Kind::Device);
        super::super::late_release::drain_known(true);

        let snap_map = |s: &Snapshot| -> BTreeMap<(&'static str, u8), (u64, Option<u64>)> {
            let k = |kind: Kind| match kind { Kind::Video => 0u8, Kind::NonLocal => 1u8, Kind::Commit => 2u8 };
            s.parts.iter().map(|p| ((p.owner, k(p.kind)), (p.bytes, p.count))).collect()
        };
        let assert_only_delta = |before: &Snapshot, after: &Snapshot, target_owner: &'static str, target_kind: Kind, delta_bytes: u64, delta_count: i64, label: &str| {
            let m0 = snap_map(before);
            let m1 = snap_map(after);
            let k = |kind: Kind| match kind { Kind::Video => 0u8, Kind::NonLocal => 1u8, Kind::Commit => 2u8 };
            let target_key = (target_owner, k(target_kind));
            for (&key, &(b0, c0)) in &m0 {
                let &(b1, c1) = m1.get(&key).expect("row must remain present");
                if key == target_key {
                    assert_eq!(b1, b0 + delta_bytes, "{label}: {target_owner} bytes mismatch");
                    if let (Some(n0), Some(n1)) = (c0, c1) {
                        assert_eq!(n1 as i128, n0 as i128 + delta_count as i128, "{label}: {target_owner} count mismatch");
                    }
                } else if key.1 == k(Kind::Commit) {
                    // Process commit / DXGI heap charge may drift slightly; only assert D3D12 owner rows are disjoint.
                    continue;
                } else {
                    assert_eq!((b1, c1), (b0, c0), "{label}: unexpected change in unrelated row {key:?}: before=({b0},{c0:?}) after=({b1},{c1:?})");
                }
            }
        };

        const M: u64 = 1 << 20;
        let base = snapshot_for_device(raw);
        let sk = staging_kind_for(base.non_local);

        // 1. Title DEFAULT heap (1 MiB) -> ONLY "title heaps" grows.
        {
            let mut h: Option<ID3D12Heap> = None;
            let hd = D3D12_HEAP_DESC {
                SizeInBytes: M,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            dev.CreateHeap(&hd, &mut h).expect("DEFAULT heap");
            let h = h.unwrap();
            let during = snapshot_for_device(raw);
            assert_only_delta(&base, &during, "title heaps", Kind::Video, M, 1, "title DEFAULT heap");
            drop(h);
        }
        let after_def_heap = snapshot_for_device(raw);
        assert_only_delta(&base, &after_def_heap, "title heaps", Kind::Video, 0, 0, "after drop title DEFAULT heap");

        // 2. Title UPLOAD heap (1 MiB) -> ONLY "title non-DEFAULT heaps" grows.
        {
            let mut h: Option<ID3D12Heap> = None;
            let hd = D3D12_HEAP_DESC {
                SizeInBytes: M,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            dev.CreateHeap(&hd, &mut h).expect("UPLOAD heap");
            let h = h.unwrap();
            let during = snapshot_for_device(raw);
            assert_only_delta(&base, &during, "title non-DEFAULT heaps", sk, M, 1, "title UPLOAD heap");
            drop(h);
        }
        let after_upl_heap = snapshot_for_device(raw);
        assert_only_delta(&base, &after_upl_heap, "title non-DEFAULT heaps", sk, 0, 0, "after drop title UPLOAD heap");

        // 3. Non-DEFAULT committed buffer (1 MiB UPLOAD) -> ONLY "non-DEFAULT committed" grows.
        {
            let mut buf: Option<ID3D12Resource> = None;
            let bd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: M,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &bd,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )
            .expect("UPLOAD committed buf");
            let buf = buf.unwrap();
            let during = snapshot_for_device(raw);
            assert_only_delta(&base, &during, "non-DEFAULT committed", sk, M, 1, "non-DEFAULT committed buf");
            drop(buf);
        }
        super::super::late_release::drain_known(true);
        let after_nd = snapshot_for_device(raw);
        assert_only_delta(&base, &after_nd, "non-DEFAULT committed", sk, 0, 0, "after drop non-DEFAULT committed buf");

        // 4. L0 texture -> excluded from "non-DEFAULT committed", ONLY "L0 spilled textures" grows.
        {
            let td = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, None, &mut tex)
                .expect("CUSTOM L0 tex");
            let tex = tex.unwrap();
            let actual = dev.GetResourceAllocationInfo(0, &[td]).SizeInBytes;
            assert!(actual > 0);
            super::super::vram::track_live_l0_resource(tex.as_raw() as usize, actual);
            let during = snapshot_for_device(raw);
            assert_only_delta(&base, &during, "L0 spilled textures", sk, actual, 0, "L0 texture");
            drop(tex);
        }
        super::super::late_release::drain_known(true);
        let after_l0 = snapshot_for_device(raw);
        assert_only_delta(&base, &after_l0, "L0 spilled textures", sk, 0, 0, "after drop L0 texture");

        // 5. Large deferred array texture whose reserved path is refused ->
        //    ONLY "deferred fallback committed" grows; retiring fallback does NOT bump
        //    late_release::held_bytes_for (128 MiB cap untouched), while report's "late_release"
        //    row shows it until drain.
        let ph_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 6,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let mut ph_opt: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &ph_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut ph_opt,
        )
        .expect("placeholder");
        let ph = ph_opt.unwrap();
        let ph_raw = ph.as_raw() as usize;
        let base_ph = snapshot_for_device(raw);
        let arr_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 6,
            MipLevels: 8,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let expected_arr_bytes = dev.GetResourceAllocationInfo(0, &[arr_desc]).SizeInBytes;
        assert!(expected_arr_bytes > 0);
        super::super::vram::register_deferred_for_test(
            ph_raw,
            raw as usize,
            0x2200_0000,
            arr_desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            expected_arr_bytes,
        );
        let _refuse = super::super::vram::ForceReservedRefuseGuard::enter(E_INVALIDARG.0);
        let mat = super::super::vram::materialize_deferred(ph_raw, false, super::super::vram::MaterializeWhy::Upload);
        assert!(mat.is_some(), "deferred fallback must materialize on WARP");
        drop(mat);
        drop(_refuse);

        let during_fb = snapshot_for_device(raw);
        assert_only_delta(&base_ph, &during_fb, "deferred fallback committed", Kind::Video, expected_arr_bytes, 1, "deferred fallback committed");
        let fb_line = super::super::vram::deferred_fallback_table_line().expect("fallback diagnostic table");
        assert!(fb_line.contains("ReservedCreateRefused"), "{fb_line}");
        assert!(fb_line.contains("layers=6"), "{fb_line}");
        assert!(fb_line.contains("mips=8"), "{fb_line}");
        assert!(fb_line.contains("uploaded=1/1"), "{fb_line}");

        let held_before_drop = super::super::late_release::held_bytes_for(raw as usize);
        let pause = super::super::late_release::PauseReleaseThreadGuard::enter();
        std::thread::sleep(std::time::Duration::from_millis(12));
        drop(ph);
        let held_after_drop = super::super::late_release::held_bytes_for(raw as usize);
        let retiring_snap = snapshot_for_device(raw);
        let ph_bytes = dev.GetResourceAllocationInfo(0, &[ph_desc]).SizeInBytes;
        assert_eq!(
            held_after_drop,
            held_before_drop + ph_bytes,
            "late_release::held_bytes_for must NOT include deferred fallback bytes (128 MiB cap untouched)"
        );
        assert_eq!(
            super::super::vram::retiring_deferred_fallback_bytes_for(raw as usize),
            expected_arr_bytes,
            "retiring deferred fallback bytes must appear in report-only counter"
        );
        let lr_row = |s: &Snapshot| s.parts.iter().find(|p| p.kind == Kind::Video && p.owner == "late_release").map_or(0, |p| p.bytes);
        assert_eq!(lr_row(&retiring_snap), lr_row(&base_ph) + ph_bytes + expected_arr_bytes);
        let fb_row = |s: &Snapshot| s.parts.iter().find(|p| p.kind == Kind::Video && p.owner == "deferred fallback committed").map_or(0, |p| p.bytes);
        assert_eq!(fb_row(&retiring_snap), fb_row(&base_ph));

        drop(pause);
        super::super::late_release::drain_known(true);
        let after_fb = snapshot_for_device(raw);
        assert_eq!(super::super::vram::retiring_deferred_fallback_bytes_for(raw as usize), 0);
        assert_only_delta(&base, &after_fb, "deferred fallback committed", Kind::Video, 0, 0, "after drain deferred fallback");
    }
}

#[test]
fn srv_mip_mask_respects_resource_min_lod_clamp() {
    use windows::Win32::Graphics::Direct3D12::*;
    let mk_arr = |most_detailed: u32, mips: u32, clamp: f32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: most_detailed,
                MipLevels: mips,
                FirstArraySlice: 0,
                ArraySize: 6,
                PlaneSlice: 0,
                ResourceMinLODClamp: clamp,
            },
        },
        ..Default::default()
    };
    let mask_for = super::super::vram::srv_mip_mask_for_desc_for_test;
    // All 8 mips, no clamp -> bits 0..8
    assert_eq!(mask_for(8, Some(&mk_arr(0, u32::MAX, 0.0))), 0b1111_1111);
    // Clamp 2.0 (and fractional 2.9 floored to 2) -> bits 2..8 (6 levels)
    assert_eq!(mask_for(8, Some(&mk_arr(0, u32::MAX, 2.0))), 0b1111_1100);
    assert_eq!(mask_for(8, Some(&mk_arr(0, u32::MAX, 2.9))), 0b1111_1100);
    assert_eq!(mask_for(8, Some(&mk_arr(0, u32::MAX, 2.0))).count_ones(), 6);
    // MostDetailedMip > clamp stays at MostDetailedMip (3..8)
    assert_eq!(mask_for(8, Some(&mk_arr(3, u32::MAX, 2.0))), 0b1111_1000);
    // Explicit MipLevels=4 (0..4) clamped at 2.0 -> bits 2..4
    assert_eq!(mask_for(8, Some(&mk_arr(0, 4, 2.0))), 0b0000_1100);
    // Clamp beyond view range -> 0
    assert_eq!(mask_for(8, Some(&mk_arr(0, 2, 2.0))), 0);
}
