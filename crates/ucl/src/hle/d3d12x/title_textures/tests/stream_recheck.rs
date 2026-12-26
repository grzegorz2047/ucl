use super::*;

#[test]
fn stream_recheck_schedule_catches_late_writes_and_resets_milestones() {
    // (STREAM_RECHECK is shared with the other stream recheck test)
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB RGBA8
    let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
    let size = tex.size() as usize;
    let mut backing = vec![0u8; size];
    let va = backing.as_ptr() as usize;
    let res_id = 0x7410_0001usize;
    let gpu_res_id = 0x7410_0002usize;

    let e_stream = Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        paged: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: false,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed: false,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let e_gpu = Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va: va + size,
        src: va,
        in_gpu_view: false,
        in_view: false,
        paged: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: true,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed: false,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    {
        let mut t = TEXTURES.lock().unwrap();
        let (d1, _) = t.insert(res_id, e_stream);
        let (d2, _) = t.insert(gpu_res_id, e_gpu);
        adjust_pending(d1 + d2);
    }
    let fp0 = unsafe { sample_fingerprint(va, size) };
    {
        let mut g = STREAM_RECHECK.lock().unwrap();
        g.insert(res_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(fp0) });
        g.insert(gpu_res_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(fp0) });
    }

    // Before first milestone (+4 frames -> frame 104), nothing is checked or re-queued.
    backing[size - 16] = 0xAB;
    unsafe { recheck_streamed_unwatched_at(&[], 103) };
    assert!(!TEXTURES.lock().unwrap().by_res.get(&res_id).unwrap().pending);

    // At milestone 0 (frame 104), late write is detected: pending becomes true, schedule resets
    // to base_frame=104, stage=0, and the gpu_written entry is pruned without re-queuing.
    unsafe { recheck_streamed_unwatched_at(&[], 104) };
    {
        let mut t = TEXTURES.lock().unwrap();
        let e = t.by_res.get_mut(&res_id).unwrap();
        assert!(e.pending, "late write to unwatched texture must re-queue upload at milestone 0");
        e.pending = false;
        PENDING.fetch_sub(1, Ordering::Relaxed);
        assert!(!t.by_res.get(&gpu_res_id).unwrap().pending, "gpu_written texture must not be re-queued");
    }
    {
        let g = STREAM_RECHECK.lock().unwrap();
        assert!(!g.contains_key(&gpu_res_id), "gpu_written texture must be pruned from STREAM_RECHECK");
        let st = g.get(&res_id).copied().expect("schedule reset after change");
        assert_eq!((st.base_frame, st.stage), (104, 0));
        assert_ne!(st.last_fp, Some(fp0));
    }

    // Advance through all 5 milestones with no further writes: entry must not re-queue and must
    // clean itself up after milestone 4 (+400 frames -> frame 504).
    for f in [108, 116, 144, 224, 504] {
        unsafe { recheck_streamed_unwatched_at(&[], f) };
        assert!(!TEXTURES.lock().unwrap().by_res.get(&res_id).unwrap().pending, "unchanged texture must not re-queue at frame {f}");
    }
    assert!(!STREAM_RECHECK.lock().unwrap().contains_key(&res_id), "entry must retire after final 400-frame milestone");

    forget(res_id);
    forget(gpu_res_id);
}

/// A partial upload does not replace the baseline of the last whole upload: an unwatched write
/// it did not send is still caught at the milestone.
#[test]
fn stream_recheck_keeps_the_whole_upload_baseline_over_partial_uploads() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        // (software adapter only: the resource only gives the Due its key)
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 0x1_0000,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
        let res = res.unwrap();
        let res_id = res.as_raw() as usize;

        let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB RGBA8
        let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
        let size = tex.size() as usize;
        let mut backing = vec![0u8; size];
        let va = backing.as_ptr() as usize;
        let entry = Entry {
            device: 0,
            va,
            src: va,
            in_gpu_view: false,
            in_view: false,
            paged: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            written_call: 0,
            placed: false,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
            dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
            committed_bytes: 0,
            committed_reason: CommittedReason::None,
            gpu_writers: Vec::new(),
            cpu_backed: true,
        };
        let generation = {
            let mut t = TEXTURES.lock().unwrap();
            let (d, _) = t.insert(res_id, entry);
            adjust_pending(d);
            t.by_res[&res_id].generation
        };
        let due = |whole: bool| Due {
            res: res.clone(),
            device: 0,
            src: va,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            known: Default::default(),
            whole,
            again: texture_upload::Change::None,
            target: false,
            pages: None,
            generation,
            fallback_upload_diag: None,
        };

        // The whole upload at frame 0 sets the baseline.
        seed_stream_recheck(&[due(true)], &[], 0);
        let fp0 = sample_fingerprint(va, size);
        assert_eq!(STREAM_RECHECK.lock().unwrap().get(&res_id).copied(), Some(StreamRecheck { base_frame: 0, stage: 0, last_fp: Some(fp0) }));

        // An unwatched page is written, then a partial upload (of other pages) runs at frame 2.
        backing[size - 16] = 0xCD;
        seed_stream_recheck(&[due(false)], &[], 2);
        assert_eq!(
            STREAM_RECHECK.lock().unwrap().get(&res_id).copied(),
            Some(StreamRecheck { base_frame: 0, stage: 0, last_fp: Some(fp0) }),
            "a partial upload must not replace the baseline or move the schedule"
        );

        // At frame 6 milestone 0 is due from either base frame, and it finds what the GPU does
        // not hold yet.
        recheck_streamed_unwatched_at(&[], 6);
        {
            let mut t = TEXTURES.lock().unwrap();
            let e = t.by_res.get_mut(&res_id).unwrap();
            assert!(e.pending, "the unwatched write the partial upload did not send must queue the texture");
            e.pending = false;
            PENDING.fetch_sub(1, Ordering::Relaxed);
        }

        forget(res_id);
    }
}

/// A partial upload of a texture whose recheck entry has retired makes an entry without a
/// baseline: its first milestone queues a whole upload, which sets the baseline.
#[test]
fn stream_recheck_partial_upload_without_an_entry_queues_a_whole_upload() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        // (software adapter only: the resource only gives the Due its key)
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 0x1_0000,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
        let res = res.unwrap();
        let res_id = res.as_raw() as usize;

        let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB RGBA8
        let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
        let size = tex.size() as usize;
        let mut backing = vec![0u8; size];
        let va = backing.as_ptr() as usize;
        let entry = Entry {
            device: 0,
            va,
            src: va,
            in_gpu_view: false,
            in_view: false,
            paged: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            written_call: 0,
            placed: false,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
            dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
            committed_bytes: 0,
            committed_reason: CommittedReason::None,
            gpu_writers: Vec::new(),
            cpu_backed: true,
        };
        let generation = {
            let mut t = TEXTURES.lock().unwrap();
            let (d, _) = t.insert(res_id, entry);
            adjust_pending(d);
            t.by_res[&res_id].generation
        };
        let due = |whole: bool| Due {
            res: res.clone(),
            device: 0,
            src: va,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            known: Default::default(),
            whole,
            again: texture_upload::Change::None,
            target: false,
            pages: None,
            generation,
            fallback_upload_diag: None,
        };
        let pending = || TEXTURES.lock().unwrap().by_res.get(&res_id).unwrap().pending;
        let entry = || STREAM_RECHECK.lock().unwrap().get(&res_id).copied();

        // A whole upload at frame 0, then every milestone finds nothing new and the entry retires.
        seed_stream_recheck(&[due(true)], &[], 0);
        for f in [4, 16, 56, 176, 576] {
            recheck_streamed_unwatched_at(&[], f);
            assert!(!pending(), "unchanged texture must not re-queue at frame {f}");
        }
        assert_eq!(entry(), None, "entry must retire after final 400-frame milestone");

        // An unwatched page is written, a partial upload (of other pages) runs at frame 600, and
        // another unwatched page is written after it.
        backing[16] = 0x11;
        seed_stream_recheck(&[due(false)], &[], 600);
        assert_eq!(entry(), Some(StreamRecheck { base_frame: 600, stage: 0, last_fp: None }), "a partial upload without an entry makes one without a baseline");
        backing[size - 16] = 0x22;
        // A later partial upload leaves that entry as it is.
        seed_stream_recheck(&[due(false)], &[], 602);
        assert_eq!(entry(), Some(StreamRecheck { base_frame: 600, stage: 0, last_fp: None }), "a partial upload must not touch an existing entry");

        recheck_streamed_unwatched_at(&[], 603);
        assert!(!pending(), "nothing is checked before the first milestone");
        recheck_streamed_unwatched_at(&[], 604);
        {
            let mut t = TEXTURES.lock().unwrap();
            let e = t.by_res.get_mut(&res_id).unwrap();
            assert!(e.pending, "the first milestone of an entry without a baseline must queue the texture");
            e.pending = false;
            PENDING.fetch_sub(1, Ordering::Relaxed);
        }

        // The whole upload that follows sets the baseline: with no further write, the next
        // milestone queues nothing.
        seed_stream_recheck(&[due(true)], &[], 605);
        let fp = sample_fingerprint(va, size);
        assert_eq!(entry(), Some(StreamRecheck { base_frame: 605, stage: 0, last_fp: Some(fp) }));
        recheck_streamed_unwatched_at(&[], 609);
        assert!(!pending(), "after the whole upload an unchanged texture must not re-queue");
        assert_eq!(entry(), Some(StreamRecheck { base_frame: 605, stage: 1, last_fp: Some(fp) }));

        forget(res_id);
    }
}
