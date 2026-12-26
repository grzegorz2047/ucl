use super::*;

const SRV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

#[test]
fn gpu_owned_metadata_accepts_exact_colour_layouts_only() {
    let desc = console_desc(3, 64, 64, 2, 3, 28, 0x105);
    let with_flags = |mut d: [u8; 0x38], flags: u32| {
        d[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        d
    };
    let pc = |d: &[u8; 0x38]| unsafe {
        std::ptr::read_unaligned(super::super::super::device_x::pc_resource_desc(d).as_ptr() as *const D3D12_RESOURCE_DESC)
    };

    let uav = with_flags(desc, 4);
    let tex = gpu_owned_layout(&uav, &pc(&uav)).expect("single-plane UAV layout");
    assert_eq!(subresource_count(&tex), 6);

    let rt = with_flags(console_desc(3, 128, 128, 1, 1, 28, 0x105), 1);
    let tex = gpu_owned_layout(&rt, &pc(&rt)).expect("render target with non-texel CMASK metadata");
    assert_eq!(tex.planes.len(), 2);
    assert_eq!(subresource_count(&tex), 1);

    let depth = with_flags(desc, 2);
    assert!(gpu_owned_layout(&depth, &pc(&depth)).is_err());
    let msaa = {
        let mut d = with_flags(desc, 1);
        d[0x24..0x28].copy_from_slice(&4u32.to_le_bytes());
        d
    };
    assert!(gpu_owned_layout(&msaa, &pc(&msaa)).is_err());
    let promoted = with_flags(console_desc(3, 64, 64, 1, 1, 67, 0x105), 1);
    assert_ne!(u32::from_le_bytes(promoted[0x20..0x24].try_into().unwrap()), pc(&promoted).Format.0 as u32);
    assert!(gpu_owned_layout(&promoted, &pc(&promoted)).is_err());
    let planar = with_flags(console_desc(3, 64, 64, 1, 1, 45, 0x105), 1);
    assert!(gpu_owned_layout(&planar, &pc(&planar)).is_err());
    let mut wrong_shape = pc(&uav);
    wrong_shape.MipLevels -= 1;
    assert!(gpu_owned_layout(&uav, &wrong_shape).is_err());
}

/// One state while every subresource has it, one each while they differ.
#[test]
fn transitions_per_subresource_and_back_to_one_state() {
    let mut s = vec![D3D12_RESOURCE_STATE_COMMON];
    apply_transition(&mut s, 4, ALL, SRV);
    assert_eq!(s, vec![SRV]);
    apply_transition(&mut s, 4, 2, D3D12_RESOURCE_STATE_COPY_SOURCE);
    assert_eq!(s, vec![SRV, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV]);
    apply_transition(&mut s, 4, 9, D3D12_RESOURCE_STATE_COPY_DEST); // no subresource 9
    assert_eq!(s, vec![SRV, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV]);
    apply_transition(&mut s, 4, 2, SRV);
    assert_eq!(s, vec![SRV]);
    apply_transition(&mut s, 4, 1, D3D12_RESOURCE_STATE_COPY_DEST);
    apply_transition(&mut s, 4, ALL, D3D12_RESOURCE_STATE_COMMON);
    assert_eq!(s, vec![D3D12_RESOURCE_STATE_COMMON]);
    // a texture of one subresource: subresource 0 is all of it
    let mut one = vec![SRV];
    apply_transition(&mut one, 1, 0, D3D12_RESOURCE_STATE_COPY_SOURCE);
    assert_eq!(one, vec![D3D12_RESOURCE_STATE_COPY_SOURCE]);
}

#[test]
fn submitted_gpu_writes_keep_generation_queue_epoch_and_subresource() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 2, 3, 28, 0x105)).unwrap());
    let res = 0x7E57_1000_1000usize;
    let entry = |tex: &Arc<xg::Texture>| Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va: 0x7E57_1000_0000,
        src: 0x7E57_1000_0000,
        in_gpu_view: false,
        in_view: false,
        tex: Arc::clone(tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: false,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed: false,
        unmapped: false,
        generation: 0,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let generation = {
        let mut t = TEXTURES.lock().unwrap();
        t.insert(res, entry(&tex));
        t.by_res[&res].generation
    };
    let first = GpuWrite { res, generation, subresource: 2, level_pages_only: false, overwrites_whole: false };
    let q1 = WriterQueueId { raw: 0x1000, generation: 7 };
    publish_gpu_writes(q1, &[first]);
    let first_epoch = {
        let t = TEXTURES.lock().unwrap();
        let e = &t.by_res[&res];
        assert!(e.gpu_written);
        assert_eq!(e.gpu_writers.len(), 6);
        assert!(e.gpu_writers.iter().enumerate().all(|(i, w)| (i == 2) == w.is_some()));
        let w = e.gpu_writers[2].unwrap();
        assert_eq!(w.queue, q1);
        w.epoch
    };

    let q2 = WriterQueueId { raw: 0x2000, generation: 9 };
    publish_gpu_writes(q2, &[GpuWrite { res, generation, subresource: 4, level_pages_only: false, overwrites_whole: false }]);
    {
        let t = TEXTURES.lock().unwrap();
        let e = &t.by_res[&res];
        assert_eq!(e.gpu_writers[2].unwrap().queue, q1);
        let last = e.gpu_writers[4].unwrap();
        assert_eq!(last.queue, q2);
        assert!(last.epoch > first_epoch);
        let q1_writes = download_writes(res, e, q1);
        let q2_writes = download_writes(res, e, q2);
        assert_eq!(q1_writes.iter().map(|w| w.subresource).collect::<Vec<_>>(), [2]);
        assert_eq!(q2_writes.iter().map(|w| w.subresource).collect::<Vec<_>>(), [4]);
        let key = (res, generation, q1.generation, 2, first_epoch);
        SCHEDULED_DOWNLOADS.lock().unwrap().insert(key);
        assert!(download_writes(res, e, q1).is_empty(), "an in-flight epoch is not downloaded twice");
        SCHEDULED_DOWNLOADS.lock().unwrap().remove(&key);
    }

    let stale = download_writes(res, &TEXTURES.lock().unwrap().by_res[&res], q1);
    let key = (res, generation, q1.generation, 2, first_epoch);
    SCHEDULED_DOWNLOADS.lock().unwrap().insert(key);
    publish_gpu_writes(q2, &[GpuWrite { res, generation, subresource: 2, level_pages_only: false, overwrites_whole: false }]);
    assert!(!download_current(&TEXTURES.lock().unwrap().by_res[&res], generation, 0x7E57_1000_0000, &stale));
    unschedule_writes(res, generation, &stale);
    assert!(!SCHEDULED_DOWNLOADS.lock().unwrap().contains(&key));

    // Reusing the resource address creates another registration generation: a captured
    // effect from the old object must not mark it.
    {
        let mut t = TEXTURES.lock().unwrap();
        t.remove(res);
        t.insert(res, entry(&tex));
        assert_ne!(t.by_res[&res].generation, generation);
    }
    publish_gpu_writes(q1, &[first]);
    assert!(!TEXTURES.lock().unwrap().by_res[&res].gpu_written);
    TEXTURES.lock().unwrap().remove(res);
}

#[test]
fn fence_download_batches_preserve_insertion_order() {
    let mut blocked = false;
    assert!(!batch_ready(&mut blocked, 20, 10));
    assert!(!batch_ready(&mut blocked, 5, 10), "later eligible batch passed an earlier one");
    blocked = true;
    assert!(!batch_ready(&mut blocked, 10, 10), "later batch passed an incomplete one");
}

/// The thread that publishes a finished download for its fence does not free its GPU objects: a
/// free that stood in the driver held back the value of the title's fence. The download's
/// reference to the title's texture is gone with the value, so the title's next Release is the last.
#[test]
fn a_finished_download_is_let_go_by_the_late_release_thread() {
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Dxgi::*};
    /// an object of a download that notes which thread released it last
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: std::sync::atomic::AtomicU32,
        by: Mutex<Option<std::thread::ThreadId>>,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*(this as *const Fake);
        *f.by.lock().unwrap() = Some(std::thread::current().id());
        f.refs.fetch_sub(1, Ordering::SeqCst) - 1
    }
    unsafe {
        let dev: ID3D12Device = {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
            let mut dev = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            dev.unwrap()
        };
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let size = tex.size() as usize;
        let mut readback = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut readback,
        )
        .unwrap();
        let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.Close().unwrap();
        let done: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
        let vt = [0usize, add_ref as usize, release as usize];
        let fake = |refs| Box::new(Fake { vt: vt.as_ptr(), refs: std::sync::atomic::AtomicU32::new(refs), by: Mutex::new(None) });
        // (the title's reference and the download's)
        let (source, own) = (fake(2), fake(1));
        let title = vec![0u8; size];
        let download = ReadyDownload {
            res: 0x7E57_D0D0,
            generation: 0,
            target: title.as_ptr() as usize,
            format: 28,
            writes: Vec::new(),
            since: 0,
            ticket: PendingDownload {
                tex,
                objects: Some(DownloadObjects {
                    source: Some(ID3D12Resource::from_raw(&*source as *const Fake as *mut c_void)),
                    readback: readback.unwrap(),
                    _allocator: allocator,
                    list: TrackedDownloadList(list.cast().unwrap()),
                    _queue: dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap(),
                    _fence_hold: ID3D12Fence::from_raw(&*own as *const Fake as *mut c_void),
                }),
                fence: done,
                fence_value: Some(1),
                footprints: Vec::new(),
                bytes: 256,
            },
        };
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let key = fence.as_raw() as usize;
        tie_downloads(fence.as_raw(), 5, vec![download]);
        // (this thread publishes it: the fence has not reached 5 for the one that follows it)
        // (that one, woken for another test's fence, may have hold of this one for a moment)
        let start = std::time::Instant::now();
        while !complete_fence_downloads(key, 5) {
            assert!(start.elapsed() < std::time::Duration::from_secs(10), "the value is out once the bytes are");
            std::thread::yield_now();
        }
        assert_eq!(source.refs.load(Ordering::SeqCst), 1, "only the title's reference is left with the value out");
        assert_eq!(SAFE_FENCE_VALUES.lock().unwrap().remove(&key), Some(5));
        let by = loop {
            if let Some(by) = *own.by.lock().unwrap() {
                break by;
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(10), "let go in the end");
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert_ne!(by, std::thread::current().id());
    }
}

#[test]
fn detached_fence_batches_return_before_concurrent_arrivals() {
    let mut batches = vec![(1, "old-a"), (2, "other-a"), (1, "old-b")];
    let mut detached = take_matching(&mut batches, |batch| batch.0 == 1);
    assert_eq!(detached, [(1, "old-a"), (1, "old-b")]);
    assert_eq!(batches, [(2, "other-a")]);

    // The first old batch completed while detached; two newer batches were tied meanwhile.
    detached.remove(0);
    batches.extend([(1, "new-a"), (2, "other-b"), (1, "new-b")]);
    restore_before_matching(&mut batches, detached, |batch| batch.0 == 1);
    assert_eq!(
        batches.iter().filter(|batch| batch.0 == 1).map(|batch| batch.1).collect::<Vec<_>>(),
        ["old-b", "new-a", "new-b"],
        "an unresolved older download must keep later fence work hidden",
    );
    assert_eq!(
        batches.iter().filter(|batch| batch.0 == 2).map(|batch| batch.1).collect::<Vec<_>>(),
        ["other-a", "other-b"],
        "processing one fence must preserve another fence's order",
    );
}

#[test]
fn concurrent_arrival_through_completed_value_withholds_visibility() {
    let arrivals = [(2, 4), (1, 11), (2, 7)];
    let for_fence_one = |batch: &(usize, u64)| (batch.0 == 1).then_some(batch.1);
    assert!(!matching_through(&arrivals, 10, for_fence_one), "a future arrival does not hide value 10");

    let arrivals = [(2, 4), (1, 11), (1, 10)];
    assert!(
        matching_through(&arrivals, 10, for_fence_one),
        "a concurrent arrival covered by value 10 must be published before value 10 is visible",
    );
}

#[test]
fn in_progress_tie_withholds_fence_processing() {
    let mut state = FenceDownloadState::default();
    let mut safe = BTreeMap::from([(7, 99)]);
    if state.begin_tie(7) { ensure_safe_baseline(&mut safe, 7); }
    assert_eq!(safe[&7], 99, "first pending work preserves the last exposed completion");
    if state.begin_tie(7) { note_safe_value(&mut safe, 7, 123); }
    assert_eq!(safe[&7], 99, "another installer must not advance the safe baseline");
    assert!(state.any_pending());
    assert!(!state.begin_processing(7), "completion must not pass a partially installed tie");
    state.finish_tie(7);
    assert!(!state.begin_processing(7), "every installer must finish before completion starts");
    state.finish_tie(7);
    assert!(state.begin_processing(7));

    assert!(FenceDownloadState::default().begin_tie(8));
    ensure_safe_baseline(&mut safe, 8);
    assert_eq!(safe[&8], 0, "a fence never exposed before starts from the conservative baseline");
}

#[test]
fn download_reservation_rollback_clears_every_key() {
    let keys = [(0xBAD0, 1, 2, 3, 4), (0xBAD1, 5, 6, 7, 8)];
    SCHEDULED_DOWNLOADS.lock().unwrap().extend(keys);
    rollback_reservations(&keys);
    assert!(keys.iter().all(|key| !SCHEDULED_DOWNLOADS.lock().unwrap().contains(key)));
}

/// A texture kept in step: the title's transitions count once their list is submitted, in
/// submission order, each time it is; a Reset forgets them; other resources are not noted.
#[test]
fn transitions_apply_when_their_list_is_submitted() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // RGBA8 64×64, 3 mips, 2 slices (6 subresources), 4KB_S
    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&3u32.to_le_bytes());
    d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&2u16.to_le_bytes());
    d[0x1E..0x20].copy_from_slice(&3u16.to_le_bytes());
    d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
    let tex = Arc::new(xg::Texture::new(&d).unwrap());
    assert_eq!(subresource_count(&tex), 6);
    // fake resource / list keys, never dereferenced: GPU-written, so no refresh uploads it
    let (res, other) = (0x7E57_0000_1000usize, 0x7E57_0000_2000usize);
    TEXTURES.lock().unwrap().insert(res, Entry { device: 0, committed_bytes: 0, committed_reason: CommittedReason::None, va: 0x7E57_0000_0000, src: 0x7E57_0000_0000, in_gpu_view: false, in_view: false, paged: false, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: true, written_call: 0, gpu_writers: Vec::new(), cpu_backed: true, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false, dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None });
    TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
    let states = || TEXTURES.lock().unwrap().by_res.get(&res).unwrap().states.clone();
    let e1 = capture_transitions(&[(res, ALL, SRV), (other, ALL, D3D12_RESOURCE_STATE_RENDER_TARGET), (res, 4, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
    assert_eq!(e1.len(), 2, "only the texture kept in step is captured");
    assert_eq!(states(), vec![D3D12_RESOURCE_STATE_COMMON], "recorded, not run yet");
    let e2 = capture_transitions(&[(res, 4, SRV), (res, 0, D3D12_RESOURCE_STATE_COPY_DEST)]);
    publish_submission_effects(None, &[], &e1);
    let mut want = vec![SRV; 6];
    want[4] = D3D12_RESOURCE_STATE_COPY_SOURCE;
    assert_eq!(states(), want);
    publish_submission_effects(None, &[], &e2);
    want[4] = SRV;
    want[0] = D3D12_RESOURCE_STATE_COPY_DEST;
    assert_eq!(states(), want);
    // l1 runs again (a closed list may): its transitions again, after l2's
    publish_submission_effects(None, &[], &e2);
    publish_submission_effects(None, &[], &e1);
    assert_eq!(states(), {
        let mut w = vec![SRV; 6];
        w[4] = D3D12_RESOURCE_STATE_COPY_SOURCE;
        w
    });
    forget(res);
}

#[test]
fn shadow_clears_gpu_writers_blocks_shadowed_writes_and_counts_on_unshadow() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let tex_size = tex.size();
    let make_entry = |va: usize, cpu_backed: bool, gpu_written: bool| Entry {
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
        gpu_written,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed,
        placed: true,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };

    let q1 = WriterQueueId { raw: 0x5100, generation: 1 };
    let va1 = 0x7E57_9100_0000usize;
    let (old1, new1) = (0x7E57_9100_1001usize, 0x7E57_9100_1002usize);
    let old1_gen = {
        let mut t = TEXTURES.lock().unwrap();
        t.insert(old1, make_entry(va1, true, false));
        t.by_res[&old1].generation
    };

    // 1. Active texture gets a GPU write before being shadowed.
    let w_old1 = capture_gpu_write(old1, 0).expect("active texture must capture GPU write");
    assert_eq!(w_old1.generation, old1_gen);
    publish_gpu_writes(q1, &[w_old1]);
    {
        let t = TEXTURES.lock().unwrap();
        let e = &t.by_res[&old1];
        assert!(e.gpu_written);
        assert!(!e.gpu_writers.is_empty());
        assert!(!download_writes(old1, e, q1).is_empty());
    }

    // 2. Overlapping placement shadows `old1`: `gpu_writers` must clear immediately on shadow.
    TEXTURES.lock().unwrap().insert(new1, make_entry(va1, true, false));
    {
        let t = TEXTURES.lock().unwrap();
        assert!(!t.by_res.contains_key(&old1));
        assert!(
            t.shadowed[&old1].gpu_writers.is_empty(),
            "shadowing an active texture must clear its gpu_writers"
        );
    }

    // 3. Capturing or publishing GPU writes onto a shadowed entry must be rejected; transitions still apply.
    assert!(
        capture_gpu_write(old1, 0).is_none(),
        "capture_gpu_write must not record onto a shadowed entry"
    );
    publish_gpu_writes(q1, &[w_old1]);
    publish_submission_effects(
        None,
        &[],
        &[Transition { res: old1, generation: old1_gen, subresource: ALL, after: SRV }],
    );
    {
        let t = TEXTURES.lock().unwrap();
        let e = &t.shadowed[&old1];
        assert!(
            e.gpu_writers.is_empty(),
            "publish_gpu_writes must not populate gpu_writers on a shadowed entry"
        );
        assert_eq!(e.states, vec![SRV], "state transitions on shadowed entries must still track");
    }

    // 4. Unshadowing `old1` must NOT revive writers or downloads; CPU memory wins (`!gpu_written && pending`),
    //    and `unshadowed_with_writers` counts +1 / +tex_size.
    let before1 = coherent_download_stats();
    TEXTURES.lock().unwrap().remove(new1);
    let after1 = coherent_download_stats();
    {
        let t = TEXTURES.lock().unwrap();
        let e = &t.by_res[&old1];
        assert!(e.gpu_writers.is_empty(), "uncovered texture must have no stale gpu_writers");
        assert!(download_writes(old1, e, q1).is_empty(), "uncovered texture must not trigger downloads");
        assert!(!e.gpu_written, "CPU memory must win over stale pre-shadow GPU write");
        assert!(e.pending, "uncovered CPU-backed texture that had stale GPU write must re-upload from CPU");
    }
    assert_eq!(after1.unshadowed_with_writers_count, before1.unshadowed_with_writers_count + 1);
    assert_eq!(after1.unshadowed_with_writers_bytes, before1.unshadowed_with_writers_bytes + tex_size);
    // A `level_pages_only` write captured while shadowed must NEVER populate `gpu_writers` even
    // if the texture is already unshadowed by the time the command list submits.
    publish_gpu_writes(q1, &[GpuWrite { res: old1, generation: old1_gen, subresource: 0, level_pages_only: true, overwrites_whole: false }]);
    assert!(
        TEXTURES.lock().unwrap().by_res[&old1].gpu_writers.is_empty(),
        "level_pages_only write captured while shadowed must never record a GpuWriter"
    );
    TEXTURES.lock().unwrap().remove(old1);

    // 5. Defensive unshadow clear (even if a shadowed entry somehow still holds a writer) +
    //    GPU-owned (`cpu_backed == false`) keeps `gpu_written == true && !pending` with no writers.
    let va2 = 0x7E57_9200_0000usize;
    let (old2, new2) = (0x7E57_9200_2001usize, 0x7E57_9200_2002usize);
    {
        let mut t = TEXTURES.lock().unwrap();
        t.insert(old2, make_entry(va2, false, true));
        t.insert(new2, make_entry(va2, true, false));
        t.shadowed.get_mut(&old2).unwrap().gpu_writers.push(Some(GpuWriter { epoch: 99, queue: q1 }));
    }
    let before2 = coherent_download_stats();
    TEXTURES.lock().unwrap().remove(new2);
    let after2 = coherent_download_stats();
    {
        let t = TEXTURES.lock().unwrap();
        let e = &t.by_res[&old2];
        assert!(e.gpu_writers.is_empty(), "defensive unshadow clear must drop any shadowed gpu_writers");
        assert!(download_writes(old2, e, q1).is_empty());
        assert!(e.gpu_written && !e.pending, "non-CPU-backed texture must not become CPU-upload pending");
    }
    assert_eq!(after2.unshadowed_with_writers_count, before2.unshadowed_with_writers_count + 1);
    assert_eq!(after2.unshadowed_with_writers_bytes, before2.unshadowed_with_writers_bytes + tex_size);
    TEXTURES.lock().unwrap().remove(old2);

    // 6. Shadowed entry with NO pre-shadow writers that receives a dropped write while shadowed
    //    counts on unshadow; a clean shadowed entry with zero writes never increments the counter.
    let va3 = 0x7E57_9300_0000usize;
    let (old3, new3) = (0x7E57_9300_3001usize, 0x7E57_9300_3002usize);
    {
        let mut t = TEXTURES.lock().unwrap();
        t.insert(old3, make_entry(va3, true, false));
        t.insert(new3, make_entry(va3, true, false));
    }
    assert!(capture_gpu_write(old3, 0).is_none());
    let before3 = coherent_download_stats();
    TEXTURES.lock().unwrap().remove(new3);
    let after3 = coherent_download_stats();
    assert_eq!(after3.unshadowed_with_writers_count, before3.unshadowed_with_writers_count + 1);
    TEXTURES.lock().unwrap().remove(old3);

    let va4 = 0x7E57_9400_0000usize;
    let (old4, new4) = (0x7E57_9400_4001usize, 0x7E57_9400_4002usize);
    {
        let mut t = TEXTURES.lock().unwrap();
        t.insert(old4, make_entry(va4, true, false));
        t.insert(new4, make_entry(va4, true, false));
    }
    let before4 = coherent_download_stats();
    TEXTURES.lock().unwrap().remove(new4);
    let after4 = coherent_download_stats();
    assert_eq!(after4.unshadowed_with_writers_count, before4.unshadowed_with_writers_count);
    TEXTURES.lock().unwrap().remove(old4);
}

#[test]
fn coherent_download_write_counter_tracks_committed_window_writes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b0 = coherent_download_stats();
    note_coherent_download_write(0);
    let b1 = coherent_download_stats();
    assert_eq!(b1, b0, "zero-byte write must not increment coherent download counters");

    if let Some(uma) = crate::gpu::uma::get() {
        if let Some(ptr) = uma.alloc(8192, 4096) {
            let va = ptr as usize;
            let old = vec![0u8; 8192];
            let mut new_same = vec![0u8; 8192];
            unsafe {
                std::ptr::write_bytes(ptr as *mut u8, 0, 8192);
                assert!(write_changed_pages(va, &old, &new_same));
            }
            let after_same = coherent_download_stats();
            assert_eq!(
                after_same, b1,
                "unchanged pages in coherent window must not increment download counters"
            );

            new_same[4096] = 0xAB;
            unsafe {
                assert!(write_changed_pages(va, &old, &new_same));
                assert_eq!(*((va + 4096) as *const u8), 0xAB);
            }
            let after_one_page = coherent_download_stats();
            assert_eq!(after_one_page.coherent_download_writes_count, b1.coherent_download_writes_count + 1);
            assert_eq!(
                after_one_page.coherent_download_writes_bytes,
                b1.coherent_download_writes_bytes + 4096
            );
            uma.free(va);
            return;
        }
    }

    note_coherent_download_write(4096);
    let after = coherent_download_stats();
    assert_eq!(after.coherent_download_writes_count, b1.coherent_download_writes_count + 1);
    assert_eq!(after.coherent_download_writes_bytes, b1.coherent_download_writes_bytes + 4096);
}

#[test]
fn write_changed_pages_notifies_aliases_for_completed_chunks_before_failure() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        PAGE_READONLY, PAGE_READWRITE,
    };
    const PAGE: usize = 4096;
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _refresh = hold_refresh_for_test();
    unsafe {
        let len = 3 * PAGE;
        let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        std::ptr::write_bytes(base as *mut u8, 0, len);
        forget_known_in(base, len);

        let mut old_prot = 0u32;
        assert_ne!(VirtualProtect((base + PAGE) as *const c_void, PAGE, PAGE_READONLY, &mut old_prot), 0);

        let old = vec![0u8; len];
        assert!(write_changed_pages(base, &old, &old));
        assert!(known_in(base, len).is_empty(), "unchanged pages must not notify gpu_wrote");

        let mut new = old.clone();
        new[17] = 0x5A;
        new[PAGE + 9] = 0x7E;
        assert!(!write_changed_pages(base, &old, &new), "read-only page 1 must fail");
        assert_eq!(*((base + 17) as *const u8), 0x5A, "completed chunk 0 must be written before page 1 fails");
        assert_eq!(*((base + PAGE + 9) as *const u8), 0);

        let notes = known_in(base, len);
        assert_eq!(notes, vec![(base, PAGE)], "completed chunk 0 must emit gpu_wrote before later failure");
        forget_known_in(base, len);

        let mut t = Table::new();
        t.link_src_with(1, base, PAGE, false);
        t.link_src_with(2, base, PAGE, false);
        t.link_src_with(3, base + 2 * PAGE, PAGE, false);
        let mut names = Vec::new();
        t.touched_by_into(&[notes[0].0], PAGE, &mut names);
        names.sort_unstable();
        assert_eq!(names, vec![1, 2], "gpu_wrote notice must reach every alias at the page");

        assert_ne!(VirtualProtect((base + PAGE) as *const c_void, PAGE, PAGE_READWRITE, &mut old_prot), 0);
        let mut partial_old = old;
        partial_old[17] = 0x5A;
        assert!(write_changed_pages(base, &partial_old, &new));
        assert_eq!(*((base + PAGE + 9) as *const u8), 0x7E);
        assert_eq!(known_in(base, len), vec![(base + PAGE, PAGE)]);

        forget_known_in(base, len);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);

        if let Some(uma) = crate::gpu::uma::get() {
            if let Some(ptr) = uma.alloc(2 * PAGE, PAGE) {
                let va = ptr as usize;
                std::ptr::write_bytes(ptr, 0, 2 * PAGE);
                forget_known_in(va, 2 * PAGE);
                let uma_old = vec![0u8; 2 * PAGE];
                let mut uma_new = uma_old.clone();
                uma_new[PAGE + 3] = 0xCD;
                assert!(write_changed_pages(va, &uma_old, &uma_new));
                assert_eq!(known_in(va, 2 * PAGE), vec![(va + PAGE, PAGE)]);
                forget_known_in(va, 2 * PAGE);
                uma.free(va);
            }
        }
    }
}
