use super::*;

/// The tiles waiting to be linked again keep their order while few; past `MIRROR_ASKS_MAX` each
/// waits once, however often its page changed.
#[test]
fn a_tile_remapped_again_and_again_waits_once() {
    let (mut remaps, mut q) = (Vec::new(), vec![3 * TILE, TILE, 3 * TILE]);
    take_remaps(&mut remaps, &mut q);
    assert!(q.is_empty());
    assert_eq!(remaps, vec![3 * TILE, TILE, 3 * TILE], "few: as they came");
    // the same 100 tiles changed at each of 100 submits, none taken meanwhile
    for _ in 0..100 {
        let mut q: Vec<usize> = (0..100).map(|k| k * TILE).collect();
        take_remaps(&mut remaps, &mut q);
        assert!(remaps.len() <= MIRROR_ASKS_MAX + 100);
    }
    remaps.sort_unstable();
    remaps.dedup();
    assert_eq!(remaps, (0..100).map(|k| k * TILE).collect::<Vec<_>>());
}

/// UCL's own writes in a look: a slot counts as scanned when its CPU page is one of them, and
/// as unchanged when no changed run lies in its window page (a GPU view's slot has its own).
#[test]
fn own_writes_scanned_and_found_unchanged() {
    let slot = |cpu: usize, win: usize| PageSlot { cpu, win, slot: std::ptr::null_mut() };
    let (c, w) = (0x10_0000usize, 0x8000_0000usize);
    // CPU pages 0..4, and page 1 shown again by a GPU view's tile at `w`
    let pages = [slot(c, c), slot(c + PAGE, c + PAGE), slot(c + PAGE, w + PAGE), slot(c + 2 * PAGE, c + 2 * PAGE), slot(c + 3 * PAGE, c + 3 * PAGE)];
    // changed: a chunk of page 0, the end of page 1 (own address only), page 3 whole
    let runs = [(c + 0x40, 0x40), (c + 2 * PAGE - CHUNK, CHUNK), (c + 3 * PAGE, PAGE)];
    // UCL wrote pages 1, 2 and 3 (and 9, which was not scanned)
    let found = [c + PAGE, c + 2 * PAGE, c + 3 * PAGE, c + 9 * PAGE];
    assert_eq!(own_scanned(&found, &pages, &runs), (4, 2));
    assert_eq!(own_scanned(&[], &pages, &runs), (0, 0));
    assert_eq!(own_scanned(&found, &pages, &[]), (4, 4));
}

/// The sparse lock split: the parts and the rest are the whole, as averages a submit.
#[test]
fn the_sparse_lock_parts_and_rest_are_the_whole() {
    let mut x = [0u64; 11];
    x[LS_SUBMITS] = 4;
    x[LS_ALL] = 4_000;
    x[LS_WAIT] = 1_000;
    x[LS_BACK] = 400;
    x[LS_BACK_BYTES] = 8 << 10;
    x[LS_VIEWS] = 200;
    x[LS_MAP] = 1_200;
    x[LS_MAP_TILES] = 10;
    x[LS_MAP_CALLS] = 2;
    x[LS_UNMAP] = 800;
    x[LS_UNMAP_TILES] = 6;
    assert_eq!(
        lock_split_line(&x),
        "sparse lock split (4 submits): wait 0.250 ms, copies back 0.100 ms (2 KB), GPU-view tiles 0.050 ms, mappings 0.300 ms (2.5 tiles in 0.5 calls), unmappings 0.200 ms (1.5 tiles), rest 0.100 ms a submit (of 1.000 ms)"
    );
    // (parts counted over a submit that ended after the sums were taken: no negative rest)
    x[LS_ALL] = 0;
    assert!(lock_split_line(&x).contains("rest 0.000 ms"));
    assert!(lock_split_line(&[0; 11]).starts_with("sparse lock split (0 submits): wait 0.000 ms"));
}

/// The holders part of the line: only the holders with time, as averages a submit.
#[test]
fn the_holders_line_names_who_held_the_lock_and_whom_the_waits_were_behind() {
    let mut x = [0u64; 2 * HOLDERS + 2];
    x[Holder::Submit as usize] = 4_000;
    x[Holder::TileMaps as usize] = 800;
    x[HOLDERS + Holder::Settle as usize] = 2_000;
    x[HELD_AFTER_WAIT] = 400;
    assert_eq!(
        holders_line(&x, 4),
        "held by: submits 1.000, put-off mappings 0.200 ms a submit; waits behind: copies back settled 0.500 ms a submit; the submit's other waits for it: after stage 0.100, ranges 0.000 ms a submit"
    );
    assert!(holders_line(&[0; 2 * HOLDERS + 2], 0).starts_with("held by: none ms a submit; waits behind: none"));
}

/// The small ones of an upload's runs go up in dispatches: each lands where it belongs (far
/// into the window too, next to runs that go up with a copy), and what lies between them keeps
/// what the GPU has there.
#[test]
fn small_runs_go_up_in_dispatches_and_leave_what_lies_between() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    const SIZE: usize = 3 << 30;
    unsafe {
        let dev = test_device();
        // (the software device makes a reserved buffer of 3 GiB and is removed by the first copies
        // into it, 0x887a0020 – and a process has one device an adapter: every test after it failed)
        if software(&dev) {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let mut reserved: Option<ID3D12Resource> = None;
        if dev.CreateReservedResource(&buffer_desc(SIZE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved).is_err() {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let window = reserved.expect("reserved buffer");
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert!(base != 0 && base % TILE == 0);
        let mut s = new_state(&dev, vec![(base, window.clone())]).expect("state");
        // (the 1 GiB a dispatch reaches from its base ends between the fourth and the fifth)
        let tiles = [
            base,
            base + TILE,
            base + 2 * TILE,
            base + (1 << 30) - TILE,
            base + (1 << 30),
            base + (1 << 30) + TILE,
            base + SIZE - TILE,
        ];
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for &t in &tiles {
            assert!(!VirtualAlloc(t as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            s.commit_range(t, TILE);
            for i in 0..TILE / 8 {
                *(t as *mut u64).add(i) = random();
            }
        }
        // all of it goes up, then the CPU writes all of it again and only some runs go up
        let all: Vec<(usize, usize)> = tiles.iter().map(|&t| (t, TILE)).collect();
        s.upload_dirty(&all);
        let on_gpu: Vec<Vec<u8>> = tiles.iter().map(|&t| std::slice::from_raw_parts(t as *const u8, TILE).to_vec()).collect();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (idx, &t) in tiles.iter().enumerate() {
            for i in 0..TILE / 8 {
                *(t as *mut u64).add(i) = random();
            }
            let mut o = 0;
            // Emit a large (>= SCATTER_RUN) copy on two tiles and a 4 KiB full-page scatter run on
            // two tiles alongside hundreds of smaller runs so both GPU scatter (64 B..32 KiB) and
            // CopyBufferRegion (>= 32 KiB) paths are verified end-to-end on the GPU.
            if idx == 1 || idx == 6 {
                o += CHUNK * (1 + random() as usize % 4);
                let n = SCATTER_RUN + CHUNK * (random() as usize % 16);
                runs.push((t + o, n));
                o += n;
            } else if idx == 0 || idx == 4 {
                o += CHUNK * (1 + random() as usize % 4);
                runs.push((t + o, PAGE));
                o += PAGE;
            }
            loop {
                o += CHUNK * (1 + random() as usize % 9);
                let n = CHUNK * (1 + random() as usize % 12);
                if o + n > TILE {
                    break;
                }
                runs.push((t + o, n));
                o += n;
            }
        }
        let small = runs.iter().filter(|r| r.1 < SCATTER_RUN).count() as u64;
        let counts = || (SCATTERED[0].load(Ordering::Relaxed), SCATTERED[1].load(Ordering::Relaxed));
        let before = counts();
        s.upload_dirty(&runs);
        let after = counts();
        assert!(small > 300 && runs.len() as u64 > small, "{small} small runs of {}", runs.len());
        assert!(after.0 - before.0 >= 3 && after.1 - before.1 >= small, "{} dispatches of {} runs", after.0 - before.0, after.1 - before.1);

        let mut d = buffer_desc((tiles.len() * TILE) as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut back: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back).expect("readback buffer");
        let back = back.expect("readback buffer");
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        for (k, &t) in tiles.iter().enumerate() {
            list.CopyBufferRegion(&back, (k * TILE) as u64, &window, (t - base) as u64, TILE as u64);
        }
        list.Close().expect("Close");
        s.queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
        s.signal();
        s.wait_for(s.value);
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("Map");
        for (k, &t) in tiles.iter().enumerate() {
            let mut want = on_gpu[k].clone();
            for &(a, n) in runs.iter().filter(|r| r.0 >= t && r.0 < t + TILE) {
                want[a - t..a - t + n].copy_from_slice(std::slice::from_raw_parts(a as *const u8, n));
            }
            let got = std::slice::from_raw_parts((p as *const u8).add(k * TILE), TILE);
            let wrong = (0..TILE / CHUNK).filter(|c| got[c * CHUNK..][..CHUNK] != want[c * CHUNK..][..CHUNK]).collect::<Vec<_>>();
            assert!(wrong.is_empty(), "tile {k}: chunks {:?}… of {} are not what they should be", &wrong[..wrong.len().min(8)], TILE / CHUNK);
        }
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// A copy back after a title submission does not wait for the title's queue: that queue can
/// be waiting for work the title submits next, from the thread that is in here. The copy
/// lands once the title's work is done (`drain_readbacks`). Before, the sparse queue
/// GPU-waited for the title's queue and this thread waited for the copy (5 s, then on).
#[test]
fn a_copy_back_does_not_wait_for_the_title_queue() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.expect("D3D12 device");
        let base = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert!(base != 0 && base % TILE == 0);
        assert!(!VirtualAlloc(base as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        let mut reserved: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buffer_desc(TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved).expect("CreateReservedResource");
        let reserved = reserved.expect("reserved buffer");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let rb_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("rb_fence");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        let rb_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("rb_alloc");
        let rb_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rb_alloc, None).expect("rb_list");
        rb_list.Close().expect("rb_list close");
        let rbq_queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("readback queue");
        let rbq_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("readback fence");

        let rb_readbacks = Arc::new(SharedReadbacks::new(rb_fence.clone(), Some(rbq_fence.clone())));
        let rb_submit = Arc::new(Mutex::new(RbSubmit::new(dev.clone())));
        let mut s = State {
            generation: 1,
            mapping_epoch: 0,
            coordination: SparseCoordination::new(1, 1).unwrap(),
            dev: dev.clone(),
            queue,
            fence,
            value: 0,
            event,
            rb_fence,
            rb_value: 0,
            rbq: Some((rbq_queue, rbq_fence)),
            rbq_value: 0,
            readbacks: rb_readbacks,
            rb_submit,
            windows: vec![(base, reserved.clone())],
            window_sizes: vec![crate::gpu::uma::WINDOW],
            pools: Vec::new(),
            pending_priority_heaps: Vec::new(),
            free: FreePools::new(),
            cooling: VecDeque::new(),
            retired: Vec::new(),
            retire_tried: std::time::Instant::now(),
            mapped: FxHashMap::default(),
            pinned: FxHashMap::default(),
            pinned_at: FxHashMap::default(),
            aliased_tiles: FxHashMap::default(),
            phys_home_tile: FxHashMap::default(),
            tile_phys_home: FxHashMap::default(),
            parked: FxHashMap::default(),
            kept: FxHashMap::default(),
            pending: Vec::new(),
            quarantined: VecDeque::new(),
            queue_fences: FxHashMap::default(),
            buffers: FxHashMap::default(),
            to_zero: BTreeSet::new(),
            staging: None,
            ring_write: 0,
            ring_submitted: 0,
            ring_free: 0,
            inflight: VecDeque::new(),
            uploads_ordered: true,
            zero_buf: None,
            zero_heap: None,
            demoted_lazy: 0,
            slots: Vec::new(),
            next_slot: 0,
            readback: None,
            rb_alloc,
            rb_list,
            rb_last_fence: 0,
            waited: FxHashMap::default(),
            waited_link_epoch: FxHashMap::default(),
            runs: BTreeMap::new(),
            scratch_runs: Vec::new(),
            upload_scratch: UploadScratch::default(),
            own_pages: Vec::new(),
            mirrors: FxHashMap::default(),
            mirror_src: FxHashMap::default(),
            link_epoch: 0,
            mirror_link_epoch: FxHashMap::default(),
            src_runs: BTreeMap::new(),
            sources: &SOURCES,
            fill: Vec::new(),
            asks: Vec::new(),
            remaps: Vec::new(),
            later: VecDeque::new(),
            fill_pages: fill_pages(),
            mirrored: 0,
            mirror_cap: mirror_cap(),
            view_mirror_cap: 0,
            refused: FxHashSet::default(),
            no_memory: None,
            imm_reserve: Vec::new(),
            imm_due: Vec::new(),
            starved: Vec::new(),
            counts: MirrorCounts::default(),
            diag: ViewDiag::default(),
            poison: None,
            retry_pages: Vec::new(),
            page_views: None,
            parts: None,
            sent_tiles: std::cell::RefCell::new(Vec::new()),
            ring_remaps: Default::default(),
        };
        s.commit_range(base, TILE);
        assert!(s.mapped.contains_key(&base));
        // (as before the title's submit)
        s.flush_pending();
        std::ptr::write_bytes(base as *mut u8, 0, 256);

        // the title's queue: blocked on a fence nothing has signalled yet, then a copy of
        // 0..64 into the tile (a GPU write the title's next CPU read expects)
        let title: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
        let mut up: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &{ let mut d = buffer_desc(256); d.Flags = D3D12_RESOURCE_FLAG_NONE; d }, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up)
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        for i in 0..64u32 {
            *(p as *mut u32).add(i as usize) = 0xC0DE_0000 | i;
        }
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&reserved, 0, &up, 0, 256);
        list.Close().expect("close");
        title.Wait(&s.fence, s.value).expect("wait for the tile mapping");
        s.waited.insert(title.as_raw() as usize, s.value);
        title.Wait(&gate, 1).expect("wait for the gate");
        title.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);

        let t0 = std::time::Instant::now();
        s.after_execute(&title, &[(base, 256)], &[]);
        let took = t0.elapsed();
        assert!(took < std::time::Duration::from_secs(1), "the copy back waited {took:?} for the title's queue");
        s.drain_readbacks(Drain::Finished);
        assert_eq!(*(base as *const u32), 0, "nothing lands before the title's work is done");

        // the title's queue goes on: the copy back lands once it is done
        gate.Signal(1).expect("gate signal");
        // as the title would: wait for its own work (here the fences its queue signals: the
        // first once its lists are done, the second once the copy behind them is)
        let t = std::time::Instant::now();
        loop {
            s.drain_readbacks(Drain::TitleDone);
            if *(base as *const u32) == 0xC0DE_0000 {
                break;
            }
            assert!(t.elapsed() < std::time::Duration::from_secs(5), "the copy back did not land");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        for i in 0..64u32 {
            assert_eq!(*(base as *const u32).add(i as usize), 0xC0DE_0000 | i, "dword {i} after the copy back");
        }
        assert!(s.readbacks.lock().unwrap().rb_jobs.is_empty(), "the copy back was consumed");
        assert_eq!(s.readbacks.lock().unwrap().rb_pool.len(), 1, "its buffer is kept for the next one");
        drop(s);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn activity_look_line_splits_foreground_costs() {
    let line = look_line([
        830_000,
        120_000,
        610_000,
        4_800,
        240,
        240 * 1_641 << 20,
        240 * 69,
        10_000,
        30_000,
        40_000,
        40_000,
        90,
        96 << 20,
        20_000,
        5_000,
        105_000,
        3_000,
        70_000,
        12_000,
        7_000,
        13_000,
        24_000,
        8_000,
        1_200,
        1_190,
        1_000,
        2_000,
        3_000,
        4_000,
        5_000,
        6_000,
        237,
        3,
        240,
        8,
        2,
        1,
        8_000,
        2_000,
        20_000,
        4_000,
    ], 2);
    assert!(line.contains("240 looks did 830 ms active work (41.5 % of the time) after 120 ms waiting"), "{line}");
    assert!(line.contains("write-watch 610 ms (1641.0 MB in 69.0 ranges/look, 4800 pages written)"), "{line}");
    assert!(line.contains("texture select wait/hold 7/13 ms (24000 visited, 8000 dirty-tested, 1200 matched, 1190 retained)"), "{line}");
    assert!(line.contains("sparse queue wait/fence+state/scan/upload/ownership wait 10/30/40/40/20 ms (90 runs, 96.0 MB zero/dirty bytes)"), "{line}");
    assert!(line.contains("VRAM gate/device/unmap poll/state/queue wait/retire 1/2/3/4/5/6 ms (240 calls, 237 device-cache hits, 3 GetDevice queries, 8 mapping waits, 2 reclaim passes, 1 retirement passes)"), "{line}");
    assert!(line.contains("upload gate submit wait/hold 5/105 ms, readback wait/hold/released wait+reacquire 3/70/12 ms; recheck+ranges 8 ms, mirrors 2 ms, texture upload 20 ms, own-upload wait 4 ms; other active work 5 ms"), "{line}");
    let idle = look_line([0; LOOK_FIELDS], 2);
    assert!(idle.contains("0 looks did 0 ms active work (0.0 % of the time) after 0 ms waiting"), "{idle}");
    assert!(idle.contains("0.0 MB in 0.0 ranges/look"), "{idle}");
}

#[test]
fn activity_look_counter_delta_survives_wrap() {
    assert_eq!(look_delta([0; LOOK_FIELDS], [u64::MAX; LOOK_FIELDS]), [1; LOOK_FIELDS]);
}

#[test]
fn texture_selection_metrics_keep_wait_hold_and_counts_distinct() {
    let mut sample = LookSample::default();
    note_texture_selection(
        &mut sample,
        std::time::Duration::from_micros(7),
        std::time::Duration::from_micros(13),
        101,
        79,
        11,
        10,
    );
    assert_eq!(sample.0[TEXTURE_SELECT_WAIT_US..=TEXTURES_RETAINED], [7, 13, 101, 79, 11, 10]);
}

#[test]
fn vram_metrics_keep_phases_and_counts_distinct() {
    let mut sample = LookSample::default();
    note_vram_before_execute(&mut sample, super::super::super::vram::BeforeExecuteTiming {
        gate_wait: std::time::Duration::from_micros(1),
        device: std::time::Duration::from_micros(2),
        unmap_poll: std::time::Duration::from_micros(3),
        state: std::time::Duration::from_micros(4),
        queue_wait: std::time::Duration::from_micros(5),
        retirement: std::time::Duration::from_micros(6),
        device_cache_hits: 7,
        device_queries: 8,
        calls: 9,
        mapping_waits: 10,
        reclaim_passes: 11,
        retirement_passes: 12,
    });
    assert_eq!(sample.0[VRAM_GATE_WAIT_US..=VRAM_RETIREMENT_PASSES], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let line = look_line(sample.0, 2);
    assert!(line.contains("9 calls, 7 device-cache hits, 8 GetDevice queries"), "{line}");
}

#[test]
fn upload_gate_times_accumulate_into_distinct_submit_and_readback_fields() {
    let mut sample = [0; LOOK_FIELDS];
    add_gate_times(
        &mut sample,
        SUBMIT_GATE_WAIT_US,
        SUBMIT_GATE_HOLD_US,
        None,
        UploadGateTimes { wait_us: 11, hold_us: 22, released_us: 33 },
    );
    add_gate_times(
        &mut sample,
        READBACK_GATE_WAIT_US,
        READBACK_GATE_HOLD_US,
        Some(READBACK_GATE_RELEASED_US),
        UploadGateTimes { wait_us: 44, hold_us: 55, released_us: 66 },
    );
    assert_eq!(sample[SUBMIT_GATE_WAIT_US], 11);
    assert_eq!(sample[SUBMIT_GATE_HOLD_US], 22);
    assert_eq!(sample[READBACK_GATE_WAIT_US], 44);
    assert_eq!(sample[READBACK_GATE_HOLD_US], 55);
    assert_eq!(sample[READBACK_GATE_RELEASED_US], 66);
}

#[test]
fn retried_upload_ranges_are_counted_once() {
    let mut zero = BTreeMap::new();
    let mut dirty = BTreeMap::new();
    remember_metric_runs(&mut zero, &[(0x1000, 0x1000)]);
    remember_metric_runs(&mut zero, &[(0x1000, 0x1000)]);
    remember_metric_runs(&mut dirty, &[(0x4000, 0x1000)]);
    remember_metric_runs(&mut dirty, &[(0x4000, 0x2000)]);
    let mut sample = LookSample::default();
    note_transfer_metrics(Some(&mut sample), Some(&(zero, dirty)));
    assert_eq!(sample.0[RUNS], 2);
    assert_eq!(sample.0[TRANSFER_BYTES], 0x3000);
}

#[test]
fn activity_look_publishes_one_complete_sample() {
    let mut total = [10; LOOK_FIELDS];
    let sample = std::array::from_fn(|i| i as u64);
    merge_look(&mut total, sample);
    assert_eq!(total, std::array::from_fn(|i| 10 + i as u64));
    merge_look(&mut total, std::array::from_fn(|i| u64::MAX - 9 - i as u64));
    assert_eq!(total, [0; LOOK_FIELDS]);
}

#[test]
fn writable_record_requires_every_touched_page_and_tracks_protection() {
    let mut mapped = FxHashMap::default();
    let (t0, t1) = (0x10_0000usize, 0x11_0000usize);
    mapped.insert(t0, TileEntry::with_holes((0, 1), 0));
    mapped.insert(t1, TileEntry::with_holes((0, 2), 1 << 2));

    assert!(recorded_committed(&mapped, t0, t0 + TILE));
    assert!(recorded_committed(&mapped, t0 + 0x800, t1 + 2 * PAGE));
    assert!(!recorded_committed(&mapped, t1 + 2 * PAGE, t1 + 2 * PAGE + 1));
    assert!(!recorded_committed(&mapped, t1 + TILE - 8, t1 + TILE + 8));

    mark_protection(&mut mapped, t0 + 5 * PAGE + 16, 8, false);
    assert!(!recorded_committed(&mapped, t0 + 5 * PAGE, t0 + 5 * PAGE + 1));
    assert!(recorded_committed(&mapped, t0 + 6 * PAGE, t0 + TILE));
    mark_protection(&mut mapped, t0 + 5 * PAGE, PAGE, true);
    assert!(recorded_committed(&mapped, t0, t0 + TILE));
}

#[test]
fn early_protection_ranges_merge_split_and_commit_clears_them() {
    let base = 0x20_0000usize;
    let mut protected = BTreeMap::new();
    early_protection(&mut protected, base + PAGE + 16, 8, false);
    early_protection(&mut protected, base + 3 * PAGE, 3 * PAGE, false);
    early_protection(&mut protected, base + 5 * PAGE, PAGE, true);
    assert_eq!(protected.into_iter().collect::<Vec<_>>(), [(base + PAGE, base + 2 * PAGE), (base + 3 * PAGE, base + 5 * PAGE)]);

    let mut protected = BTreeMap::from([(base, base + 4 * PAGE)]);
    early_remove(&mut protected, base + PAGE, base + 3 * PAGE);
    assert_eq!(protected.into_iter().collect::<Vec<_>>(), [(base, base + PAGE), (base + 3 * PAGE, base + 4 * PAGE)]);
}

#[test]
fn working_set_check_rejects_resident_read_only_pages_without_touching_cold_pages() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READONLY};
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert_ne!(base, 0);
        assert!(!VirtualAlloc(base as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        assert!(!VirtualAlloc((base + PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READONLY).is_null());
        assert!(!VirtualAlloc((base + 2 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_volatile(base as *mut u8, 1);
        assert_eq!(std::ptr::read_volatile((base + PAGE) as *const u8), 0);
        assert!(resident_pages_writable(base, base + PAGE));
        assert!(!resident_pages_writable(base + PAGE, base + 2 * PAGE));
        assert!(resident_pages_writable(base + 2 * PAGE, base + 3 * PAGE));

        let mut cold: windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION = std::mem::zeroed();
        cold.VirtualAddress = (base + 2 * PAGE) as *mut c_void;
        assert_ne!(
            windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                &mut cold as *mut _ as *mut c_void,
                std::mem::size_of_val(&cold) as u32,
            ),
            0
        );
        assert_eq!(cold.VirtualAttributes.Flags & 1, 0, "the metadata query paged memory in");
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn metric_run_tracker_single_attempt_and_retry_match_btreemap() {
    // Single-attempt fast path (zero BTreeMap allocations):
    let mut tracker = MetricRunTracker::Fresh;
    tracker.record(false, &[(0x1000, 0x1000)], &[(0x4000, 0x40), (0x4100, 0x80)]);
    assert!(matches!(tracker, MetricRunTracker::Single { runs: 3, bytes: 0x10C0 }));
    let mut single_sample = LookSample::default();
    note_transfer_metrics_tracker(Some(&mut single_sample), Some(&tracker));
    assert_eq!(single_sample.0[RUNS], 3);
    assert_eq!(single_sample.0[TRANSFER_BYTES], 0x10C0);

    // Retry path spills to BTreeMap and deduplicates overlapping retried ranges identically.
    let mut retry_tracker = MetricRunTracker::Fresh;
    retry_tracker.record(true, &[(0x1000, 0x1000)], &[(0x4000, 0x1000)]);
    retry_tracker.record(false, &[(0x1000, 0x1000)], &[(0x4000, 0x2000)]);
    assert!(matches!(retry_tracker, MetricRunTracker::Merged(_, _)));
    let mut retry_sample = LookSample::default();
    note_transfer_metrics_tracker(Some(&mut retry_sample), Some(&retry_tracker));
    assert_eq!(retry_sample.0[RUNS], 2);
    assert_eq!(retry_sample.0[TRANSFER_BYTES], 0x3000);
}
