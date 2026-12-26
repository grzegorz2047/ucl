use super::*;

/// `query_tile_holes` marks reserved, free, and `PAGE_NOACCESS` pages as holes while clearing
/// bits only for committed, accessible 4 KiB pages.
#[test]
fn query_tile_holes_detects_reserved_noaccess_and_committed_pages() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        // SAFETY: Reserving 2 tiles (128 KiB) with VirtualAlloc returns a 64 KiB-aligned VA.
        let base = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert!(base != 0 && base % TILE == 0);

        // Initially every page in both reserved tiles is a hole.
        assert_eq!(query_tile_holes(base), 0xFFFF);
        assert_eq!(query_tile_holes(base + TILE), 0xFFFF);

        // Commit pages 4..8 as PAGE_READWRITE and page 9 as PAGE_NOACCESS.
        let p4 = VirtualAlloc((base + 4 * PAGE) as *const c_void, 4 * PAGE, MEM_COMMIT, PAGE_READWRITE);
        assert!(!p4.is_null());
        let p9 = VirtualAlloc((base + 9 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_NOACCESS);
        assert!(!p9.is_null());

        // Only bits 4..8 are cleared; reserved [0..4), PAGE_NOACCESS [9], and reserved [10..16) remain holes.
        assert_eq!(query_tile_holes(base), 0xFFFF & !(0b1111u16 << 4));
        assert_eq!(query_tile_holes(base + TILE), 0xFFFF);

        // Commit pages 0..4 and confirm bits 0..4 clear too.
        let p0 = VirtualAlloc(base as *const c_void, 4 * PAGE, MEM_COMMIT, PAGE_READWRITE);
        assert!(!p0.is_null());
        assert_eq!(query_tile_holes(base), 0xFF00);

        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        // Released (MEM_FREE) memory reports all holes.
        assert_eq!(query_tile_holes(base), 0xFFFF);
    }
}

/// Mapping tiles for a placed buffer over partially-committed/reserved memory must preserve
/// uncommitted hole bits so `readback_ranges` does not access-violate,
/// and later commits clear those hole bits so subsequent writes scan cleanly.
#[test]
fn ensure_mapped_with_query_holes_skips_uncommitted_pages_on_readback() {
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

        // Reserve 2 tiles; commit only [base + 0x4000, base + 0x8000) to simulate a
        // non-64KiB-aligned placed buffer with uncommitted prefix [base, base + 0x4000) and
        // uncommitted second tile [base + TILE, base + 2*TILE).
        let base = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert!(base != 0 && base % TILE == 0);
        assert!(!VirtualAlloc((base + 4 * PAGE) as *const c_void, 4 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());

        let mut reserved: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buffer_desc((2 * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .expect("CreateReservedResource");
        let reserved = reserved.expect("reserved buffer");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let rb_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("rb_fence");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        let rb_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("rb_alloc");
        let rb_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rb_alloc, None).expect("rb_list");
        rb_list.Close().expect("rb_list close");

        let readbacks = Arc::new(SharedReadbacks::new(rb_fence.clone(), None));
        let rb_submit = Arc::new(Mutex::new(RbSubmit::new(dev.clone())));
        let mut s = State {
            generation: 1,
            mapping_epoch: 0,
            coordination: SparseCoordination::new(1, 1).unwrap(),
            dev,
            queue,
            fence,
            value: 0,
            event,
            rb_fence,
            rb_value: 0,
            rbq: None,
            rbq_value: 0,
            readbacks,
            rb_submit,
            windows: vec![(base, reserved)],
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

        // Mirrors `place_buffer`: map both tiles probing real OS page commitment.
        s.ensure_mapped(base, 2 * TILE, |t| {
            let holes = query_tile_holes(t);
            (holes, !holes)
        });
        assert_eq!(s.mapped[&base].holes, 0xFF0F, "uncommitted prefix and suffix pages must stay holes");
        assert_eq!(s.mapped[&(base + TILE)].holes, 0xFFFF, "fully reserved tile must have all 16 holes set");

        // Reading back the full 2-tile span must not fault on uncommitted pages.
        s.readback_ranges(&[(base, 2 * TILE)], false);

        // Now incrementally commit [base, base + 4*PAGE) and clear its hole bits (as `committed` does).
        assert!(!VirtualAlloc(base as *const c_void, 4 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        let entry = s.mapped.get_mut(&base).unwrap();
        for i in 0..4 {
            entry.holes &= !(1u16 << i);
        }
        assert_eq!(entry.holes, 0xFF00);

        // Writing to the newly committed page is detected by `scan_page`.
        *(base as *mut u8) = 0x5A;
        let mut dirty = Vec::new();
        let page0 = std::slice::from_raw_parts(base as *const u8, PAGE);
        scan_page(page0, base, &entry.sent[0], &mut dirty);
        assert_eq!(dirty, vec![(base, CHUNK)]);

        s.wait_for(s.value);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// A tile decommitted and committed again before the next submit gets its pool tile back
/// with no new tile mapping (cleared instead). One that is not is unmapped and freed by
/// `flush_parked` (before a submit), or when the free list runs out; a placed buffer's
/// release does not free it while it is parked.
#[test]
fn a_tile_decommitted_and_committed_again_keeps_its_video_memory() {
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
        let base = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert!(base != 0 && base % TILE == 0);
        let mut reserved: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buffer_desc((2 * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .expect("CreateReservedResource");
        let reserved = reserved.expect("reserved buffer");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let rb_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("rb_fence");
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).expect("event");
        let rb_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("rb_alloc");
        let rb_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rb_alloc, None).expect("rb_list");
        rb_list.Close().expect("rb_list close");

        let readbacks = Arc::new(SharedReadbacks::new(rb_fence.clone(), None));
        let rb_submit = Arc::new(Mutex::new(RbSubmit::new(dev.clone())));
        let mut s = State {
            generation: 1,
            mapping_epoch: 0,
            coordination: SparseCoordination::new(1, 1).unwrap(),
            dev,
            queue,
            fence,
            value: 0,
            event,
            rb_fence,
            rb_value: 0,
            rbq: None,
            rbq_value: 0,
            readbacks,
            rb_submit,
            windows: vec![(base, reserved)],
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
        let tile = s.mapped[&base].pool;
        assert_eq!(s.pending, vec![base], "a new tile's mapping waits for the next flush");
        assert_eq!(s.value, 0, "nothing sent yet");
        s.flush_pending();
        assert!(s.pending.is_empty());
        let v = s.value;
        assert!(v > 0, "a new tile is mapped");
        mark_protection(&mut s.mapped, base + PAGE, PAGE, false);
        assert_eq!(s.mapped[&base].not_rw, 1 << 1);

        // decommitted: parked, still mapped, nothing sent to the GPU
        s.decommit_range(base, TILE);
        assert!(!s.mapped.contains_key(&base));
        assert_eq!(s.parked.get(&base), Some(&tile));
        assert!(!s.free.contains(&tile));
        assert_eq!(s.value, v, "no tile mapping changed");
        s.release_if_unused(base, tile);
        assert!(!s.free.contains(&tile) && s.cooling.is_empty(), "a parked tile is not free");

        assert!(s.runs.is_empty() && runs_of(&s).is_empty());
        // committed again: the same tile, cleared, no new mapping
        s.to_zero.clear();
        let gen = mapped_gen();
        s.commit_range(base, TILE);
        assert_eq!(s.runs, BTreeMap::from([(base, base + TILE)]));
        assert_eq!(s.mapped[&base].pool, tile);
        assert_eq!(s.mapped[&base].holes, 0);
        assert_eq!(s.mapped[&base].not_rw, 0, "recommitted pages use their commit protection");
        assert!(s.parked.is_empty());
        assert_eq!(s.to_zero, BTreeSet::from([(base, TILE)]));
        assert_eq!(s.value, v, "no tile mapping changed");
        assert!(mapped_gen() > gen, "readers of `mapped` see it changed");
        mark_protection(&mut s.mapped, base + 2 * PAGE, PAGE, false);
        s.decommit_range(base + 2 * PAGE, PAGE);
        s.commit_range(base + 2 * PAGE, PAGE);
        assert_eq!(s.mapped[&base].not_rw, 0, "a partially recommitted page is writable again");
        s.decommit_range(base + 3 * PAGE, PAGE);
        s.commit_range_with_protection(base + 3 * PAGE, PAGE, false);
        assert_eq!(s.mapped[&base].not_rw, 1 << 3, "commit and protection publish as one record update");
        s.commit_range(base + 3 * PAGE, PAGE);

        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });
        // decommitted and flushed (as before a submit): unmapped and quarantined until the
        // unmap fence completes, then cooling, not free yet
        s.decommit_range(base, TILE);
        assert!(s.flush_parked());
        assert!(s.parked.is_empty());
        assert!(s.quarantined.iter().any(|b| b.tiles.contains(&tile)));
        assert!(!s.cooling.iter().any(|c| c.0 == tile) && !s.free.contains(&tile));
        assert!(s.value > v, "the unmapping is sent");
        assert!(!s.flush_parked(), "nothing left to flush");
        s.wait_for(s.value);
        assert!(s.drain_quarantined());
        assert!(s.cooling.iter().any(|c| c.0 == tile) && !s.free.contains(&tile));

        // no free tile left: neither the parked tile (mapped at its address until the next
        // flush) nor the one cooling is taken for the next commit, but a new pool's. Before,
        // the parked one was unmapped and taken at once.
        s.commit_range(base, TILE);
        let parked = s.mapped[&base].pool;
        assert_ne!(parked, tile, "the cooling tile is not taken");
        s.decommit_range(base, TILE);
        s.free.clear();
        s.commit_range(base + TILE, TILE);
        assert_eq!(s.parked.get(&base), Some(&parked), "still parked");
        let tile = s.mapped[&(base + TILE)].pool;
        assert_ne!(tile.0, parked.0, "a tile of a new pool");
        assert!(!s.mapped.contains_key(&base));
        assert!(s.flush_parked());
        assert!(!s.cooling.iter().any(|c| c.0 == parked), "unmapped at the flush, quarantined");
        s.wait_for(s.value);
        assert!(s.drain_quarantined());
        assert_eq!(s.cooling.back().map(|c| c.0), Some(parked), "unmapped at the flush, then cooling");

        // a placed buffer uses the tile: the window keeps it when it is decommitted and
        // flushed, memory committed there again is the buffer's, and it is free only once
        // the buffer is gone and it was decommitted
        *s.pinned.entry(tile).or_default() += 1;
        let at = base + TILE;
        assert!(s.pending.contains(&at), "its mapping is not sent yet");
        s.decommit_range(at, TILE);
        assert!(!s.flush_parked(), "nothing to unmap");
        assert_eq!(s.kept.get(&at), Some(&tile));
        assert!(!s.free.contains(&tile));
        // kept before its mapping was sent: that stays pending, and the commit that takes the
        // tile back sends it
        let v = s.value;
        s.flush_pending();
        assert_eq!((s.value, &s.pending), (v, &vec![at]), "no mapping of a kept tile");
        s.commit_range(at, TILE);
        s.flush_pending();
        assert!(s.value > v && s.pending.is_empty(), "mapped with the commit");
        s.decommit_range(at, TILE);
        assert!(!s.flush_parked(), "nothing to unmap");
        assert_eq!(s.kept.get(&at), Some(&tile));
        let v = s.value;
        s.to_zero.clear();
        s.commit_range(at, TILE);
        assert_eq!(s.mapped[&at].pool, tile, "the buffer's tile");
        assert_eq!(s.to_zero, BTreeSet::from([(at, TILE)]));
        assert_eq!(s.value, v, "no tile mapping changed");
        s.decommit_range(at, TILE);
        assert!(!s.flush_parked());
        s.pinned.remove(&tile);
        s.release_if_unused(at, tile);
        assert!(s.kept.is_empty() && !s.cooling.iter().any(|c| c.0 == tile));
        assert!(s.flush_parked());
        s.wait_for(s.value);
        assert!(s.drain_quarantined());
        assert!(s.cooling.iter().any(|c| c.0 == tile) && !s.free.contains(&tile));

        assert_eq!(s.runs, runs_of(&s));
        // committed and decommitted again before a flush: no mapping is sent for it
        s.flush_pending();
        s.flush_parked();
        let v = s.value;
        s.commit_range(base, TILE);
        assert_eq!(s.pending, vec![base]);
        s.decommit_range(base, TILE);
        s.flush_pending(); // as for an upload or readback before the title's next submit
        assert_eq!(s.value, v, "a tile gone before the flush is not mapped");
        assert_eq!(s.pending, vec![base], "parked, its mapping never sent: still pending");
        // taken back from `parked`: the flush now sends its mapping
        s.commit_range(base, TILE);
        s.flush_pending();
        assert!(s.pending.is_empty());
        assert!(s.value > v, "a tile parked before its mapping was sent is mapped");

        // neighbours are one run, a tile taken out of it leaves the other
        s.commit_range(base, 2 * TILE);
        assert_eq!(s.runs, BTreeMap::from([(base, base + 2 * TILE)]));
        s.decommit_range(base, TILE);
        assert_eq!(s.runs, BTreeMap::from([(base + TILE, base + 2 * TILE)]));
        s.decommit_range(base + TILE, PAGE);
        assert_eq!(s.runs, runs_of(&s), "a tile with pages left stays");
        s.flush_pending();

        s.wait_for(s.value);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}
