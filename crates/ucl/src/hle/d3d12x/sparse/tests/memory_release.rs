use super::*;

/// A block freed on one thread while another allocates: its address goes back to the
/// windows only once it is decommitted (released first, the decommit came after another
/// thread had the same address again: that thread's writes faulted).
#[test]
fn a_freed_block_is_decommitted_before_its_address_is_reused() {
    if crate::gpu::uma::get().is_none_or(|u| !u.has_sparse()) {
        return;
    }
    let threads: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| unsafe {
                for i in 0..2000u64 {
                    let Some((p, n)) = alloc(TILE, TILE) else { continue };
                    std::ptr::write_volatile(p as *mut u64, i);
                    std::ptr::write_volatile((p + n - 8) as *mut u64, i);
                    assert_eq!(std::ptr::read_volatile(p as *const u64), i);
                    assert!(free(p));
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}

/// A placed buffer released while another thread holds the sparse state: the release does
/// not wait for the state, and the next `lock_state` lets the buffer go.
#[test]
fn a_buffer_released_while_the_state_is_held_does_not_wait_for_it() {
    const RES: usize = 0x7ff0_dead_0000;
    assert!(returns_while_the_state_is_held(|| forget_buffer(RES)), "forget_buffer waited for the sparse state's lock");
    drop(lock_state());
    assert!(!FORGOTTEN.lock().unwrap().contains(&RES));
}


/// Freeing the last tile in use of a pool and taking a tile again takes the retired pool
/// back, not a new heap each time (#913: 288 pools of 64 MB, 18 GB asked of a 12 GB card).
#[test]
fn a_pool_retired_a_moment_ago_is_taken_back() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.expect("D3D12 device");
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
            windows: Vec::new(),
            window_sizes: Vec::new(),
            pools: Vec::new(),
            pending_priority_heaps: Vec::new(),
            free: FreePools::new(),
            cooling: VecDeque::new(),
            retired: Vec::new(),
            retire_tried: std::time::Instant::now(),
            parked: FxHashMap::default(),
            kept: FxHashMap::default(),
            pending: Vec::new(),
            mapped: FxHashMap::default(),
            pinned: FxHashMap::default(),
            pinned_at: FxHashMap::default(),
            aliased_tiles: FxHashMap::default(),
            phys_home_tile: FxHashMap::default(),
            tile_phys_home: FxHashMap::default(),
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

        let (first, reused) = s.take_tile().expect("a tile from a new pool");
        assert!(!reused, "a new pool's tile needs no clearing");
        s.free.push(first);
        s.retire_free_pools();
        assert_eq!(s.retired.len(), 1, "an all-free pool is retired");
        for round in 0..8 {
            let (tile, reused) = s.take_tile().expect("a tile");
            assert!(reused, "round {round}: a tile of a retired pool is cleared before use");
            s.free.push(tile);
            s.retire_free_pools();
            assert_eq!(s.retired.len(), 1, "round {round}: the retired pool was taken back, not a new one made");
            assert_eq!(s.pools.iter().filter(|p| p.is_some()).count(), 0, "round {round}");
        }
    }
}

/// A title frees its tiles in runs spread over all its pools: the pools of the freed runs go
/// back. With pools of 64 MiB none of these did (every pool kept the tiles still in use).
#[test]
fn pools_of_freed_runs_go_back() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        // 192 MiB of tiles, taken in order as a title's first commits take them
        const TILES: usize = 3072;
        let tiles: Vec<(u32, u32)> = (0..TILES).map(|_| s.take_tile().expect("a tile").0).collect();
        let made = s.pools.iter().filter(|p| p.is_some()).count();
        assert_eq!(made * POOL_TILES as usize, TILES, "the tiles fill whole pools");
        // of every 64 MiB the title keeps the first 4 MiB and frees the rest
        let (mut kept, mut freed) = (0, 0);
        for (i, &t) in tiles.iter().enumerate() {
            if i % 1024 < 64 {
                kept += 1;
            } else {
                s.free.push(t);
                freed += 1;
            }
        }
        s.retire_free_pools();
        let left = s.pools.iter().filter(|p| p.is_some()).count() * POOL_TILES as usize;
        assert_eq!(s.free.len() + s.retired.len() * POOL_TILES as usize, freed, "every freed tile is free or its pool retired");
        assert!(left <= kept * 2, "{left} tiles of video memory stay in pools for {kept} tiles in use ({} MiB for {} MiB)", left * TILE >> 20, kept * TILE >> 20);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}
