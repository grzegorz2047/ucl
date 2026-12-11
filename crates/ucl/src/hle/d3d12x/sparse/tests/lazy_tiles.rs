use super::*;

/// A state of `tiles` tiles for the lazy tests, its window's CPU pages committed and the title's
/// queue. None: no GPU whose unmapped tiles read zeros (the lazy path is left out there).
unsafe fn lazy_state(tiles: usize) -> Option<(usize, State, ID3D12CommandQueue)> {
    let dev = test_device();
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).ok()?;
    if software(&dev) || o.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
        return None;
    }
    let (base, s) = test_state_with_reserved(tiles);
    assert!(!VirtualAlloc(base as *const c_void, tiles * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
    let queue: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
    Some((base, s, queue))
}

/// `len` bytes of the window at `va` as the GPU has them, after what was sent to it.
unsafe fn window_bytes(s: &mut State, va: usize, len: usize) -> Vec<u8> {
    let mut d = buffer_desc(len as u64);
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    let mut back: Option<ID3D12Resource> = None;
    s.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back).expect("readback buffer");
    let back = back.expect("readback buffer");
    let (base, window) = (s.windows[0].0, s.windows[0].1.clone());
    let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
    let list: ID3D12GraphicsCommandList = s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
    list.CopyBufferRegion(&back, 0, &window, (va - base) as u64, len as u64);
    list.Close().expect("Close");
    s.flush_pending();
    s.queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
    s.signal();
    s.wait_for(s.value);
    let mut p = std::ptr::null_mut();
    back.Map(0, None, Some(&mut p)).expect("Map");
    let out = std::slice::from_raw_parts(p as *const u8, len).to_vec();
    back.Unmap(0, None);
    out
}

/// Tile `t`'s CPU pages written with bytes made from `seed`; its pages, for a submit's dirty list.
unsafe fn write_tile(t: usize, seed: u64) -> Vec<usize> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in 0..TILE / 8 {
        *(t as *mut u64).add(i) = next(&mut x);
    }
    (t..t + TILE).step_by(PAGE).collect()
}

/// With `UCL_SPARSE_LAZY` a committed tile gets no video memory until the CPU's first bytes
/// go up to it; they reach the GPU, and a later submit with nothing written leaves them there
/// (a tile cleared one submit after its bytes went up would read zeros). A tile never written
/// keeps none and reads zeros.
#[test]
fn a_lazy_tile_gets_memory_at_its_first_bytes_and_keeps_them() {
    let lazy = Lazy::on(true);
    unsafe {
        let Some((base, mut s, queue)) = lazy_state(2) else { return crate::gpu::recomp::runner::skip_test("no GPU with tiled resources tier 2") };
        s.commit_range(base, 2 * TILE);
        assert_eq!(s.mapped[&base].pool, LAZY, "committed: listed with no video memory");
        assert_eq!(s.mapped[&(base + TILE)].pool, LAZY);
        // a used pool tile on hand, so that its old bytes would show if it were not cleared
        s.no_memory = None;
        let dirty = write_tile(base, 7);
        s.before_execute_on(&queue, &dirty, PAGE);
        assert_ne!(s.mapped[&base].pool, LAZY, "its first bytes gave it a pool tile");
        assert_eq!(s.mapped[&(base + TILE)].pool, LAZY, "the tile never written has none");
        let cpu = std::slice::from_raw_parts(base as *const u8, TILE).to_vec();
        assert!(window_bytes(&mut s, base, TILE) == cpu, "the bytes reached the GPU");
        s.before_execute_on(&queue, &[], PAGE);
        s.before_execute_on(&queue, &[], PAGE);
        assert!(window_bytes(&mut s, base, TILE) == cpu, "and are still there two submits later");
        assert!(window_bytes(&mut s, base + TILE, TILE).iter().all(|&b| b == 0), "a tile with no memory reads zeros");
    }
    drop(lazy);
}

/// Mappings sent by threads with a queue and a window each all hold. Before, an Intel GPU ran
/// those of several queues at once, and some tiles read zeros for good
/// (`real::send_tile_mapping`).
#[test]
fn mappings_sent_by_several_threads_at_once_all_hold() {
    let lost: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4u64)
            .map(|t| {
                scope.spawn(move || unsafe {
                    let dev = test_device();
                    (0..40u64).filter(|round| !one_mapping_holds(&dev, t * 1000 + round)).count()
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).sum()
    });
    assert_eq!(lost, 0, "tiles of 160 that do not hold what was copied into them");
}

/// A window of one tile in a state of its own: whether it reads the bytes uploaded to it.
unsafe fn one_mapping_holds(dev: &ID3D12Device, seed: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    let base = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
    assert!(base != 0 && base % TILE == 0);
    let mut buf: Option<ID3D12Resource> = None;
    dev.CreateReservedResource(&buffer_desc(TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).expect("CreateReservedResource");
    let mut s = new_state(dev, vec![(base, buf.expect("reserved buffer"))]).expect("state");
    let queue = s.queue.clone();
    s.commit_range(base, TILE);
    let dirty = write_tile(base, seed);
    s.before_execute_on(&queue, &dirty, PAGE);
    let holds = window_bytes(&mut s, base, TILE) == std::slice::from_raw_parts(base as *const u8, TILE);
    drop(s);
    assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    holds
}

/// Bytes that found no video memory at an upload are owed and go up whole once there is some.
#[test]
fn bytes_that_found_no_memory_go_up_once_there_is_some() {
    let lazy = Lazy::on(true);
    unsafe {
        let Some((base, mut s, queue)) = lazy_state(1) else { return crate::gpu::recomp::runner::skip_test("no GPU with tiled resources tier 2") };
        s.commit_range(base, TILE);
        let dirty = write_tile(base, 11);
        lazy.no_tiles(true);
        s.before_execute_on(&queue, &dirty, PAGE);
        assert_eq!(s.mapped[&base].pool, LAZY, "no video memory to be had: still none");
        assert!(s.starved.contains(&base), "its bytes are owed");
        lazy.no_tiles(false);
        s.no_memory = None;
        s.before_execute_on(&queue, &[], PAGE);
        assert_ne!(s.mapped[&base].pool, LAZY, "a submit with nothing written gives it its memory");
        let cpu = std::slice::from_raw_parts(base as *const u8, TILE).to_vec();
        assert!(window_bytes(&mut s, base, TILE) == cpu, "and all its bytes");
    }
    drop(lazy);
}

/// A memory write the title records on a list gives the tile its memory before the list runs
/// (`give_memory`); a placed buffer over a tile that finds none leaves it out of its mapping
/// instead of mapping pool tile u32::MAX.
#[test]
fn a_recorded_write_gives_memory_and_a_buffer_never_maps_the_sentinel() {
    let lazy = Lazy::on(true);
    unsafe {
        let Some((base, mut s, _queue)) = lazy_state(2) else { return crate::gpu::recomp::runner::skip_test("no GPU with tiled resources tier 2") };
        s.commit_range(base, 2 * TILE);
        s.give_memory(&[(base + 8, 8)]);
        assert_ne!(s.mapped[&base].pool, LAZY, "the recorded write's tile got memory");
        assert_eq!(s.mapped[&(base + TILE)].pool, LAZY, "the other did not");
        lazy.no_tiles(true);
        let tiles = s.buffer_tiles(base, 2 * TILE);
        assert!(tiles.iter().all(|&(_, tile)| tile != LAZY), "no tile of a buffer is the sentinel: {tiles:?}");
        assert!(tiles.iter().any(|&(t, _)| t == base), "the tile with memory is the buffer's");
    }
    drop(lazy);
}

/// Decommitting a tile with no video memory frees and parks nothing; committed again it is
/// listed again. With the switch off a commit maps at once, as before.
#[test]
fn a_lazy_tile_decommits_without_a_pool_tile_and_off_maps_at_commit() {
    unsafe {
        let lazy = Lazy::on(true);
        let Some((base, mut s, _queue)) = lazy_state(1) else { return crate::gpu::recomp::runner::skip_test("no GPU with tiled resources tier 2") };
        s.commit_range(base, TILE);
        let (free, parked) = (s.free.len(), s.parked.len());
        s.decommit_range(base, TILE);
        assert!(!s.mapped.contains_key(&base), "gone from the window");
        assert_eq!((s.free.len(), s.parked.len()), (free, parked), "no pool tile freed or parked");
        s.commit_range(base, TILE);
        assert_eq!(s.mapped[&base].pool, LAZY, "listed again");
        drop(lazy);
        let off = Lazy::on(false);
        let Some((base2, mut s2, _q2)) = lazy_state(1) else { return };
        s2.commit_range(base2, TILE);
        assert_ne!(s2.mapped[&base2].pool, LAZY, "off: mapped at the commit");
        drop(off);
    }
}

/// `flush_parked` must keep unmapped pool tiles out of `free` (and `take_tile` must not reuse
/// them) while the sparse queue's unmap fence is still in flight on the GPU.
#[test]
fn flush_parked_does_not_free_or_reuse_tiles_while_unmap_is_in_flight() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });
        let (base, mut s) = test_state_with_reserved(2);
        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);

        let gate: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate fence");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        s.queue.Wait(&gate, 1).expect("gate sparse queue");

        s.decommit_range(base, TILE);
        s.free.clear();
        assert!(s.flush_parked());
        assert!(
            !s.free.contains(&tile) && !s.cooling.iter().any(|c| c.0 == tile),
            "unmapped tile must remain quarantined until unmap fence completes"
        );

        // While the unmap is still blocked on `gate`, committing another tile must not steal `tile`.
        s.commit_range(base + TILE, TILE);
        assert_ne!(s.mapped[&(base + TILE)].pool, tile, "in-flight unmapped tile must not be reused before GPU completion");

        gate.Signal(1).expect("release sparse queue");
        s.wait_for(s.value);
        assert!(s.drain_quarantined(), "completed unmap batch should drain after fence completion");
        assert!(
            s.cooling.iter().any(|c| c.0 == tile) && !s.free.contains(&tile),
            "unmapped tile must go on to cool (`cooling`) once unmap fence completes"
        );
        drop(_unblock);
        s.wait_for(s.value);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// A page committed on first use (`kernelx::lazy`, `alloc_lazy`) that the GPU's results reach
/// as zeros stays uncommitted and reads as clean zeros; any other bytes land and commit it.
#[test]
fn zeros_from_the_gpu_onto_a_lazy_page_leave_it_uncommitted() {
    use crate::hle::kernelx::lazy;
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_RELEASE};

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        // told committed (no holes), the CPU pages left for first use, as `alloc_lazy` does
        s.commit_range(base, 2 * TILE);
        lazy::mark_sparse(base, 2 * TILE);
        let committed = |p: usize| {
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0 && m.State == MEM_COMMIT
        };
        let gen = s.mapped[&base].gen;
        assert!(s.chunk_clean(base + 0x40), "zeros, as sent");
        assert_eq!(query_tile_holes(base + TILE), 0, "a lazy tile has no holes: its CPU writes go up");
        let zeros = [0u8; 256];
        s.copy_back(zeros.as_ptr() as *mut u8, base + 0x200, 0, 256, gen, true);
        s.store_imm(base + 0x300, 0, 8, gen, 0, true, 0);
        assert!(lazy::sparse_is_marked(base) && !committed(base), "zeros onto zeros: left uncommitted");
        // bytes that are not zeros land, and commit the page
        let back: Vec<u8> = (0..256u32).map(|i| (i as u8) | 1).collect();
        s.copy_back(back.as_ptr() as *mut u8, base + 0x200, 0, 256, gen, true);
        assert!(!lazy::sparse_is_marked(base) && committed(base));
        assert_eq!(std::slice::from_raw_parts((base + 0x200) as *const u8, 256), &back[..]);
        // so does an immediate that is not zero, on the other tile
        let gen1 = s.mapped[&(base + TILE)].gen;
        s.store_imm(base + TILE + 0x40, 0x55, 4, gen1, 0, true, 0);
        assert!(!lazy::sparse_is_marked(base + TILE));
        assert_eq!(*((base + TILE + 0x40) as *const u32), 0x55);
        lazy::unmark_sparse(base, 2 * TILE);
        s.wait_for(s.value);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// `flush_parked` must keep unmapped pool tiles quarantined until every active title queue has
/// finished its prior work, even after `s.queue` itself finishes unmapping.
#[test]
fn flush_parked_quarantines_tiles_until_title_queues_finish() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        let title_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);

        let title_gate: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("title gate fence");
        let _unblock = SignalOnDrop(title_gate.clone(), 1);
        title_q.Wait(&title_gate, 1).expect("gate title queue");

        s.decommit_range(base, TILE);
        s.free.clear();
        assert!(s.flush_parked_for(std::slice::from_ref(&title_q), &[], false));

        // Even after `s.queue` finishes `unmap_tiles`, `title_q` is still gated behind `title_gate`.
        s.wait_for(s.value);
        assert!(!s.drain_quarantined(), "tile must remain quarantined while title queue has work in flight");
        assert!(!s.free.contains(&tile) && !s.cooling.iter().any(|c| c.0 == tile));

        s.commit_range(base + TILE, TILE);
        assert_ne!(s.mapped[&(base + TILE)].pool, tile, "must not reuse tile still in use by title queue");

        title_gate.Signal(1).expect("release title queue");
        let start = std::time::Instant::now();
        while !s.drain_quarantined() && start.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            s.cooling.iter().any(|c| c.0 == tile) && !s.free.contains(&tile),
            "tile must go on to cool (`cooling`) after title queue completes"
        );
        drop(_unblock);
        s.wait_for(s.value);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// Sub-tile decommits (two 32 KiB halves, sixteen 4 KiB pages, or decommitting the last
/// remaining committed page) must unmap the tile and return unpinned pool tiles to `free`
/// once `holes` reaches `0xFFFF`, pruning stale `to_zero` entries for unmapped tiles.
#[test]
fn decommit_sub_tile_reclaims_pool_tile_when_all_pages_become_holes() {
    let mut mapped: FxHashMap<usize, TileEntry> = FxHashMap::default();
    let mut pinned: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut free: Vec<(u32, u32)> = Vec::new();
    let mut to_zero: BTreeSet<(usize, usize)> = BTreeSet::new();

    // 1. Two 32 KiB decommits across a full 64 KiB tile.
    let t0 = 0x10_0000usize;
    mapped.insert(t0, TileEntry::with_holes((0, 10), 0));
    assert!(decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t0, TILE / 2).is_empty());
    assert_eq!(mapped[&t0].holes, 0x00FF);
    assert_eq!(to_zero.len(), 8);
    assert!(free.is_empty());

    let unmapped = decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t0 + TILE / 2, TILE / 2);
    assert_eq!(unmapped, vec![t0]);
    assert!(!mapped.contains_key(&t0));
    assert_eq!(free, vec![(0, 10)]);
    assert!(to_zero.is_empty(), "stale to_zero entries for the unmapped tile must be pruned");

    // 2. Sixteen individual 4 KiB decommits in reverse order.
    let t1 = 0x20_0000usize;
    free.clear();
    mapped.insert(t1, TileEntry::with_holes((0, 11), 0));
    for i in (1..PAGES_PER_TILE).rev() {
        let u = decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t1 + i * PAGE, PAGE);
        assert!(u.is_empty(), "tile still has committed pages after step {i}");
    }
    assert!(free.is_empty());
    let u = decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t1, PAGE);
    assert_eq!(u, vec![t1]);
    assert!(!mapped.contains_key(&t1));
    assert_eq!(free, vec![(0, 11)]);
    assert!(to_zero.is_empty());

    // 3. Pinned tile decommitted in two halves: unmapped from `mapped`, NOT returned to `free`.
    let t2 = 0x30_0000usize;
    free.clear();
    mapped.insert(t2, TileEntry::with_holes((0, 12), 0));
    pinned.insert((0, 12), 1);
    assert!(decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t2, TILE / 2).is_empty());
    let u = decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t2 + TILE / 2, TILE / 2);
    assert_eq!(u, vec![t2]);
    assert!(!mapped.contains_key(&t2));
    assert!(free.is_empty(), "pinned pool tile must not return to free list");
    assert!(to_zero.is_empty());

    // 4. Single-committed-page tile decommit reclaims tile without dropping another tile's to_zero.
    let t3 = 0x40_0000usize;
    let t4 = 0x50_0000usize;
    mapped.insert(t3, TileEntry::with_holes((0, 13), 0xFFFF & !(1u16 << 2)));
    mapped.insert(t4, TileEntry::with_holes((0, 14), 0));
    assert!(decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t4, PAGE).is_empty());
    assert_eq!(to_zero, BTreeSet::from([(t4, PAGE)]));
    let u = decommit_tiles(&mut mapped, &pinned, &mut free, &mut to_zero, t3 + 2 * PAGE, PAGE);
    assert_eq!(u, vec![t3]);
    assert_eq!(free, vec![(0, 13)]);
    assert_eq!(to_zero, BTreeSet::from([(t4, PAGE)]), "unrelated mapped tile's to_zero must remain");

    // 5. The pieces as runs: neighbours together, pieces inside a whole tile with it.
    let t5 = 0x60_0000usize;
    to_zero.extend([(t5, TILE), (t5 + 3 * PAGE, PAGE), (t5 + TILE, TILE), (t5 + 2 * TILE + PAGE, PAGE)]);
    assert_eq!(zero_runs(to_zero), vec![(t4, PAGE), (t5, 2 * TILE), (t5 + 2 * TILE + PAGE, PAGE)]);
}
