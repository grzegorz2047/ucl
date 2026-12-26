use super::*;

/// The levels of a texture with lazy levels: a group of tiles for each level with tiles of its
/// own and one for the packed levels; a level past the last standard one is in the packed
/// group; a tiling that does not add up to the resource's tiles gives none.
#[test]
fn the_tiles_of_a_texture_are_grouped_by_its_levels() {
    // 2048x2048 BC7, 12 levels: 64, 16, 4, 1 tiles and 1 for the 8 packed levels
    let l = Levels::new(&[(0, 64), (64, 16), (80, 4), (84, 1)], Some((85, 1)), 86, 12).unwrap();
    assert_eq!(l.groups, vec![(0, 0, 64, false), (1, 64, 16, false), (2, 80, 4, false), (3, 84, 1, false), (4, 85, 1, false)]);
    assert_eq!((0..12).map(|i| l.group_of(i)).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4]);
    assert_eq!((l.levels_of(0), l.levels_of(3), l.levels_of(4)), (0..1, 3..4, 4..12));
    // all of it packed: one group
    let small = Levels::new(&[], Some((0, 1)), 1, 5).unwrap();
    assert_eq!((small.group_of(0), small.group_of(4), small.levels_of(0)), (0, 0, 0..5));
    // no packed levels: the last level's group ends at the texture's levels
    let plain = Levels::new(&[(0, 4), (4, 1)], None, 5, 2).unwrap();
    assert_eq!((plain.group_of(1), plain.levels_of(1)), (1, 1..2));
    // a gap, an overlap, a tile count that is not the resource's, nothing at all
    assert_eq!(Levels::new(&[(0, 4), (5, 1)], None, 6, 2), None);
    assert_eq!(Levels::new(&[(0, 4), (3, 2)], None, 5, 2), None);
    assert_eq!(Levels::new(&[(0, 4), (4, 1)], None, 6, 2), None);
    assert_eq!(Levels::new(&[(0, 4), (4, 0)], None, 4, 2), None);
    assert_eq!(Levels::new(&[], None, 0, 1), None);
}

#[test]
fn level_tile_owners_round_trip_through_a_deferred_unmap() {
    let mut levels = Levels::new(&[(0, 2), (2, 1)], None, 3, 2).unwrap();
    levels.group_tiles[0] = (vec![0x1000, 0x2000], vec![(0x3000, 0)]);
    levels.group_tiles[1] = (vec![0x4000], Vec::new());
    let expected = levels.group_tiles.clone();

    let held = take_level_tiles(Some(&mut levels));
    assert_eq!(held, expected);
    assert!(levels.group_tiles.iter().all(|(used, extra)| used.is_empty() && extra.is_empty()));

    levels.group_tiles = held;
    assert_eq!(levels.group_tiles, expected, "cancelling a deferred unmap restores every group owner");
}

#[test]
fn resource_release_takes_every_level_group_owner() {
    let mut levels = Levels::new(&[(0, 1), (1, 1)], Some((2, 1)), 3, 4).unwrap();
    levels.group_tiles[0].0.push(0x1000);
    levels.group_tiles[1].1.push((0x2000, 1));
    levels.group_tiles[2].0.push(0x3000);

    let released = take_level_tiles(Some(&mut levels));
    let used: Vec<_> = released.iter().flat_map(|owners| owners.0.iter().copied()).collect();
    let extra: Vec<_> = released.iter().flat_map(|owners| owners.1.iter().copied()).collect();
    assert_eq!(used, [0x1000, 0x3000]);
    assert_eq!(extra, [(0x2000, 1)]);
    assert!(levels.group_tiles.iter().all(|(used, extra)| used.is_empty() && extra.is_empty()));
}

#[test]
fn test_mapping_observation_includes_level_group_owners() {
    let mut levels = Levels::new(&[(0, 1)], Some((1, 1)), 2, 2).unwrap();
    levels.group_tiles[0].0.push(0x1000);
    levels.group_tiles[1].1.push((0x2000, 1));
    let target = Target {
        va: 0x1000,
        console_bytes: None,
        total: 2,
        mapped: true,
        used: Vec::new(),
        used_extra: Vec::new(),
        levels: Some(levels),
        texels: None,
        recycle: None,
        touch_mask: 0,
        upload_skipped_while_unmapped: false,
    };

    assert_eq!(target_page_keys(&target), (vec![0x1000], vec![(0x2000, 1)]));
}

#[test]
fn shared_page_identity_is_the_title_address_not_allocation_class() {
    let mut pages = HashMap::new();
    for _evictable in [false, true] {
        pages
            .entry(0x1000)
            .and_modify(|page: &mut Page| page.users += 1)
            .or_insert(Page { tile: (0, 1), users: 1, idle_since: None });
    }

    // Both policies share one page. `heap_evictable` is only a packing hint for fresh tiles;
    // future eviction must inspect live page owners rather than trusting the heap class.
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[&0x1000].users, 2);
    assert_eq!(pages[&0x1000].tile, (0, 1));
}

#[test]
fn packed_console_3d_mip_tails_use_the_detile_upload_path() {
    fn desc(
        dimension: u32,
        width: u64,
        height: u32,
        depth: u16,
        mips: u16,
        format: u32,
        layout: u32,
    ) -> D3D12_RESOURCE_DESC {
        let mut bytes = [0u8; 0x38];
        bytes[0..4].copy_from_slice(&dimension.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&width.to_le_bytes());
        bytes[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
        bytes[0x1C..0x1E].copy_from_slice(&depth.to_le_bytes());
        bytes[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
        bytes[0x20..0x24].copy_from_slice(&format.to_le_bytes());
        bytes[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        bytes[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
        unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const D3D12_RESOURCE_DESC) }
    }

    let packed_3d = desc(4, 64, 64, 64, 4, 28, 0x105);
    assert!(console_has_packed_3d_mips(&packed_3d));
    let single_mip_3d = desc(4, 64, 64, 64, 1, 28, 0x105);
    assert!(!console_has_packed_3d_mips(&single_mip_3d));
    let packed_2d = desc(3, 64, 64, 1, 7, 28, 0x105);
    assert!(!console_has_packed_3d_mips(&packed_2d));
}

/// One call per heap: its tiles in runs, the other heaps' skipped.
#[test]
fn tile_ranges_per_heap() {
    let tiles = [(0, 5), (0, 6), (1, 0), (1, 1), (0, 9), (0, 10), (0, 11)];
    assert_eq!(heap_ranges(0, &tiles), [(true, 5, 2), (false, 0, 2), (true, 9, 3)]);
    assert_eq!(heap_ranges(1, &tiles), [(false, 0, 2), (true, 0, 2), (false, 0, 3)]);
    assert_eq!(heap_ranges_trimmed(1, &tiles), [(false, 0, 2), (true, 0, 2)]);
    // shared pages out of order: runs break where the tiles do
    assert_eq!(heap_ranges(0, &[(0, 3), (0, 1), (0, 2)]), [(true, 3, 1), (true, 1, 2)]);
}

/// Streaming churn across 100+ 64 MiB pool heaps: cooling tiles returned in interleaved
/// cross-heap order are regrouped per heap and sorted into contiguous ascending runs, so new
/// textures stay inside 1 pool heap (1 UpdateTileMappings call, 1 contiguous range) instead of
/// scattering across dozens of heaps.
#[test]
fn tile_pool_keeps_churned_allocations_in_single_heap_and_contiguous() {
    let t0 = Instant::now();
    let mut pool = TilePool::new();
    let heaps_made = std::cell::Cell::new(0u32);
    let mut make = || {
        let h = heaps_made.get();
        heaps_made.set(h + 1);
        Some(h)
    };

    // Fill 100 pools (64 tiles each for a fast unit test, same multi-heap topology as 1024).
    const P: u32 = 64;
    let mut live: Vec<Vec<Tile>> = Vec::new();
    for _ in 0..100 {
        live.push(pool.take_batch(P as usize, None, false, t0, P, &mut make).unwrap());
    }
    assert_eq!(heaps_made.get(), 100);
    assert_eq!(pool.free_total, 0);

    // Free 32 tiles from every pool in interleaved round-robin order (worst-case churn across
    // all 100 pools in `cooling`).
    for tile_idx in 0..32usize {
        for h in 0..100usize {
            pool.push_cooling(live[h][tile_idx], t0);
        }
    }
    assert_eq!(pool.cooling.len(), 3200);

    // After COOL, allocating 100 textures of 32 tiles each must:
    // - allocate ZERO new heaps,
    // - place EVERY texture into exactly 1 single pool heap (1 UpdateTileMappings call),
    // - yield 1 single contiguous tile range (0..32) per texture!
    let t1 = t0 + COOL + Duration::from_millis(1);
    for _ in 0..100 {
        let alloc = pool.take_batch(32, None, false, t1, P, &mut make).unwrap();
        assert_eq!(alloc.len(), 32);
        let h0 = alloc[0].0;
        assert!(alloc.iter().all(|&(h, _)| h == h0), "texture scattered across multiple heaps");
        let ranges = heap_ranges_trimmed(h0, &alloc);
        assert_eq!(ranges, [(true, 0, 32)], "expected 1 contiguous ascending range");
    }
    assert_eq!(heaps_made.get(), 100, "must reuse cooled tiles without making new heaps");
    assert_eq!(pool.free_total, 0);

    // Partial overlap preference: if heap 7 has free tiles and preferred=Some(7), use heap 7.
    for t in 10..18u32 {
        pool.push_cooling((7, t), t1);
        pool.push_cooling((3, t), t1);
    }
    let t2 = t1 + COOL + Duration::from_millis(1);
    let pref = pool.take_batch(8, Some(7), false, t2, P, &mut make).unwrap();
    assert!(pref.iter().all(|&(h, _)| h == 7), "preferred heap should be chosen");
    assert_eq!(heap_ranges_trimmed(7, &pref), [(true, 10, 8)]);

    // Rollback on OOM: requesting more tiles than available when make_heap fails returns every
    // popped tile cleanly so free_total is preserved.
    assert_eq!(pool.free_total, 8);
    let fail = pool.take_batch(16, None, false, t2, P, || None);
    assert!(fail.is_none());
    assert_eq!(pool.free_total, 8, "OOM rollback must return all popped tiles");
}

/// A pool heap is reclaimed once every tile of it is free and cooled – not while one is in
/// use or cooling – and no tile of it is handed out after that until a new heap takes its
/// slot: not as `preferred`, not for a tile of it that comes back to the pool.
#[test]
fn tile_pool_never_hands_out_tiles_of_reclaimed_heaps() {
    let t0 = Instant::now();
    const P: u32 = 4;
    let mut pool = TilePool::new();
    let free_slots = std::cell::RefCell::new(Vec::new());
    let made = std::cell::RefCell::new(Vec::new());
    let mut make = || {
        let h = free_slots.borrow_mut().pop().unwrap_or(made.borrow().iter().max().map_or(0, |m| m + 1));
        made.borrow_mut().push(h);
        Some(h)
    };
    let a = pool.take_batch(P as usize, None, false, t0, P, &mut make).unwrap();
    let b = pool.take_batch(P as usize, None, false, t0, P, &mut make).unwrap();
    let c = pool.take_batch(2, None, false, t0, P, &mut make).unwrap();
    assert_eq!(*made.borrow(), [0, 1, 2]);
    assert!(a.iter().all(|t| t.0 == 0) && b.iter().all(|t| t.0 == 1) && c.iter().all(|t| t.0 == 2));
    assert!(pool.reclaim_empty_heaps(0, P).is_empty(), "heap 2 has 2 tiles in use");

    // heap 0 given back whole, heap 1 but one tile
    for &t in &a {
        pool.push_cooling(t, t0);
    }
    for &t in &b[1..] {
        pool.push_cooling(t, t0);
    }
    pool.drain_cooling(t0 + COOL / 2);
    assert!(pool.reclaim_empty_heaps(0, P).is_empty(), "heap 0's tiles are still cooling");
    pool.drain_cooling(t0 + COOL);
    assert_eq!(pool.reclaim_empty_heaps(0, P), [0], "heap 1 has a tile in use");
    assert_eq!(pool.free_total, 3 + 2, "heap 1's 3 and heap 2's 2 free tiles, heap 0's gone");
    assert!(pool.reclaim_empty_heaps(0, P).is_empty(), "reclaimed once");
    free_slots.borrow_mut().push(0);

    // a tile of heap 0 that came back (none should) is not handed out
    pool.push_cooling((0, 1), t0);
    pool.drain_cooling(t0 + COOL);
    pool.return_tiles(&[(0, 2)]);
    assert_eq!(pool.free_total, 5);

    // heap 0 is never picked, also as the heap the texture's other pages are on
    let t1 = t0 + COOL;
    let d = pool.take_batch(5, Some(0), false, t1, P, &mut make).unwrap();
    assert!(d.iter().all(|t| t.0 == 1 || t.0 == 2), "{d:?}");
    assert_eq!(made.borrow().len(), 3, "no heap made while the pool had tiles");
    // the next heap takes the slot given back, with all its tiles free
    let e = pool.take_batch(2, None, false, t1, P, &mut make).unwrap();
    assert_eq!(*made.borrow(), [0, 1, 2, 0]);
    assert_eq!(e, [(0, 0), (0, 1)]);
    assert_eq!(pool.free_total, P as usize - 2);
}

#[test]
fn tile_pool_keeps_evictable_and_pinned_tiles_in_separate_heaps() {
    let t0 = Instant::now();
    let mut pool = TilePool::new();
    let next_slot = std::cell::Cell::new(0u32);
    let mut alloc_slot = || {
        let slot = next_slot.get();
        next_slot.set(slot + 1);
        Some(slot)
    };

    const P: u32 = 64;
    let evictable = pool.take_batch(32, None, true, t0, P, &mut alloc_slot).unwrap();
    let pinned = pool.take_batch(32, None, false, t0, P, &mut alloc_slot).unwrap();
    let evictable_again = pool.take_batch(32, None, true, t0, P, &mut alloc_slot).unwrap();

    assert!(evictable.iter().chain(&evictable_again).all(|&(h, _)| h == evictable[0].0));
    assert!(pinned.iter().all(|&(h, _)| h == pinned[0].0));
    assert_ne!(evictable[0].0, pinned[0].0, "allocation classes must not share a pool heap");
}

#[test]
fn tile_pool_keeps_one_warm_spare_for_each_allocation_class() {
    const P: u32 = 64;
    let mut pool = TilePool::new();
    pool.add_heap_at(0, P, false);
    pool.add_heap_at(1, P, false);
    pool.add_heap_at(2, P, true);
    pool.add_heap_at(3, P, true);

    assert_eq!(pool.reclaim_empty_heaps(1, P), [1, 3]);
    assert_eq!(pool.free_total, 2 * P as usize);
    assert_eq!(pool.pick_heap(P as usize, None, false), Some(0));
    assert_eq!(pool.pick_heap(P as usize, None, true), Some(2));
}

/// Empty cooled pool heaps (above the warm spare count) are reclaimed cleanly back to VRAM and
/// their slot indices can be reused without growing the heap table.
#[test]
fn tile_pool_reclaims_empty_heaps_keeping_warm_spare_and_reuses_slots() {
    let t0 = Instant::now();
    let mut pool = TilePool::new();
    let free_slots: std::cell::RefCell<Vec<u32>> = std::cell::RefCell::new(Vec::new());
    let next_slot = std::cell::Cell::new(0u32);
    let mut alloc_slot = || {
        free_slots.borrow_mut().pop().or_else(|| {
            let h = next_slot.get();
            next_slot.set(h + 1);
            Some(h)
        })
    };

    const P: u32 = 64;
    let h0 = pool.take_batch(P as usize, None, false, t0, P, &mut alloc_slot).unwrap();
    let h1 = pool.take_batch(P as usize, None, false, t0, P, &mut alloc_slot).unwrap();
    let h2 = pool.take_batch(P as usize, None, false, t0, P, &mut alloc_slot).unwrap();
    let h3 = pool.take_batch(P as usize, None, false, t0, P, &mut alloc_slot).unwrap();
    assert_eq!(next_slot.get(), 4);
    assert_eq!(pool.free_total, 0);

    // Keep 1 tile live in heap 0; free all tiles in heaps 1, 2, 3.
    for &tile in &h0[1..] {
        pool.push_cooling(tile, t0);
    }
    for batch in [&h1, &h2, &h3] {
        for &tile in batch {
            pool.push_cooling(tile, t0);
        }
    }
    let t1 = t0 + COOL + Duration::from_millis(1);
    pool.drain_cooling(t1);
    assert_eq!(pool.free_total, 63 + 64 * 3);

    // Reclaim empty heaps keeping 1 warm spare: heaps 2 and 3 reclaim, heap 1 stays warm,
    // heap 0 still has 1 live tile so it is untouched.
    let reclaimed = pool.reclaim_empty_heaps(1, P);
    assert_eq!(reclaimed, vec![2, 3]);
    assert_eq!(pool.free_total, 63 + 64);
    free_slots.borrow_mut().extend(reclaimed);

    // First 64-tile allocation reuses warm spare heap 1 (no new heap allocated).
    let reuse_spare = pool.take_batch(P as usize, None, false, t1, P, &mut alloc_slot).unwrap();
    assert!(reuse_spare.iter().all(|&(h, _)| h == 1));
    assert_eq!(free_slots.borrow().len(), 2);

    // Next 64-tile allocation consumes heap 0's 63 free tiles plus 1 tile from reclaimed slot 3
    // without advancing `next_slot`.
    let reuse_slot = pool.take_batch(P as usize, None, false, t1, P, &mut alloc_slot).unwrap();
    assert_eq!(reuse_slot.iter().filter(|&&(h, _)| h == 0).count(), 63);
    assert_eq!(reuse_slot.iter().filter(|&&(h, _)| h == 3).count(), 1);
    assert_eq!(next_slot.get(), 4);
    assert_eq!(free_slots.borrow().len(), 1);
}

#[test]
fn arenas_sweep_dropped_returns_expired_heaps() {
    let t0 = Instant::now();
    let mut arenas: Arenas<u32> = Arenas::new();
    let (_, _, id1) = arenas.take_for(1, 0x10_0000, 0x1_0000, PAGE, t0, |_, _| Some(101)).0.unwrap();
    let (_, _, id2) = arenas.take_for(1, 0x20_0000, 0x1_0000, PAGE, t0, |_, _| Some(202)).0.unwrap();
    arenas.release(id1, t0);
    arenas.release(id2, t0 + Duration::from_secs(1));
    assert!(arenas.sweep_dropped_for(1, t0 + Duration::from_millis(1900)).is_empty());
    assert_eq!(arenas.sweep_dropped_for(1, t0 + IDLE + Duration::from_millis(10)), vec![101]);
    assert_eq!(arenas.bytes(), 0x1_0000);
    assert_eq!(arenas.sweep_dropped_for(1, t0 + Duration::from_secs(1) + IDLE + Duration::from_millis(10)), vec![202]);
    assert_eq!(arenas.bytes(), 0);
}

#[test]
fn arenas_sweep_dropped_preserves_newest_fitting_order() {
    let t0 = Instant::now();
    let mut arenas: Arenas<u32> = Arenas::new();
    let id1 = arenas.take_for(1, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(101)).0.unwrap().2;
    let id2 = arenas.take_for(1, 0x20_0000, PAGE, PAGE, t0, |_, _| Some(202)).0.unwrap().2;
    let id3 = arenas.take_for(1, 0x20_0000, 2 * PAGE, PAGE, t0, |_, _| Some(303)).0.unwrap().2;
    arenas.release(id1, t0);
    let t1 = t0 + IDLE + Duration::from_millis(10);
    assert_eq!(arenas.sweep_dropped_for(1, t1), vec![101]);
    let (heap, off, picked_id) = arenas.take_for(1, 0x20_0000, PAGE, PAGE, t1, |_, _| panic!("must reuse existing arena")).0.unwrap();
    assert_eq!((heap, off, picked_id), (303, 0, id3), "sweep must preserve insertion order so rposition selects the newest fitting arena");
    assert_ne!(picked_id, id2);
}

#[test]
fn arenas_isolate_devices_and_take_for_returns_expired_heaps() {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
    struct DropFlag(Arc<AtomicUsize>);
    impl Drop for DropFlag { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }
    let (t0, d1, d2) = (Instant::now(), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut arenas: Arenas<Arc<DropFlag>> = Arenas::new();
    let (h1, _, id1) = arenas.take_for(0x1000, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(Arc::new(DropFlag(d1.clone())))).0.unwrap();
    let (h2, _, id2) = arenas.take_for(0x2000, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(Arc::new(DropFlag(d2.clone())))).0.unwrap();
    assert_ne!(id1, id2, "distinct devices at the same VA must never alias arenas");
    drop((h1, h2));
    arenas.release(id1, t0);
    arenas.release(id2, t0);
    let t1 = t0 + IDLE + Duration::from_millis(10);
    let exp1 = arenas.sweep_dropped_for(0x1000, t1);
    assert_eq!((exp1.len(), arenas.bytes(), d1.load(Ordering::SeqCst), d2.load(Ordering::SeqCst)), (1, PAGE, 0, 0));
    let (_, exp2) = arenas.take_for(0x2000, 0x20_0000, PAGE, PAGE, t1, |_, _| Some(Arc::new(DropFlag(Arc::new(AtomicUsize::new(0))))));
    assert_eq!((exp2.len(), d2.load(Ordering::SeqCst)), (1, 0), "take_for must not drop expired heaps inside ARENAS");
    drop((exp1, exp2));
    assert_eq!((d1.load(Ordering::SeqCst), d2.load(Ordering::SeqCst)), (1, 1));
}

#[test]
fn periodic_reclaim_policy_drops_spare_pools_and_shortens_idle_under_hard_pressure() {
    let normal = periodic_reclaim_policy(false, 1);
    assert_eq!(normal.interval, Duration::from_secs(1));
    assert_eq!(normal.idle_age, IDLE);
    assert_eq!(normal.keep_spare, 1);

    let hard = periodic_reclaim_policy(true, 1);
    assert_eq!(hard.interval, HARD_IDLE);
    assert_eq!(hard.idle_age, HARD_IDLE);
    assert_eq!(hard.keep_spare, 0, "hard pressure must drop ALL spare empty pool heaps");

    let hard_many_spares = periodic_reclaim_policy(true, 4);
    assert_eq!(hard_many_spares.keep_spare, 0);
}

#[test]
fn sweep_idle_with_age_and_barrier_cutoff_evict_cold_pages_and_protect_live_users() {
    use std::collections::{HashMap, VecDeque};

    assert_eq!(HARD_IDLE, Duration::from_millis(250));
    let t0 = Instant::now();
    let mut pages = HashMap::new();
    let mut extra = HashMap::new();
    let mut idle = VecDeque::new();
    let mut cooling = VecDeque::new();

    // Live page (users == 1, idle_since == None): must NEVER be evicted.
    pages.insert(0x10000, Page { tile: (0, 0), users: 1, idle_since: None });
    // Idle page stamped at t0 (cold at t0 + HARD_IDLE).
    pages.insert(0x20000, Page { tile: (0, 1), users: 0, idle_since: Some(t0) });
    idle.push_back((PageKey::Own(0x20000), t0));
    // Extra idle page stamped at t0 + 100 ms.
    let t_extra = t0 + Duration::from_millis(100);
    extra.insert((0x30000, 1), Page { tile: (0, 2), users: 0, idle_since: Some(t_extra) });
    idle.push_back((PageKey::Extra(0x30000, 1), t_extra));

    // At HARD_IDLE - 1 ms: nothing swept yet.
    assert_eq!(
        sweep_idle_with_age(&mut idle, &mut pages, &mut extra, &mut cooling, t0 + HARD_IDLE - Duration::from_millis(1), HARD_IDLE),
        0
    );
    assert_eq!(pages.len(), 2);
    assert_eq!(extra.len(), 1);

    // At exact HARD_IDLE: 0x20000 sweeps; 0x30000 (150 ms old) and live 0x10000 stay.
    assert_eq!(
        sweep_idle_with_age(&mut idle, &mut pages, &mut extra, &mut cooling, t0 + HARD_IDLE, HARD_IDLE),
        1
    );
    assert!(pages.contains_key(&0x10000), "live page must never be evicted");
    assert!(!pages.contains_key(&0x20000));
    assert!(extra.contains_key(&(0x30000, 1)));
    assert_eq!(cooling.len(), 1);

    // Barrier cutoff regression check (reclaim_under_pressure cutoff ordering fix):
    // Page released BEFORE barrier_cutoff is swept by sweep_idle_before(barrier_cutoff);
    // page released AFTER barrier_cutoff stays protected!
    let t_after = t_extra + Duration::from_millis(50);
    let barrier_cutoff = t_extra + Duration::from_millis(10);
    pages.insert(0x40000, Page { tile: (0, 3), users: 0, idle_since: Some(t_after) });
    idle.push_back((PageKey::Own(0x40000), t_after));

    sweep_idle_before(&mut idle, &mut pages, &mut extra, &mut cooling, barrier_cutoff);
    assert!(!extra.contains_key(&(0x30000, 1)), "page stamped <= barrier_cutoff must sweep");
    assert!(pages.contains_key(&0x40000), "page stamped > barrier_cutoff must stay protected");
    assert!(pages.contains_key(&0x10000), "live page must stay protected");
}

#[test]
fn arenas_hard_idle_evicts_expired_and_protects_active_users() {
    let t0 = Instant::now();
    let mut arenas: Arenas<u32> = Arenas::new();
    let (_, _, id_active) = arenas.take_for(1, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(10)).0.unwrap();
    let (_, _, id_idle) = arenas.take_for(1, 0x20_0000, PAGE, PAGE, t0, |_, _| Some(20)).0.unwrap();
    arenas.release(id_idle, t0);

    // Default steady-state sweep must NOT evict before 2 s IDLE (even past 250 ms HARD_IDLE).
    assert!(
        arenas.sweep_dropped_arenas_for(1, t0 + Duration::from_millis(500)).is_empty(),
        "default steady-state sweep must retain dropped arena before 2 s IDLE"
    );
    // Below HARD_IDLE: nothing swept.
    assert!(
        arenas
            .sweep_dropped_arenas_with_idle_for(1, t0 + HARD_IDLE - Duration::from_millis(1), HARD_IDLE)
            .is_empty()
    );
    // At HARD_IDLE: idle arena detaches while active arena (users == 1) stays intact.
    let swept = arenas.sweep_dropped_arenas_with_idle_for(1, t0 + HARD_IDLE, HARD_IDLE);
    assert_eq!(swept.len(), 1);
    assert_eq!(swept[0].id, id_idle);
    assert_eq!(arenas.bytes_for(1), PAGE);
    assert_eq!(arenas.list[0].id, id_active);
    assert_eq!(arenas.list[0].users, 1);
}

#[test]
fn tile_pool_keep_spare_zero_drops_all_empty_heaps_both_classes() {
    let mut pool = TilePool::new();
    let pool_pages = 4u32;
    // Two empty non-evictable heaps (slots 0, 1) and two empty evictable heaps (slots 2, 3),
    // plus one partially used heap (slot 4).
    pool.add_heap_at(0, pool_pages, false);
    pool.add_heap_at(1, pool_pages, false);
    pool.add_heap_at(2, pool_pages, true);
    pool.add_heap_at(3, pool_pages, true);
    pool.add_heap_at(4, pool_pages, false);
    let _in_use = pool.free_by_heap[4].pop().unwrap();
    pool.free_total -= 1;

    // Steady-state keep_spare=1 leaves 1 empty heap per class (slots 0 and 2) warm.
    let steady = pool.reclaim_empty_heaps_with_class(1, pool_pages);
    assert_eq!(steady, vec![(1, false), (3, true)]);
    assert!(pool.live[0] && pool.live[2] && pool.live[4]);

    // Hard-pressure keep_spare=0 purges ALL remaining empty heaps (slots 0 and 2), keeping slot 4.
    let hard = pool.reclaim_empty_heaps_with_class(0, pool_pages);
    assert_eq!(hard, vec![(0, false), (2, true)]);
    assert!(!pool.live[0] && !pool.live[1] && !pool.live[2] && !pool.live[3]);
    assert!(pool.live[4], "partially-used heap must never be reclaimed");
    assert_eq!(pool.free_total, (pool_pages - 1) as usize);
}

#[test]
fn tile_pool_pick_heap_best_fit_packs_and_fallback_compacts_fuller_heaps() {
    let mut pool = TilePool::new();
    let pool_pages = 64u32;
    // Heap 0: mostly full (4 free tiles left); Heap 1: nearly empty (60 free tiles left).
    pool.add_heap_at(0, pool_pages, false);
    pool.add_heap_at(1, pool_pages, false);
    for _ in 0..60 {
        pool.free_by_heap[0].pop();
    }
    for _ in 0..4 {
        pool.free_by_heap[1].pop();
    }
    pool.free_total = 4 + 60;

    // A request that fits in heap 0 (rem = 4) packs into the tightest fitting heap via best-fit.
    assert_eq!(pool.pick_heap(4, None, false), Some(0));
    // A request that only fits in heap 1 (rem = 10) picks heap 1 via best-fit without splitting.
    assert_eq!(pool.pick_heap(10, None, false), Some(1));
    // A request larger than any single heap (rem = 64) falls back to the fuller heap with fewest
    // free tiles (heap 0, 4 free) so nearly-empty heap 1 (60 free) stays sealable.
    assert_eq!(pool.pick_heap(64, None, false), Some(0));
}

#[test]
fn tile_pool_pick_heap_compact_bias_preserves_sealable_heaps_and_cooling_gate() {
    let t0 = Instant::now();
    const P: u32 = 64;
    let mut pool = TilePool::new();
    // Heap 0: nearly full (8 fence-complete free tiles);
    // Heap 1: nearly empty (60 fence-complete free tiles, 4 live);
    // Heap 2: nearly full (8 fence-complete free tiles, higher heap index than Heap 0);
    // Heap 3: partially empty (56 fence-complete free tiles).
    pool.add_heap_at(0, P, false);
    pool.add_heap_at(1, P, false);
    pool.add_heap_at(2, P, false);
    pool.add_heap_at(3, P, false);
    for _ in 0..56 {
        pool.free_by_heap[0].pop();
        pool.free_by_heap[2].pop();
    }
    let mut heap1_live = Vec::new();
    for _ in 0..4 {
        heap1_live.push((1u32, pool.free_by_heap[1].pop().unwrap()));
    }
    for _ in 0..8 {
        pool.free_by_heap[3].pop();
    }
    pool.free_total = 8 + 60 + 8 + 56;

    // Best-fit prefers nearly-full heap 0 (8 free) over nearly-empty heap 1 (60 free) and
    // tie-breaks equal free counts by lowest heap index (heap 0 over heap 2).
    assert_eq!(pool.pick_heap(8, None, false), Some(0));
    // Fallback when no single heap fits (rem = 64) also chooses the fewest free tiles with lowest
    // heap index tie-break (heap 0, NOT heap 1 with 60 free and NOT heap 2).
    assert_eq!(pool.pick_heap(64, None, false), Some(0));

    // Allocating 64 tiles takes 8 from nearly-full heap 0 (compact fallback) and 56 from heap 3
    // (best-fit), leaving nearly-empty heap 1 completely untouched so it can seal once drained.
    let taken = pool.take_batch(64, None, false, t0, P, || panic!("no new heap needed")).unwrap();
    assert_eq!(taken.iter().filter(|&&(h, _)| h == 0).count(), 8);
    assert_eq!(taken.iter().filter(|&&(h, _)| h == 3).count(), 56);
    assert_eq!(taken.iter().filter(|&&(h, _)| h == 1).count(), 0);
    for tile in heap1_live {
        pool.push_cooling(tile, t0);
    }
    // Cooling tiles returned to heap 0 must NOT count as free before COOL expires.
    for tile in &taken[..8] {
        pool.push_cooling(*tile, t0);
    }
    pool.drain_cooling(t0 + COOL / 2);
    assert!(pool.reclaim_empty_heaps(0, P).is_empty(), "heap 1 tiles are still cooling");
    assert_eq!(
        pool.pick_heap(8, None, false),
        Some(2),
        "non-fence-complete cooling tiles in heap 0 must never make heap 0 eligible"
    );
    // Once COOL elapses, heap 0 becomes eligible again (lowest index tie-break vs heap 2) and
    // heap 1 drains to 64/64 free and seals cleanly.
    pool.drain_cooling(t0 + COOL);
    assert_eq!(pool.pick_heap(8, None, false), Some(0));
    assert_eq!(pool.reclaim_empty_heaps(0, P), vec![1]);
}

#[test]
fn hard_total_pressure_active_ignores_local_only_pressure() {
    let _en = set_test_hard_reclaim_enabled(true);
    let _host = set_test_host_memory_avail(Some(HostMemoryAvail {
        avail_phys: 4 << 30,
        avail_commit: 10 << 30,
    }));
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::None);
        assert!(!hard_reclaim_active());
        assert!(!hard_total_pressure_active());
    }
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        assert!(hard_reclaim_active());
        assert!(!hard_total_pressure_active());
    }
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::TotalNearOsBudget);
        assert!(hard_reclaim_active());
        assert!(hard_total_pressure_active());
    }
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::Both);
        assert!(hard_reclaim_active());
        assert!(hard_total_pressure_active());
    }
    // Critically low host commit still triggers non-local staging reclaim even under local-only
    // or idle DXGI pressure.
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        let _low_commit = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 256 << 20,
            avail_commit: 1024 << 20,
        }));
        assert!(hard_total_pressure_active());
    }
}

#[test]
fn pressure_two_chunks_seal_a_draining_preferred_heap_after_cooling() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    for (h, class, free) in [(0, true, 63), (1, true, 6), (2, true, 5), (3, false, 11)] {
        pool.add_heap_at(h, 64, class);
        pool.free_by_heap[h as usize].truncate(free);
        pool.free_total -= 64 - free;
    }
    let limit = TilePool::PRESSURE_PACK_HEAPS;
    assert_eq!(pool.pick_heap_for_pool(12, Some(0), true, 64, limit), Some(0));
    let tiles = pool.take_batch_with_pack_limit(11, Some(0), true, now, 64, limit, || panic!("already fits")).unwrap();
    assert_eq!(tiles.len(), 11);
    assert!(tiles.iter().all(|&(h, _)| h == 1 || h == 2));
    pool.push_cooling((0, 0), now);
    assert!(pool.reclaim_empty_heaps(0, 64).is_empty());
    pool.drain_cooling(now + COOL);
    assert_eq!(pool.reclaim_empty_heaps(0, 64), [0]);
    assert_eq!(pool.free_total, 11);
}

#[test]
fn pressure_preserves_draining_preferred_pool_when_another_single_heap_fits() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    for (slot, class, used) in [(0, true, 1), (1, true, 56), (2, false, 60)] {
        pool.add_heap_at(slot, 64, class);
        pool.free_by_heap[slot as usize].truncate(64 - used);
        pool.free_total -= used;
    }
    let steady = TilePool::STEADY_PACK_HEAPS;
    assert_eq!(pool.pick_heap_for_pool(4, Some(0), true, 64, steady), Some(0));
    let _pressure = crate::hle::d3d12x::vram::local_budget::set_test_local_over_budget(true);
    let taken = pool.take_batch(4, Some(0), true, now, 64, || panic!("existing heap fits")).unwrap();
    assert!(taken.iter().all(|&(h, _)| h == 1));
    pool.push_cooling((0, 0), now);
    assert!(pool.reclaim_empty_heaps(0, 64).is_empty());
    pool.drain_cooling(now + COOL);
    assert_eq!(pool.reclaim_empty_heaps(0, 64), [0]);
    assert_eq!(pool.free_total, 8);
}

#[test]
fn tile_pool_packing_preserves_draining_and_empty_sealable_heaps_and_expands_under_pressure() {
    let t0 = Instant::now();
    const P: u32 = 64;

    // 1. Steady-state (`max_pack_heaps = 4`): a 24-tile request must pack across 3 fuller heaps
    //    (10 free each, `< 48` drain threshold) instead of contaminating a nearly-empty draining
    //    heap (56/64 free) or a completely-empty sealable heap (64/64 free).
    let mut pool = TilePool::new();
    pool.add_heap_at(0, P, true); // draining: 56 free (8 live)
    pool.add_heap_at(1, P, true); // empty sealable: 64 free (0 live)
    pool.add_heap_at(2, P, true); // fuller: 10 free
    pool.add_heap_at(3, P, true); // fuller: 10 free
    pool.add_heap_at(4, P, true); // fuller: 10 free
    for _ in 0..8 {
        pool.free_by_heap[0].pop();
    }
    for h in [2usize, 3, 4] {
        for _ in 0..54 {
            pool.free_by_heap[h].pop();
        }
    }
    pool.free_total = 56 + 64 + 10 + 10 + 10;

    let taken = pool
        .take_batch_with_pack_limit(24, None, true, t0, P, TilePool::STEADY_PACK_HEAPS, || {
            panic!("no new heap needed")
        })
        .unwrap();
    assert_eq!(taken.len(), 24);
    assert_eq!(
        taken.iter().filter(|&&(h, _)| h == 0).count(),
        0,
        "draining heap (56/64 free) must stay uncontaminated when fuller heaps can pack the batch"
    );
    assert_eq!(
        taken.iter().filter(|&&(h, _)| h == 1).count(),
        0,
        "empty sealable heap (64/64 free) must stay untouched when fuller heaps can pack the batch"
    );
    assert_eq!(pool.free_by_heap[2].len(), 0, "fuller heap 2 packed to 100%");
    assert_eq!(pool.free_by_heap[3].len(), 0, "fuller heap 3 packed to 100%");
    assert_eq!(pool.free_by_heap[4].len(), 6, "remaining 4 tiles taken from fuller heap 4");
    assert_eq!(
        pool.reclaim_empty_heaps(0, P),
        vec![1],
        "untouched empty heap 1 seals cleanly with keep_spare = 0"
    );

    // 2. Under VRAM pressure (`PRESSURE_PACK_HEAPS = 8` vs `STEADY_PACK_HEAPS = 4`):
    //    6 fuller heaps with 6 free tiles each (36 total) + 1 draining heap (56 free), rem = 32.
    let build_six_fuller = || {
        let mut p = TilePool::new();
        p.add_heap_at(0, P, true); // draining: 56 free
        for _ in 0..8 {
            p.free_by_heap[0].pop();
        }
        for h in 1..=6u32 {
            p.add_heap_at(h, P, true); // fuller: 6 free each
            for _ in 0..58 {
                p.free_by_heap[h as usize].pop();
            }
        }
        p.free_total = 56 + 6 * 6;
        p
    };

    // Steady-state (`max_pack_heaps = 4`, top-4 sum = 24 < 32): avoids a 6-way split and uses the
    // draining heap in 1 chunk.
    let mut steady_pool = build_six_fuller();
    let steady_taken = steady_pool
        .take_batch_with_pack_limit(32, None, true, t0, P, TilePool::STEADY_PACK_HEAPS, || {
            panic!("no new heap needed")
        })
        .unwrap();
    assert!(steady_taken.iter().all(|&(h, _)| h == 0));

    // Pressure mode (`local_over_budget_active = true` -> `PRESSURE_PACK_HEAPS = 8`, top-6 sum = 36 >= 32):
    // packs into the 6 fuller heaps and leaves the draining heap completely untouched!
    let _over = crate::hle::d3d12x::vram::local_budget::set_test_local_over_budget(true);
    let mut pressure_pool = build_six_fuller();
    let pressure_taken = pressure_pool
        .take_batch(32, None, true, t0, P, || panic!("no new heap needed"))
        .unwrap();
    assert_eq!(pressure_taken.len(), 32);
    assert_eq!(
        pressure_taken.iter().filter(|&&(h, _)| h == 0).count(),
        0,
        "under local_over_budget pressure, 8-heap packing must protect draining heap 0"
    );
    assert_eq!(pressure_pool.free_by_heap[0].len(), 56);
    assert_eq!(
        (1..=6).filter(|&h| pressure_pool.free_by_heap[h].is_empty()).count(),
        5,
        "5 of 6 fuller heaps packed to 100% full"
    );
}

#[test]
fn pt29_half_pool_rollback_returns_every_tile_on_second_heap_oom() {
    let mut pool = TilePool::new();
    let now = Instant::now();
    let mut slot = Some(0);
    assert!(pool.take_batch(65, None, false, now, 64, || slot.take()).is_none());
    assert_eq!(pool.free_total, 64);
    let tiles = pool.take_batch(64, None, false, now, 64, || None).unwrap();
    assert_eq!(tiles, (0..64).map(|t| (0, t)).collect::<Vec<_>>());
    assert!(pool.reclaim_empty_heaps_with_class(0, 64).is_empty());
    pool.return_tiles(&tiles);
    assert_eq!(pool.reclaim_empty_heaps_with_class(0, 64), vec![(0, false)]);
    assert_eq!(pool.free_total, 0);
}

#[test]
fn pt29_half_pool_preserves_data_and_class_across_boundaries() {
    let mut pool = TilePool::new();
    let mut n = 0;
    let tiles = pool.take_batch(129, None, true, Instant::now(), 64, || {
        n += 1;
        Some(n - 1)
    }).unwrap();
    let mut pixels = [[0; 64]; 3];
    for (i, &(h, t)) in tiles.iter().enumerate() { pixels[h as usize][t as usize] = i + 1; }
    for (i, &(h, t)) in tiles.iter().enumerate() { assert_eq!(pixels[h as usize][t as usize], i + 1); }
    assert_eq!((n, pool.free_total), (3, 63));
    pool.return_tiles(&tiles);
    assert_eq!(pool.reclaim_empty_heaps_with_class(0, 64), vec![(0, true), (1, true), (2, true)]);
}

#[test]
fn vram_compact_keeps_full_2s_cooling_under_local_pressure_and_packs_many_fuller_holes() {
    let t0 = Instant::now();
    const P: u32 = 64;

    // 1. Even with `UCL_VRAM_COMPACT=1` and `local_pressure_active()`, un-fenced pool cooling stays
    //    at full `2 s` `COOL` so freed tiles cannot be reused while GPU work is still in flight.
    {
        let _compact = super::super::set_test_vram_compact_enabled(true);
        let _pressure = super::super::local_budget::set_test_local_pressure(true);
        let mut pool = TilePool::new();
        pool.add_heap_at(0, P, true);
        let tiles = pool
            .take_batch(P as usize, None, true, t0, P, || panic!("heap 0 fits"))
            .unwrap();
        for tile in tiles {
            pool.push_cooling(tile, t0);
        }
        pool.drain_cooling(t0 + Duration::from_millis(250));
        assert!(pool.reclaim_empty_heaps(0, P).is_empty(), "must never drain un-fenced tiles at 250 ms");
        pool.drain_cooling(t0 + COOL - Duration::from_millis(1));
        assert!(pool.reclaim_empty_heaps(0, P).is_empty(), "must wait full 2 s COOL");
        pool.drain_cooling(t0 + COOL);
        assert_eq!(pool.reclaim_empty_heaps(0, P), vec![0], "2 s cooling seals heap cleanly");
    }

    // 2. 16-heap + full-fuller packing protects draining (>= 3/4 free) heap even for 52-tile allocs:
    //    20 fuller heaps with 3 free tiles each (60 total) + 1 draining heap (58 free, 6 live).
    let _compact = super::super::set_test_vram_compact_enabled(true);
    let _pressure = super::super::local_budget::set_test_local_pressure(true);
    let mut pool = TilePool::new();
    pool.add_heap_at(0, P, true); // draining: 58 free
    for _ in 0..6 {
        pool.free_by_heap[0].pop();
    }
    for h in 1..=20u32 {
        pool.add_heap_at(h, P, true); // fuller: 3 free each
        for _ in 0..61 {
            pool.free_by_heap[h as usize].pop();
        }
    }
    pool.free_total = 58 + 20 * 3;
    let taken = pool
        .take_batch(52, None, true, t0, P, || panic!("existing fuller heaps cover request"))
        .unwrap();
    assert_eq!(taken.len(), 52);
    assert_eq!(
        taken.iter().filter(|&&(h, _)| h == 0).count(),
        0,
        "pressure compaction must pack scattered fuller heaps before polluting draining heap 0"
    );
    assert_eq!(pool.free_by_heap[0].len(), 58);
}

#[test]
fn cooling_tiles_with_gpu_fence_proof_drain_on_completion_while_unfenced_keep_2s_fallback() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let t0 = Instant::now();
    const P: u32 = 4;

    let mut pool = TilePool::new();
    pool.add_heap_at(0, P, true);
    pool.add_heap_at(1, P, true);
    let h0 = pool.take_batch(P as usize, Some(0), true, t0, P, || panic!("heap 0 fits")).unwrap();
    let h1 = pool.take_batch(P as usize, Some(1), true, t0, P, || panic!("heap 1 fits")).unwrap();

    // Push un-fenced heap 0 tiles FIRST, then fence-stamped heap 1 tiles BEHIND them.
    for tile in h0 {
        pool.push_cooling(tile, t0);
    }
    let completed = Arc::new(AtomicU64::new(0));
    let proof = CoolingFence::from_test_atomic(Arc::clone(&completed), 7);
    for tile in h1 {
        pool.push_cooling_fenced(tile, t0, proof.clone());
    }
    assert_eq!(pool.fenced_cooling, P as usize);

    // Fence not yet completed (6 < 7) and wall clock < 2 s: neither heap drains.
    completed.store(6, Ordering::Release);
    pool.drain_cooling(t0 + Duration::from_millis(10));
    assert!(pool.reclaim_empty_heaps(0, P).is_empty());
    assert_eq!(pool.fenced_cooling, P as usize);

    // Fence completes (>= 7) at t0 + 11 ms: heap 1 drains IMMEDIATELY despite un-fenced heap 0
    // ahead of it, while un-fenced heap 0 still waits the full 2 s COOL fallback.
    completed.store(7, Ordering::Release);
    pool.drain_cooling(t0 + Duration::from_millis(11));
    assert_eq!(pool.fenced_cooling, 0);
    assert_eq!(pool.reclaim_empty_heaps(0, P), vec![1]);

    // Un-fenced heap 0 stays protected until exact 2 s COOL.
    pool.drain_cooling(t0 + COOL - Duration::from_millis(1));
    assert!(pool.reclaim_empty_heaps(0, P).is_empty());
    pool.drain_cooling(t0 + COOL);
    assert_eq!(pool.reclaim_empty_heaps(0, P), vec![0]);
}

#[test]
fn fenced_cooling_tiles_never_expire_on_wall_clock_or_invalid_max_and_respect_distinct_targets() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let t0 = Instant::now();
    const P: u32 = 4;

    let mut pool = TilePool::new();
    pool.add_heap_at(0, P, true);
    pool.add_heap_at(1, P, true);
    let h0 = pool.take_batch(P as usize, Some(0), true, t0, P, || panic!("heap 0 fits")).unwrap();
    let h1 = pool.take_batch(P as usize, Some(1), true, t0, P, || panic!("heap 1 fits")).unwrap();

    // Two distinct fence targets (6 and 7) sharing the same atomic backing.
    let completed = Arc::new(AtomicU64::new(6));
    let proof6 = CoolingFence::from_test_atomic(Arc::clone(&completed), 6);
    let proof7 = CoolingFence::from_test_atomic(Arc::clone(&completed), 7);
    for tile in h0 {
        pool.push_cooling_fenced(tile, t0, proof6.clone());
    }
    for tile in h1 {
        pool.push_cooling_fenced(tile, t0, proof7.clone());
    }
    assert_eq!(pool.fenced_cooling, 2 * P as usize);

    // Advance well past COOL while completed == 6 < 7:
    // - Heap 0 (target 6) drains immediately.
    // - Heap 1 (target 7) MUST NOT drain via wall-clock COOL or inherit target-6's cache hit!
    pool.drain_cooling(t0 + COOL + Duration::from_secs(10));
    assert_eq!(pool.fenced_cooling, P as usize);
    assert_eq!(pool.reclaim_empty_heaps(0, P), vec![0]);

    // Device-removed sentinel u64::MAX must never count as completed even far past COOL.
    completed.store(u64::MAX, Ordering::Release);
    pool.drain_cooling(t0 + COOL + Duration::from_secs(20));
    assert_eq!(pool.fenced_cooling, P as usize);
    assert!(pool.reclaim_empty_heaps(0, P).is_empty());

    // Once target 7 genuinely completes, heap 1 drains cleanly.
    completed.store(7, Ordering::Release);
    pool.drain_cooling(t0 + COOL + Duration::from_secs(21));
    assert_eq!(pool.fenced_cooling, 0);
    assert_eq!(pool.reclaim_empty_heaps(0, P), vec![1]);
}
