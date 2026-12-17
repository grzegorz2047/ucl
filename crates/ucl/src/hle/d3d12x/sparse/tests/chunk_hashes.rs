use super::*;

#[test]
fn aligned_tile_addresses_spread_across_hash_buckets() {
    use std::hash::BuildHasher;

    let hasher = BuildHasherDefault::<FxHasher>::default();
    let mut used = [false; 256];
    for tile in 0..used.len() {
        let address = (1usize << 32) + tile * TILE;
        let bucket = hasher.hash_one(address) as usize & (used.len() - 1);
        used[bucket] = true;
    }
    let occupied = used.iter().filter(|&&bucket| bucket).count();
    assert!(occupied >= used.len() / 2, "256 aligned addresses used {occupied} buckets");
}

/// Only the 64-byte chunks the CPU changed are sent again – the rest of the page may hold
/// what the GPU wrote.
#[test]
fn only_changed_chunks_are_sent() {
    let mut page = vec![0u8; PAGE];
    let mut sent = ZERO_HASHES;
    assert!(changed_chunks(&page, &mut sent).is_empty(), "a zero page is what the GPU has");
    page[10] = 1;
    page[200] = 2;
    page[255] = 3;
    page[4000] = 4;
    assert_eq!(changed_chunks(&page, &mut sent), vec![(0, 64), (192, 64), (3968, 64)]);
    assert!(changed_chunks(&page, &mut sent).is_empty(), "nothing changed since");
    page[256] = 5; // next to the chunk at 192: one run
    page[200] = 9;
    assert_eq!(changed_chunks(&page, &mut sent), vec![(192, 128)]);
}

#[test]
fn clean_chunks_take_gpu_copy_back_bytes() {
    let mut page = vec![0x11u8; PAGE];
    let mut sent = Box::new(ZERO_HASHES);
    changed_chunks(&page, &mut sent);
    let mut slot = Some(sent);
    let gpu = vec![0x22u8; 2 * CHUNK];

    land_page(&mut slot, &mut page, CHUNK, &gpu, false);

    assert!(page[..CHUNK].iter().all(|&byte| byte == 0x11));
    assert!(page[CHUNK..3 * CHUNK].iter().all(|&byte| byte == 0x22));
    assert!(changed_chunks(&page, slot.as_deref_mut().unwrap()).is_empty(), "landed bytes were left dirty");
}

#[test]
fn dirty_chunks_survive_gpu_copy_back_and_upload_next() {
    let mut page = vec![0x11u8; PAGE];
    let mut sent = Box::new(ZERO_HASHES);
    changed_chunks(&page, &mut sent);
    let old_dirty_hash = sent[1];
    let mut slot = Some(sent);
    page[CHUNK..2 * CHUNK].fill(0x33);
    let gpu = vec![0x22u8; 2 * CHUNK];

    land_page(&mut slot, &mut page, CHUNK, &gpu, false);

    assert!(page[CHUNK..2 * CHUNK].iter().all(|&byte| byte == 0x33), "copy-back overwrote newer CPU bytes");
    assert_eq!(slot.as_ref().unwrap()[1], old_dirty_hash, "dirty chunk lost its last-sent hash");
    assert!(page[2 * CHUNK..3 * CHUNK].iter().all(|&byte| byte == 0x22), "clean neighbour did not land");
    assert_eq!(changed_chunks(&page, slot.as_deref_mut().unwrap()), vec![(CHUNK, CHUNK)]);
}

/// A wait's cells and the write after it share a chunk (#3093, the test title's Wait32 / Wait64
/// at +0x300 / +0x308 and Write32 at +0x310): the CPU wrote the cells, so the chunk changed,
/// and the GPU's own write still lands; the chunk keeps its old hash and uploads next.
#[test]
fn gpu_written_bytes_land_in_a_chunk_the_cpu_changed() {
    let mut page = vec![0u8; PAGE];
    let mut sent = Box::new(ZERO_HASHES);
    changed_chunks(&page, &mut sent);
    let old_hash = sent[0x300 / CHUNK];
    let mut slot = Some(sent);
    page[0x300..0x304].copy_from_slice(&0xDEAD_00AAu32.to_le_bytes());
    page[0x308..0x310].copy_from_slice(&0x0000_0003_0000_0000u64.to_le_bytes());

    land_page(&mut slot, &mut page, 0x310, &0x55AA_55AAu32.to_le_bytes(), true);

    assert_eq!(page[0x310..0x314], 0x55AA_55AAu32.to_le_bytes(), "the GPU's write was dropped");
    assert_eq!(page[0x300..0x304], 0xDEAD_00AAu32.to_le_bytes(), "the CPU's cells were overwritten");
    assert_eq!(page[0x308..0x310], 0x0000_0003_0000_0000u64.to_le_bytes());
    assert_eq!(slot.as_ref().unwrap()[0x300 / CHUNK], old_hash, "the changed chunk lost its last-sent hash");
    assert_eq!(changed_chunks(&page, slot.as_deref_mut().unwrap()), vec![(0x300, CHUNK)]);
}

/// `scan_page` leaves published hashes unchanged, skips allocation for zero pages, and
/// coalesces adjacent dirty chunks.
#[test]
fn scan_page_plans_without_publishing_and_coalesces() {
    let mut page = vec![0u8; PAGE];
    let slot: Option<Box<[u64; CHUNKS]>> = None;
    let mut out = Vec::new();
    scan_page(&page, 0x1_0000, &slot, &mut out);
    assert!(slot.is_none(), "all-zero page must not allocate hash box");
    assert!(out.is_empty());

    page[PAGE - 64] = 0xAA;
    scan_page(&page, 0x1_0000, &slot, &mut out);
    assert!(slot.is_none(), "planning must not publish a last-sent hash");
    assert_eq!(out, vec![(0x1_0FC0, 64)]);

    // Adjacent chunk at the start of the next page coalesces into a single run.
    let mut next = vec![0u8; PAGE];
    next[0] = 0xBB;
    let next_slot: Option<Box<[u64; CHUNKS]>> = None;
    scan_page(&next, 0x1_1000, &next_slot, &mut out);
    assert_eq!(out, vec![(0x1_0FC0, 128)]);
}

#[test]
fn hash_plan_is_published_only_when_applied() {
    let base = 0x2_0000;
    let mut mapped = FxHashMap::default();
    mapped.insert(base, TileEntry::with_holes((0, 0), 0));
    let mut prefix = Vec::new();
    append_hash_updates(base + CHUNK, &[1; CHUNK], &mut prefix);
    let mut suffix = Vec::new();
    append_hash_updates(base + PAGE + 2 * CHUNK, &[2; CHUNK], &mut suffix);
    assert!(mapped[&base].sent[0].is_none());
    assert!(mapped[&base].sent[1].is_none());
    publish_hash_updates(&mut mapped, &prefix);
    assert_eq!(mapped[&base].sent[0].as_ref().unwrap()[1], chunk_hash(&[1; CHUNK]));
    assert!(mapped[&base].sent[1].is_none(), "an unacknowledged suffix was published");
    publish_hash_updates(&mut mapped, &suffix);
    assert_eq!(mapped[&base].sent[1].as_ref().unwrap()[2], chunk_hash(&[2; CHUNK]));
}

#[test]
fn cpu_write_after_planning_is_dirty_after_receipt_publication() {
    let base = 0x3_0000;
    let mut mapped = FxHashMap::default();
    mapped.insert(base, TileEntry::with_holes((0, 0), 0));
    let mut page = vec![0u8; PAGE];
    page[0] = 1;
    let staged = page[..CHUNK].to_vec();
    let mut planned = Vec::new();
    append_hash_updates(base, &staged, &mut planned);
    page[0] = 2;
    publish_hash_updates(&mut mapped, &planned);

    let mut runs = Vec::new();
    scan_page(&page, base, &mapped[&base].sent[0], &mut runs);
    assert_eq!(runs, [(base, CHUNK)]);
}

#[test]
fn batch_hash_plan_is_bounded_by_staging() {
    assert_eq!(MAX_BATCH_HASH_UPDATES, STAGING / CHUNK);
    assert_eq!(MAX_BATCH_HASH_UPDATES * std::mem::size_of::<HashUpdate>(), STAGING / 4);
    assert!(!batch_hash_plan_would_overflow(MAX_BATCH_HASH_UPDATES - 1, CHUNK));
    assert!(batch_hash_plan_would_overflow(MAX_BATCH_HASH_UPDATES, CHUNK));
    assert!(batch_hash_plan_would_overflow(MAX_BATCH_HASH_UPDATES / 2 + 1, STAGING / 2));
}

#[test]
fn prepared_dirty_batch_keeps_exact_hash_plan_and_rollback_point() {
    let mut batch = PreparedDirtyBatch::new(3, 0x12_3400);
    let bytes = [0xA5; 2 * CHUNK];
    batch.append_hashes(0x20_0000, &bytes);
    assert_eq!(batch.slot, 3);
    assert_eq!(batch.ring_start, 0x12_3400);
    assert_eq!(batch.updates.len(), 2);
    assert_eq!(batch.updates[0], HashUpdate { at: 0x20_0000, hash: chunk_hash(&bytes[..CHUNK]) });
    assert_eq!(batch.updates[1], HashUpdate { at: 0x20_0000 + CHUNK, hash: chunk_hash(&bytes[CHUNK..]) });
    assert!(!batch.hash_plan_would_overflow(CHUNK));

    let storage = batch.updates.as_ptr();
    let capacity = batch.updates.capacity();
    for index in 0..3 {
        batch.clear_after_submit();
        batch = batch.reopen(4 + index, 0x20_0000 + index as u64 * PAGE as u64);
        batch.append_hashes(0x30_0000, &bytes);
        assert_eq!(batch.updates.as_ptr(), storage, "batch {index} replaced its hash-plan allocation");
        assert_eq!(batch.updates.capacity(), capacity);
    }
}

#[test]
fn prepared_dirty_copy_splits_at_windows_and_ring_wrap() {
    let window = 4 * PAGE;
    let base = 0x10_0000;
    let first = prepare_dirty_copy(base + window - CHUNK, 2 * CHUNK, base, window, 0, 8 * PAGE);
    assert_eq!(first, PreparedDirtyCopy {
        ring_start: 0,
        staging_offset: 0,
        window_offset: window - CHUNK,
        bytes: CHUNK,
    });
    let second = prepare_dirty_copy(base + window, CHUNK, base + window, window, CHUNK as u64, 8 * PAGE);
    assert_eq!(second.window_offset, 0);
    assert_eq!(second.bytes, CHUNK);

    let cap = 8 * PAGE;
    let wrapped = prepare_dirty_copy(base, PAGE, base, window, (cap - 512) as u64, cap);
    assert_eq!(wrapped.ring_start, cap as u64);
    assert_eq!(wrapped.staging_offset, 0);
    assert_eq!(wrapped.bytes, PAGE);
}

/// Ring-buffer planner keeps every chunk contiguous, 64-byte aligned, <= cap/2, and splits
/// cleanly across the end of the ring buffer without wrapping mid-copy.
#[test]
fn ring_planner_handles_wrap_and_large_chunks() {
    let cap = 64 << 20;
    // Normal aligned chunk
    let (a, n) = plan_ring_chunk(0, 4096, cap);
    assert_eq!((a, n), (0, 4096));
    // Unaligned cursor aligns up to 64
    let (a, n) = plan_ring_chunk(17, 256, cap);
    assert_eq!((a, n), (64, 256));
    // Oversized chunk capped at cap / 2
    let (a, n) = plan_ring_chunk(0, cap * 2, cap);
    assert_eq!((a, n), (0, cap / 2));
    // Near end of ring with >= 4 KiB left: shrinks to fill tail
    let near = (cap - 8192) as u64;
    let (a, n) = plan_ring_chunk(near, 16384, cap);
    assert_eq!((a, n), (near, 8192));
    assert_eq!((a as usize % cap) + n, cap);
    // Tiny tail (< 4 KiB): wraps cleanly to 0 of next cycle
    let tiny = (cap - 512) as u64;
    let (a, n) = plan_ring_chunk(tiny, 4096, cap);
    assert_eq!((a, n), (cap as u64, 4096));
    assert_eq!(a as usize % cap, 0);
}

#[test]
fn publish_hash_updates_grouped_matches_per_entry_across_interleaved_and_multi_tile() {
    fn reference_publish(mapped: &mut FxHashMap<usize, TileEntry>, updates: &[HashUpdate]) {
        for update in updates {
            let tile = update.at & !(TILE - 1);
            let Some(entry) = mapped.get_mut(&tile) else { continue };
            let page = update.at & !(PAGE - 1);
            let index = (page - tile) / PAGE;
            let chunk = (update.at - page) / CHUNK;
            if entry.holes & (1u16 << index) != 0 {
                continue;
            }
            if update.hash == ZERO_HASH && entry.sent[index].is_none() {
                continue;
            }
            entry.sent[index].get_or_insert_with(|| Box::new(ZERO_HASHES))[chunk] = update.hash;
        }
    }

    let (tile_a, tile_b, tile_c, tile_d) = (0x10_0000usize, 0x11_0000usize, 0x12_0000usize, 0x13_0000usize);
    let make_map = || {
        let mut m = FxHashMap::default();
        m.insert(tile_a, TileEntry::with_holes((0, 0), 0));
        // Page 1 of tile B is an uncommitted hole.
        m.insert(tile_b, TileEntry::with_holes((0, 1), 1u16 << 1));
        // Tile C intentionally unmapped.
        let mut d = TileEntry::with_holes((0, 2), 0);
        let mut pre = Box::new(ZERO_HASHES);
        pre[3] = 0xDEAD_BEEF_CAFE_0001;
        d.sent[0] = Some(pre);
        m.insert(tile_d, d);
        m
    };

    let updates = vec![
        // Contiguous run inside tile A page 0 (including ZERO_HASH on empty page 3 -> no alloc).
        HashUpdate { at: tile_a + 0 * CHUNK, hash: 0x1111 },
        HashUpdate { at: tile_a + 1 * CHUNK, hash: 0x2222 },
        HashUpdate { at: tile_a + 2 * CHUNK, hash: ZERO_HASH },
        HashUpdate { at: tile_a + 3 * PAGE + 4 * CHUNK, hash: ZERO_HASH },
        // Same tile, next page.
        HashUpdate { at: tile_a + PAGE + 7 * CHUNK, hash: 0x3333 },
        // Interleave to tile B: hole page 1 must be skipped; page 2 applied.
        HashUpdate { at: tile_b + PAGE + 0 * CHUNK, hash: 0x4444 },
        HashUpdate { at: tile_b + PAGE + 1 * CHUNK, hash: 0x5555 },
        HashUpdate { at: tile_b + 2 * PAGE + 5 * CHUNK, hash: 0x6666 },
        // Contiguous unmapped tile C skipped cleanly.
        HashUpdate { at: tile_c, hash: 0x7777 },
        HashUpdate { at: tile_c + CHUNK, hash: 0x8888 },
        // Revisit tile A and overwrite chunk 1.
        HashUpdate { at: tile_a + 1 * CHUNK, hash: 0x9999 },
        // Tile D: ZERO_HASH clears pre-allocated chunk 3, while ZERO_HASH on None page 1 skips alloc.
        HashUpdate { at: tile_d + 3 * CHUNK, hash: ZERO_HASH },
        HashUpdate { at: tile_d + PAGE + 2 * CHUNK, hash: ZERO_HASH },
    ];

    let mut actual = make_map();
    let mut expected = make_map();
    publish_hash_updates(&mut actual, &updates);
    reference_publish(&mut expected, &updates);

    assert_eq!(actual.len(), expected.len());
    for tile in [tile_a, tile_b, tile_d] {
        for p in 0..PAGES_PER_TILE {
            assert_eq!(
                actual[&tile].sent[p].as_deref(),
                expected[&tile].sent[p].as_deref(),
                "mismatch at tile {tile:#x} page {p}"
            );
        }
    }
    assert!(actual[&tile_a].sent[3].is_none(), "ZERO_HASH on empty slot must not allocate");
    assert!(actual[&tile_b].sent[1].is_none(), "hole page must never allocate or publish");
    assert!(actual[&tile_d].sent[1].is_none(), "ZERO_HASH on empty slot in tile D must not allocate");
    assert_eq!(actual[&tile_d].sent[0].as_ref().unwrap()[3], ZERO_HASH);
}

#[test]
fn partition_small_runs_resolves_once_and_reuses_scratch_across_windows_and_mirrors() {
    use std::cell::Cell;

    let w0 = 0x1_0000_0000usize;
    let w1 = 0x2_0000_0000usize;
    let windows = [(w0, crate::gpu::uma::WINDOW), (w1, 1 << 20)];
    let t0 = w0 + 0x10_0000;
    let t1 = t0 + TILE;
    let t2 = t1 + TILE;
    let cpu0 = 0x8_0000_0000usize;
    let cpu2 = 0x9_0000_0000usize; // discontiguous jump after t1

    let tile_lookups = Cell::new(0usize);
    let tile_cpu = |t: usize| {
        tile_lookups.set(tile_lookups.get() + 1);
        if t == t0 {
            cpu0
        } else if t == t1 {
            cpu0 + TILE
        } else if t == t2 {
            cpu2
        } else {
            t
        }
    };

    let runs = vec![
        // Three runs in the same mirrored tile t0 -> cached single tile_cpu lookup.
        (t0 + 0x000, CHUNK),
        (t0 + 0x100, 2 * CHUNK),
        (t0 + 0x400, CHUNK),
        // Crosses t0 -> t1 (contiguous mirror CPU backing) -> scatter-eligible.
        (t1 - CHUNK, 2 * CHUNK),
        // Crosses t1 -> t2 (discontiguous mirror CPU backing) -> falls back to single copy.
        (t2 - CHUNK, 2 * CHUNK),
        // Large run (>= SCATTER_RUN) -> single copy.
        (w0 + 0x40_0000, SCATTER_RUN),
        // Unaligned run -> single copy.
        (w0 + 0x50_0000 + 16, CHUNK),
        // Small run inside shrunk window 1 -> scatter-eligible with window=1.
        (w1 + 0x2000, 3 * CHUNK),
        // Run crossing end of shrunk window 1 -> single copy.
        (w1 + (1 << 20) - CHUNK, 2 * CHUNK),
    ];

    let mut small = Vec::new();
    let mut single = Vec::new();
    partition_small_runs_with(&runs, windows.len(), |i| windows[i], false, &tile_cpu, &mut small, &mut single);

    assert_eq!(
        small,
        vec![
            SmallRun { at: t0 + 0x000, len: CHUNK, window: 0, win_base: w0, cpu_src: cpu0 },
            SmallRun { at: t0 + 0x100, len: 2 * CHUNK, window: 0, win_base: w0, cpu_src: cpu0 + 0x100 },
            SmallRun { at: t0 + 0x400, len: CHUNK, window: 0, win_base: w0, cpu_src: cpu0 + 0x400 },
            SmallRun { at: t1 - CHUNK, len: 2 * CHUNK, window: 0, win_base: w0, cpu_src: cpu0 + TILE - CHUNK },
            SmallRun { at: w1 + 0x2000, len: 3 * CHUNK, window: 1, win_base: w1, cpu_src: w1 + 0x2000 },
        ]
    );
    assert_eq!(
        single,
        vec![
            (t2 - CHUNK, 2 * CHUNK),
            (w0 + 0x40_0000, SCATTER_RUN),
            (w0 + 0x50_0000 + 16, CHUNK),
            (w1 + (1 << 20) - CHUNK, 2 * CHUNK),
        ]
    );
    // 4 distinct tiles queried across 5 runs in t0/t1/t2/w1 (cached across the 3 runs in t0 + t0->t1).
    assert_eq!(tile_lookups.get(), 4, "consecutive runs in the same tile must reuse cached tile lookup");

    // Verify `scatter_upload::pieces_into` matches `scatter_upload::pieces` on the resolved small runs.
    let mut pieces = Vec::new();
    super::super::super::scatter_upload::pieces_into(&small, SCATTER_CHUNKS, &mut pieces, |r| {
        Some((r.window, r.win_base, r.at, r.len))
    });
    let plain_small: Vec<(usize, usize)> = small.iter().map(|r| (r.at, r.len)).collect();
    let expected_pieces = super::super::super::scatter_upload::pieces(&plain_small, SCATTER_CHUNKS, |a| {
        windows.iter().enumerate().find_map(|(i, &(b, l))| (a >= b && a < b + l).then_some((i, b)))
    });
    assert_eq!(pieces, expected_pieces);

    // Second pass with mirrors_empty=true reuses existing Vec allocations and makes zero tile lookups.
    let small_ptr = small.as_ptr();
    let single_ptr = single.as_ptr();
    tile_lookups.set(0);
    partition_small_runs_with(&runs[..3], windows.len(), |i| windows[i], true, &tile_cpu, &mut small, &mut single);
    assert_eq!(tile_lookups.get(), 0);
    assert_eq!(small.as_ptr(), small_ptr, "small scratch Vec must be reused without realloc");
    assert_eq!(single.as_ptr(), single_ptr, "single scratch Vec must be reused without realloc");
    assert_eq!(small.len(), 3);
    assert!(single.is_empty());
}

#[test]
fn publish_hash_slices_matches_publish_hash_updates_across_disjoint_pieces() {
    let (tile_a, tile_b) = (0x30_0000usize, 0x31_0000usize);
    let make_map = || {
        let mut m = FxHashMap::default();
        m.insert(tile_a, TileEntry::with_holes((0, 0), 1u16 << 2));
        m.insert(tile_b, TileEntry::with_holes((0, 1), 0));
        m
    };
    let pieces = vec![
        vec![
            HashUpdate { at: tile_a + 0 * CHUNK, hash: 0xAAAA },
            HashUpdate { at: tile_a + 1 * CHUNK, hash: 0xBBBB },
            HashUpdate { at: tile_a + PAGE + 3 * CHUNK, hash: ZERO_HASH },
        ],
        Vec::new(),
        vec![
            HashUpdate { at: tile_a + 2 * PAGE + 0 * CHUNK, hash: 0xDEAD }, // hole page -> skipped
            HashUpdate { at: tile_a + 3 * PAGE + 4 * CHUNK, hash: 0xCCCC },
            HashUpdate { at: tile_b + 0 * CHUNK, hash: 0xDDDD },
        ],
    ];
    let flat: Vec<HashUpdate> = pieces.iter().flatten().copied().collect();

    let mut via_slices = make_map();
    let mut via_flat = make_map();
    let rev_a0 = via_slices[&tile_a].sent_rev;
    let rev_b0 = via_slices[&tile_b].sent_rev;
    publish_hash_slices(&mut via_slices, &pieces);
    publish_hash_updates(&mut via_flat, &flat);

    for tile in [tile_a, tile_b] {
        for p in 0..PAGES_PER_TILE {
            assert_eq!(
                via_slices[&tile].sent[p].as_deref(),
                via_flat[&tile].sent[p].as_deref(),
                "mismatch at tile {tile:#x} page {p}"
            );
        }
    }
    assert!(via_slices[&tile_a].sent[1].is_none(), "zero-only None page must stay unallocated");
    assert!(via_slices[&tile_a].sent[2].is_none(), "hole page must stay unallocated");
    assert!(via_slices[&tile_a].sent_rev > rev_a0);
    assert!(via_slices[&tile_b].sent_rev > rev_b0);
}
