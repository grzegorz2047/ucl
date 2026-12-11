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
