use super::*;
use crate::hle::d3d12x::memory_report::Segment;
use crate::hle::d3d12x::title_textures::{PlannedUploadItem, apply_rebound_delta_to_plan};

#[test]
fn private_cpu_levels_isolated_from_shared_pages_and_tail_rebind() {
    let now = Instant::now();
    let va_a = 0x2000_0000usize;
    let va_b = 0x2100_0000usize;

    // 1. Private CPU-level keys use the high-bit tag in `extra_pages`: distinct from regular
    //    `extra_pages` `(va, i)` keys and disjoint across distinct `raw_va`s (while preserving
    //    same-`raw_va` format-alias sharing).
    let key_a0 = Pages::private_level_extra_key(va_a, 0);
    let key_b0 = Pages::private_level_extra_key(va_b, 0);
    assert_ne!(key_a0, (va_a, 0), "private level keys must not collide with non-level extra_pages");
    assert_ne!(key_a0, key_b0, "distinct raw_va CPU textures must never share private level tiles");
    assert_eq!(
        key_a0,
        Pages::private_level_extra_key(va_a, 0),
        "identical raw_va format aliases share private level keys"
    );

    // 2. Fresh `Levels` starts isolated (`private_cpu_levels == true`, `rebind_gen == 0`).
    let mut lv = Levels::new(&[(0, 4), (4, 1)], Some((5, 1)), 6, 4).unwrap();
    assert!(lv.private_cpu_levels);
    assert_eq!(lv.rebind_gen, 0);
    assert_eq!(lv.owed, 0);

    // Populate mip 0 (tiles 0..4) and packed tail (tile 5) strictly in private `extra_pages`.
    lv.groups[0].3 = true;
    lv.group_tiles[0].1 = (0..4).map(|i| Pages::private_level_extra_key(va_a, i)).collect();
    lv.groups[2].3 = true;
    lv.group_tiles[2].1 = vec![Pages::private_level_extra_key(va_a, 5)];
    let mip0_keys_before = lv.group_tiles[0].1.clone();
    let tail_keys_before = lv.group_tiles[2].1.clone();

    let mut pages: HashMap<usize, Page> = HashMap::new();
    let mut gpu_pages: HashSet<usize> = HashSet::new();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 8, true);
    let free_before = pool.free_total;

    // 3. `rebind_levels_groups` completely skips private CPU levels on a tail-only (or full)
    //    guest-page remap: PC mip 0 tile 0..3 stay 100% untouched, zero pool tiles consumed.
    let remapped_homes = vec![
        0x9000_0000usize, // foreign page mapped at guest offset 0 (packed tail on console!)
        va_a + PAGE,
        va_a + 2 * PAGE,
        va_a + 3 * PAGE,
        va_a + 4 * PAGE,
        0x9100_0000usize,
    ];
    let out = rebind_levels_groups(
        &mut lv,
        &remapped_homes,
        &mut pages,
        &mut pool,
        8,
        true,
        now,
        || Err(false),
    );
    assert!(out.pending_maps.is_empty());
    assert!(out.changed_levels.is_empty());
    assert_eq!(out.total_changed_tiles, 0);
    assert_eq!(out.new_rebind_gen, None);
    assert!(!out.any_failed && !out.any_refused_budget);
    assert_eq!(lv.group_tiles[0].1, mip0_keys_before, "PC mip 0 private tiles must remain untouched");
    assert_eq!(lv.group_tiles[2].1, tail_keys_before);
    assert_eq!(lv.owed, 0);
    assert_eq!(lv.rebind_gen, 0);
    assert_eq!(pool.free_total, free_before);

    // 4. `should_skip_private_cpu_levels_remap` skips the target while it does not alias GPU pages
    //    (even when unrelated GPU pages exist), and stops skipping once a GPU page overlaps `va_a`.
    let target = Target {
        va: va_a,
        console_bytes: Some((6 * PAGE) as u64),
        total: 6,
        mapped: true,
        used: Vec::new(),
        used_extra: Vec::new(),
        levels: Some(lv),
        texels: None,
        recycle: None,
        touch_mask: 0,
    };
    assert!(target.is_private_cpu_levels());
    let meta = TargetAliasMeta {
        raw_va: va_a,
        placement_key: 0x1000,
        adopted: true,
        phys_dirty: false,
        rebind_gen: 0,
    };
    assert!(should_skip_private_cpu_levels_remap(&target, meta, &pages, &gpu_pages));

    // Unrelated GPU page must NOT trigger remap scanning of `target`.
    pages.insert(va_b, Page { tile: (0, 0), users: 1, idle_since: None });
    gpu_pages.insert(va_b);
    assert!(should_skip_private_cpu_levels_remap(&target, meta, &pages, &gpu_pages));

    // Overlapping GPU page at `va_a` MUST allow `collect_remap_candidates` to visit and promote.
    pages.insert(va_a, Page { tile: (0, 1), users: 1, idle_since: None });
    gpu_pages.insert(va_a);
    assert!(!should_skip_private_cpu_levels_remap(&target, meta, &pages, &gpu_pages));
}

#[test]
fn gpu_aliased_levels_rebind_partial_budget_refusal_evictable_and_gpu_written() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    // Heap 0: non-evictable (8 tiles; 4 used by initial mapping, 4 left free).
    // Heap 1: evictable (exactly 2 free tiles — enough for group 0, forcing budget refusal on group 1).
    pool.add_heap_at(0, 8, false);
    pool.add_heap_at(1, 2, true);

    let init = pool.take_batch(4, None, false, now, 8, || None).unwrap();
    let (h0, h1, h2, h3) = (0x10_0000usize, 0x11_0000, 0x12_0000, 0x13_0000);
    let (n0, n1, n2, n3) = (0x20_0000usize, 0x21_0000, 0x22_0000, 0x23_0000);
    let mut pages = HashMap::new();
    for (&k, &tile) in [h0, h1, h2, h3].iter().zip(&init) {
        pages.insert(k, Page { tile, users: 1, idle_since: None });
    }

    // GPU-aliased `Levels` (`private_cpu_levels = false`): group 0 = mip 0 (2 tiles), group 1 = mip 1 (2 tiles).
    let mut lv = Levels::new(&[(0, 2), (2, 2)], None, 4, 2).unwrap();
    lv.private_cpu_levels = false;
    lv.groups[0].3 = true;
    lv.group_tiles[0].0 = vec![h0, h1];
    lv.groups[1].3 = true;
    lv.group_tiles[1].0 = vec![h2, h3];

    let gen_before = current_rebind_gen();
    let out = rebind_levels_groups(
        &mut lv,
        &[n0, n1, n2, n3],
        &mut pages,
        &mut pool,
        8,
        true, // evictable = true: MUST draw from Heap 1, not Heap 0!
        now,
        || Err(true), // RefusedBudget when Heap 1 runs dry on group 1
    );

    // Group 0 rebound from evictable Heap 1 while Group 1 refused budget: partial progress MUST be recorded!
    assert!(out.any_refused_budget, "group 1 must report RefusedBudget");
    assert!(out.any_failed, "partial refusal must mark target failed/dirty for retry");
    assert_eq!(out.pending_maps.len(), 1, "group 0 tile map must still be emitted");
    assert_eq!(out.pending_maps[0].sub, 0);
    assert!(
        out.pending_maps[0].tiles.iter().all(|&(heap, _)| heap == 1),
        "evictable=true rebind must allocate from evictable Heap 1, got {:?}",
        out.pending_maps[0].tiles,
    );
    assert_eq!(out.total_changed_tiles, 2);
    let gen_after_part_a = out.new_rebind_gen.expect("rebind_gen must advance for group 0");
    assert!(gen_after_part_a > gen_before);
    assert_eq!(lv.rebind_gen, gen_after_part_a);
    assert!(current_rebind_gen() >= gen_after_part_a);
    assert_eq!(
        lv.owed,
        1u64 << 0,
        "group 0 must be marked owed even when group 1 hits RefusedBudget"
    );
    assert_eq!(out.changed_levels, vec![0], "group 0 mip must be reported for re-upload");
    assert_eq!(lv.group_tiles[0].0, vec![n0, n1]);
    assert_eq!(lv.group_tiles[1].0, vec![h2, h3], "refused group 1 must remain intact");

    // Newer GPU write (`gpu_written = true`): rebinding group 1 with `evictable = false` must
    // allocate from non-evictable Heap 0, advance `rebind_gen`, and NEVER set `owed` or emit
    // CPU re-upload levels (preserving newer GPU contents).
    lv.gpu_written = true;
    lv.owed = 0;
    let out2 = rebind_levels_groups(
        &mut lv,
        &[n0, n1, n2, n3],
        &mut pages,
        &mut pool,
        8,
        false, // non-evictable GPU-written target draws from Heap 0
        now,
        || Err(true),
    );
    assert!(!out2.any_refused_budget && !out2.any_failed);
    assert_eq!(out2.pending_maps.len(), 1);
    assert_eq!(out2.pending_maps[0].sub, 1);
    assert!(
        out2.pending_maps[0].tiles.iter().all(|&(heap, _)| heap == 0),
        "evictable=false rebind must allocate from non-evictable Heap 0, got {:?}",
        out2.pending_maps[0].tiles,
    );
    assert!(out2.new_rebind_gen.unwrap() > gen_after_part_a);
    assert_eq!(lv.rebind_gen, out2.new_rebind_gen.unwrap());
    assert_eq!(lv.owed, 0, "newer GPU write must never gain CPU upload debt on rebind");
    assert!(out2.changed_levels.is_empty(), "newer GPU write must not schedule stale CPU overwrite");
    assert_eq!(lv.group_tiles[1].0, vec![n2, n3]);
}

#[test]
fn codex_2304_rebind_between_planning_and_submit_replans_and_retains_retry_debt() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 12, false);
    let init = pool.take_batch(4, None, false, now, 12, || None).unwrap();
    let (h0, h1, h2, h3) = (0x30_0000usize, 0x31_0000, 0x32_0000, 0x33_0000);
    let (n0, n1, n3) = (0x40_0000usize, 0x41_0000, 0x43_0000);
    let mut pages = HashMap::new();
    for (&k, &tile) in [h0, h1, h2, h3].iter().zip(&init) {
        pages.insert(k, Page { tile, users: 1, idle_since: None });
    }

    // 3 mapped groups: group 0 = mip 0 (tiles 0..2), group 1 = mip 1 (tile 2), group 2 = packed mips 2..4 (tile 3).
    let mut lv = Levels::new(&[(0, 2), (2, 1)], Some((3, 1)), 4, 4).unwrap();
    lv.private_cpu_levels = false;
    lv.groups[0].3 = true;
    lv.group_tiles[0].0 = vec![h0, h1];
    lv.groups[1].3 = true;
    lv.group_tiles[1].0 = vec![h2];
    lv.groups[2].3 = true;
    lv.group_tiles[2].0 = vec![h3];
    // Initial owed debt on mip 1 before upload planning.
    lv.owed = 1u64 << 1;

    // 1. Upload planning snapshots `batch_rebind_gen` and consumes `lv.owed` (mip 1).
    let batch_rebind_gen = current_rebind_gen();
    let consumed_initial = std::mem::take(&mut lv.owed);
    assert_eq!(consumed_initial, 1u64 << 1);
    let mut meta = PlannedUploadItem {
        title_key: 0x5000,
        real_key: 0x6000,
        planned_rebind_gen: lv.rebind_gen,
        consumed_owed_levels: vec![1],
    };
    let mut changed: Option<Vec<(usize, usize)>> = Some(vec![(0x100, 0x200)]);
    let mut mapped_levels = Some(0b1111u64);

    // 2. Forced `rebind_levels_groups` between planning and `submit_prepared` (simulating
    //    `vram::before_execute_for_upload`) swaps group 0 (mip 0).
    let rebind_out = rebind_levels_groups(
        &mut lv,
        &[n0, n1, h2, h3],
        &mut pages,
        &mut pool,
        12,
        false,
        now,
        || Err(false),
    );
    assert_eq!(rebind_out.changed_levels, vec![0]);
    assert!(current_rebind_gen() > batch_rebind_gen);
    assert!(lv.rebind_gen > meta.planned_rebind_gen);
    assert_eq!(lv.owed, 1u64 << 0);

    // 3. Post-`before_execute_for_upload` reconciliation detects the rebind, consumes group 0's
    //    newly set `owed`, and merges mip 0 into `changed` BEFORE `submit_prepared`.
    let delta = take_rebound_levels_in(&mut lv, meta.planned_rebind_gen);
    assert_eq!(
        delta,
        ReboundUploadDelta::Levels {
            mapped_mask: 0b1111,
            owed_levels: vec![0],
            rebind_gen: lv.rebind_gen,
        }
    );
    assert_eq!(lv.owed, 0, "replan consumes newly owed group 0");
    let replanned = apply_rebound_delta_to_plan(
        &mut changed,
        &mut mapped_levels,
        &mut meta,
        false,
        delta,
        |cur, owed| {
            let mut spans = cur?;
            for &l in owed {
                if l == 0 {
                    spans.push((0x000, 0x100));
                }
            }
            spans.sort_unstable();
            Some(spans)
        },
    );
    assert!(replanned, "batch must replan before submit_prepared");
    assert_eq!(changed, Some(vec![(0x000, 0x100), (0x100, 0x200)]));
    assert_eq!(mapped_levels, Some(0b1111));
    assert_eq!(meta.planned_rebind_gen, lv.rebind_gen);
    assert_eq!(meta.consumed_owed_levels, vec![0, 1]);

    // 4. Simulated failed `submit_prepared` restores retry debt for BOTH initially planned mip 1
    //    and post-rebind replanned mip 0.
    restore_owed_levels_in(&mut lv, &meta.consumed_owed_levels);
    assert_eq!(
        lv.owed,
        (1u64 << 0) | (1u64 << 1),
        "failed submit must retain retry debt for both planned and replanned mip groups"
    );

    // 5. Newer GPU write (`gpu_written = true`) must block BOTH failed-submit debt restoration
    //    and any subsequent replan overwrite.
    lv.gpu_written = true;
    lv.owed = 0;
    restore_owed_levels_in(&mut lv, &meta.consumed_owed_levels);
    assert_eq!(lv.owed, 0, "newer GPU write must not be overwritten by restored CPU retry debt");

    let rebind_gpu = rebind_levels_groups(
        &mut lv,
        &[n0, n1, h2, n3],
        &mut pages,
        &mut pool,
        12,
        false,
        now,
        || Err(false),
    );
    assert!(rebind_gpu.new_rebind_gen.unwrap() > meta.planned_rebind_gen);
    assert_eq!(
        take_rebound_levels_in(&mut lv, meta.planned_rebind_gen),
        ReboundUploadDelta::Unchanged,
        "GPU-written target must skip CPU replan after rebind"
    );
    let unchanged_before = changed.clone();
    assert!(!apply_rebound_delta_to_plan(
        &mut changed,
        &mut mapped_levels,
        &mut meta,
        true,
        ReboundUploadDelta::Whole { rebind_gen: u64::MAX },
        |cur, _| cur,
    ));
    assert_eq!(changed, unchanged_before);
}

#[test]
fn local_budget_status_line_reports_zero_mapped_refusals_total_and_delta() {
    const MB: u64 = 1 << 20;
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let saved = ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed);
    let _budget = set_test_local_budget(Some(7400 * MB), None);
    let seg = Some(Segment { usage: 7300 * MB, budget: 0 });

    // Establish clean snapshot baseline == `saved`.
    let _ = local_budget_status_line(seg, None).expect("active status line");

    ZERO_MAPPED_REFUSALS.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
    let line1 = local_budget_status_line(seg, None).expect("status line after refusals");
    let want1 = format!("zero_mapped={} (+3)", saved + 3);
    assert!(line1.contains(&want1), "expected `{want1}` in status line, got: {line1}");

    let line2 = local_budget_status_line(seg, None).expect("status line with zero delta");
    let want2 = format!("zero_mapped={} (+0)", saved + 3);
    assert!(line2.contains(&want2), "expected `{want2}` in status line, got: {line2}");

    // Restore counter and snapshot baseline cleanly.
    ZERO_MAPPED_REFUSALS.store(saved, std::sync::atomic::Ordering::Relaxed);
    let _ = zero_mapped_refusals_snapshot();
}
